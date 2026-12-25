#!/usr/bin/env python3
"""
Zero-dependency Python-to-AArch64+NEON Mach-O compiler for BCBS CRE31
(Basel III Final Reforms) IRB / ASRF Credit Risk Capital Requirements.

Emits a standalone Apple Silicon ARM64 Mach-O executable (`dist/irb_arm64`,
<= 65,536 B, zero libc/libm imports, `nm -u` empty with rc=0, valid ad-hoc
codesign, raw Darwin `svc #0x80` syscalls, genuine NEON `.2d` FP64 SIMD).

Subroutines (100% custom raw ARM64+NEON FP64, zero external math calls):
  - vec_exp      : Cody-Waite range reduction + degree-13 Horner (< 2e-16 rel err)
  - vec_log      : IEEE-754 exponent extraction + degree-19 odd poly (< 3e-16 rel err)
  - vec_erfc_pos : 3-region Cody (1969) rational erfc with exact x^2 split (< 1e-14 rel err)
  - vec_phi      : Normal CDF Phi(z) via Cody erf/erfc (< 1e-14 rel err)
  - vec_phi_inv  : Acklam rational + cancellation-free Halley step (< 1e-15 rel err)

Deterministic exit codes:
  0 = success
  1 = bad CLI arguments (expected: irb_arm64 <in.bin> <out.bin>)
  2 = input open/fstat/mmap error
  3 = input == output aliasing detected via fstat64(in_fd) vs fstat64(out_fd) BEFORE ftruncate
  4 = invalid header, unknown magic/version/flags (incl. flag 0x2 without 0x1), or size mismatch
  5 = non-finite input (NaN or +/-Inf, exponent mask 0x7FF)
  6 = domain/range violation (input out of bounds, maturity pole 1-1.5*b(PD)<=0, K<0,
      pd_eff<DBL_MIN, probe exp>709/subnormal log, or non-finite computed output/aggregate)
  7 = output open/fstat/ftruncate/mmap error
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "irb_arm64"

# Darwin ARM64 syscall numbers (verified against macOS SDK headers)
SYS_EXIT = 1
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_RDWR_CREAT = 0x202  # O_RDWR(2) | O_CREAT(0x200), intentionally WITHOUT O_TRUNC!
PROT_READ = 1
PROT_RW = 3
MAP_SHARED = 1
MAP_PRIVATE = 2

# Darwin struct stat offsets (sizeof == 144)
STAT_ST_DEV_OFF = 0    # int32_t (4 B)
STAT_ST_INO_OFF = 8    # uint64_t (8 B)
STAT_ST_SIZE_OFF = 96  # int64_t (8 B)

# Binary protocol constants
MAGIC_IN = 0x31425249     # "IRB1"
MAGIC_OUT = 0x4F425249    # "IRBO"
MAGIC_PROBE = 0x4D425249  # "IRBM"
VERSION = 1
MAX_EXPOSURES = 16_000_000
MAX_SCENARIOS = 1024

SP = 31
XZR = 31

COND_MAP = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden platform register x18!")
    if not (0 <= r <= (31 if allow_31 else 30)):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid NEON register v{v}")
    return v


class AArch64Asm:
    """Minimal, strict AArch64+NEON assembler with label resolution & const pool."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.const_entries: list[tuple[str, bytes]] = []
        self.const_offsets: dict[str, int] = {}

    def pc(self) -> int:
        return len(self.insns) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc()

    def emit(self, word: int) -> None:
        self.insns.append(word & 0xFFFFFFFF)

    def add_const_f64(self, name: str, val: float) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        self.const_entries.append((name, struct.pack("<dd", val, val)))
        self.const_offsets[name] = off
        return off

    def add_const_u64(self, name: str, val: int) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        self.const_entries.append((name, struct.pack("<QQ", val & 0xFFFFFFFFFFFFFFFF, val & 0xFFFFFFFFFFFFFFFF)))
        self.const_offsets[name] = off
        return off

    def const_bytes(self) -> bytes:
        return b"".join(raw for _, raw in self.const_entries)

    # --- GPR / Control Flow ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xD2800000 | (hw << 21) | (imm16 << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xF2800000 | (hw << 21) | (imm16 << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        v = val & 0xFFFFFFFFFFFFFFFF
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (v >> sh) & 0xFFFF
            if chunk != 0 or (sh == 48 and first):
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)

    def mov_reg(self, rd: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_31=True)
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def add_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x91000000 | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xD1000000 | (imm12 << 10) | (rn << 5) | rd)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xCB000000 | (rm << 16) | (rn << 5) | rd)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xAA000000 | (rm << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        immr = (-sh) & 63
        imms = 63 - sh
        self.emit(0xD3400000 | (1 << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (1 << 22) | (sh << 16) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int) -> None:
        _chk_gpr(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def cmp_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def cmp_w_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x6B00001F | (rm << 16) | (rn << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | (imm16 << 5))

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE040 | rd)

    def mrs_cntfrq(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE000 | rd)

    # --- Branches & PC-relative ---
    def b(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "b", lbl))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "bl", lbl))
        self.emit(0x94000000)

    def b_cond(self, cond: str, lbl: str) -> None:
        c = COND_MAP[cond]
        self.fixups.append((len(self.insns), "b_cond", lbl))
        self.emit(0x54000000 | c)

    def cbz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbz", lbl))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbnz", lbl))
        self.emit(0xB5000000 | rt)

    def tbz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), "tbz", lbl))
        self.emit(0x36000000 | (b5 << 31) | (b40 << 19) | rt)

    def tbnz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), "tbnz", lbl))
        self.emit(0x37000000 | (b5 << 31) | (b40 << 19) | rt)

    def adr(self, rd: int, lbl: str) -> None:
        _chk_gpr(rd)
        self.fixups.append((len(self.insns), "adr", lbl))
        self.emit(0x10000000 | rd)

    # --- Memory ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xF8606800 | (rm << 16) | (rn << 5) | rt)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xFC606800 | (rm << 16) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xFC206800 | (rm << 16) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x3CE06800 | (rm << 16) | (rn << 5) | vt)

    def str_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x3CA06800 | (rm << 16) | (rn << 5) | vt)

    def stp_x_pre(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt)

    def ldp_x_post(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt)

    # --- Scalar FP64 ---
    def fcmp_d(self, vn: int, vm: int) -> None:
        _chk_vec(vn)
        _chk_vec(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        _chk_vec(vn)
        self.emit(0x1E602008 | (vn << 5))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd)
        _chk_vec(vn)
        _chk_vec(vm)
        self.emit(0x1E604800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd)
        _chk_vec(vn)
        _chk_vec(vm)
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd)
        _chk_vec(vn)
        _chk_vec(vm)
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        _chk_gpr(rd)
        _chk_vec(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def fmov_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd)
        _chk_gpr(rn, allow_31=True)
        self.emit(0x9E670000 | (rn << 5) | vd)

    # --- NEON .2d Vector FP64 & 64-bit Integer SIMD ---
    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintz_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE19800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmge_zero_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0C800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def cmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def shl_2d_52(self, vd: int, vn: int) -> None:
        self.emit(0x4F745400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ushr_2d_52(self, vd: int, vn: int) -> None:
        self.emit(0x6F4C0400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def bic_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        # vd = (vd & vn) | (~vd & vm)
        self.emit(0x6E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ins_d(self, vd: int, idx: int, rn: int) -> None:
        assert idx in (0, 1)
        _chk_gpr(rn)
        base = 0x4E081C00 if idx == 0 else 0x4E181C00
        self.emit(base | (rn << 5) | _chk_vec(vd))

    def umov_x(self, rd: int, vn: int, idx: int) -> None:
        assert idx in (0, 1)
        _chk_gpr(rd)
        base = 0x4E083C00 if idx == 0 else 0x4E183C00
        self.emit(base | (_chk_vec(vn) << 5) | rd)

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ldr_const(self, vt: int, name: str) -> None:
        off = self.const_offsets[name]
        self.ldr_q(vt, 28, off)

    def resolve(self, extra_labels: dict[str, int] | None = None) -> bytes:
        all_labels = dict(self.labels)
        if extra_labels:
            all_labels.update(extra_labels)
        out = list(self.insns)
        for idx, kind, lbl in self.fixups:
            if lbl not in all_labels:
                raise KeyError(f"Unresolved label: {lbl}")
            delta = all_labels[lbl] - idx * 4
            if kind in ("b", "bl"):
                assert delta % 4 == 0
                imm26 = (delta // 4) & 0x03FFFFFF
                out[idx] |= imm26
            elif kind in ("b_cond", "cbz", "cbnz"):
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
                imm19 = (delta // 4) & 0x7FFFF
                out[idx] |= imm19 << 5
            elif kind in ("tbz", "tbnz"):
                assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15)
                imm14 = (delta // 4) & 0x3FFF
                out[idx] |= imm14 << 5
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20)
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                out[idx] |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup {kind}")
        return struct.pack(f"<{len(out)}I", *out)


def register_constants(a: AArch64Asm) -> None:
    """Register all 16-byte splatted constants in __const pool (indexed by x28)."""
    # Basic floats
    a.add_const_f64("ZERO", 0.0)
    a.add_const_f64("HALF", 0.5)
    a.add_const_f64("ONE", 1.0)
    a.add_const_f64("TWO", 2.0)
    a.add_const_f64("NEG_TWO", -2.0)
    a.add_const_f64("NEG_HALF", -0.5)
    a.add_const_f64("SIXTEEN", 16.0)
    a.add_const_f64("INV_SIXTEEN", 0.0625)

    # exp / log constants
    a.add_const_f64("LN2_HI", 0.693147180369123816490)
    a.add_const_f64("LN2_LO", 1.90821492927058770002e-10)
    a.add_const_f64("INV_LN2", 1.44269504088896340736)
    a.add_const_f64("EXP_MIN", -708.3964185322641)
    a.add_const_f64("SQRT2", math.sqrt(2.0))
    a.add_const_u64("U64_1023", 1023)
    a.add_const_u64("U64_MANT_MASK", 0x000FFFFFFFFFFFFF)
    a.add_const_u64("U64_ONE_BITS", 1023 << 52)

    # exp degree-13 Taylor coefficients 1/k!
    for d in range(2, 14):
        a.add_const_f64(f"EXP_C{d}", 1.0 / math.factorial(d))

    # log degree-19 odd coefficients 1/(2k+1)
    for denom in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        a.add_const_f64(f"LOG_C{denom}", 1.0 / denom)

    # Cody (1969) erfc constants
    a.add_const_f64("INV_SQRT2", 0.70710678118654752440)
    a.add_const_f64("INV_SQRTPI", 0.56418958354775628695)
    a.add_const_f64("INV_SQRT2PI", 0.39894228040143267794)
    a.add_const_f64("CODY_T1", 0.46875)
    a.add_const_f64("CODY_T2", 4.0)
    a.add_const_f64("CODY_MAX", 26.5)

    p1 = [3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
          3.20937758913846947e03, 1.85777706184603153e-01]
    q1 = [2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
          2.84423683343917062e03]
    for i, v in enumerate(p1):
        a.add_const_f64(f"P1_{i}", v)
    for i, v in enumerate(q1):
        a.add_const_f64(f"Q1_{i}", v)

    p2 = [5.64188496988670089e-01, 8.88314979438837594e00, 6.61191906371416295e01,
          2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
          2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-08]
    q2 = [1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
          1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
          3.43936767414372164e03, 1.23033935480374942e03]
    for i, v in enumerate(p2):
        a.add_const_f64(f"P2_{i}", v)
    for i, v in enumerate(q2):
        a.add_const_f64(f"Q2_{i}", v)

    p3 = [3.05326634961232344e-01, 3.60344899949804439e-01, 1.25781726111229246e-01,
          1.60837851487422766e-02, 6.58749161529837803e-04, 1.63153871373020978e-02]
    q3 = [2.56852019228982242e00, 1.87295284992346047e00, 5.27905102951428412e-01,
          6.05183413124413191e-02, 2.33520497626869185e-03]
    for i, v in enumerate(p3):
        a.add_const_f64(f"P3_{i}", v)
    for i, v in enumerate(q3):
        a.add_const_f64(f"Q3_{i}", v)

    # Acklam rational coefficients for Phi^-1
    a.add_const_f64("ACK_PLO", 0.02425)
    ack_a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    ack_b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
    ack_c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    ack_d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
    for i, v in enumerate(ack_a):
        a.add_const_f64(f"ACK_A{i}", v)
    for i, v in enumerate(ack_b):
        a.add_const_f64(f"ACK_B{i}", v)
    for i, v in enumerate(ack_c):
        a.add_const_f64(f"ACK_C{i}", v)
    for i, v in enumerate(ack_d):
        a.add_const_f64(f"ACK_D{i}", v)

    # BCBS CRE31 constants
    a.add_const_f64("PD_CAP", 1.0 - 1e-12)
    a.add_const_f64("NEG_50", -50.0)
    a.add_const_f64("NEG_35", -35.0)
    a.add_const_f64("INV_1ME50", 1.0 / (1.0 - math.exp(-50.0)))
    a.add_const_f64("INV_1ME35", 1.0 / (1.0 - math.exp(-35.0)))
    a.add_const_f64("R_012", 0.12)
    a.add_const_f64("R_024", 0.24)
    a.add_const_f64("R_003", 0.03)
    a.add_const_f64("R_016", 0.16)
    a.add_const_f64("R_015", 0.15)
    a.add_const_f64("R_004", 0.04)
    a.add_const_f64("SME_004", 0.04)
    a.add_const_f64("SME_5", 5.0)
    a.add_const_f64("SME_50", 50.0)
    a.add_const_f64("SME_INV45", 1.0 / 45.0)
    a.add_const_f64("AVCM_125", 1.25)
    a.add_const_f64("MAT_A", 0.11852)
    a.add_const_f64("MAT_B", 0.05478)
    a.add_const_f64("MAT_25", 2.5)
    a.add_const_f64("MAT_15", 1.5)
    a.add_const_f64("RWA_125", 12.5)
    a.add_const_f64("RWA_125_106", 12.5 * 1.06)

    # Input floor constants
    a.add_const_f64("PD_FL_5BP", 0.0005)
    a.add_const_f64("PD_FL_10BP", 0.0010)
    a.add_const_f64("PD_FL_3BP", 0.0003)
    a.add_const_f64("LGD_FL_CORP", 0.25)
    a.add_const_f64("LGD_FL_MORT", 0.05)
    a.add_const_f64("LGD_FL_QRRE", 0.50)
    a.add_const_f64("LGD_FL_OTH", 0.30)

    # Class ID integer constants for branchless NEON cmeq.2d
    for cid in range(6):
        a.add_const_u64(f"CLS_{cid}", cid)

    # Scalar validation thresholds (also loaded cleanly via ldr_d)
    a.add_const_f64("VAL_FIVE", 5.0)
    a.add_const_f64("DBL_MIN", sys.float_info.min)
    a.add_const_f64("DBL_MAX", sys.float_info.max)
    a.add_const_f64("EXP_MAX_PROBE", 709.0)


def emit_vec_exp(a: AArch64Asm) -> None:
    """
    vec_exp(v0.2d = x) -> v0.2d = exp(x).
    Leaf subroutine: clobbers ONLY v0..v7, preserves v8..v31 and all GPRs.
    """
    a.label("vec_exp")
    # v7 = mask (x >= EXP_MIN)
    a.ldr_const(6, "EXP_MIN")
    a.fcmge_2d(7, 0, 6)
    # Clamp x >= EXP_MIN so k doesn't underflow exponent bits
    a.fmax_2d(0, 0, 6)

    # v1 = k = frintn(x * INV_LN2)
    a.ldr_const(2, "INV_LN2")
    a.fmul_2d(1, 0, 2)
    a.frintn_2d(1, 1)

    # v2 = r = (x - k * LN2_HI) - k * LN2_LO
    a.ldr_const(3, "LN2_HI")
    a.ldr_const(4, "LN2_LO")
    a.mov_16b(2, 0)
    a.fmls_2d(2, 1, 3)
    a.fmls_2d(2, 1, 4)

    # Horner degree 13 (register ping-pong, zero redundant mov):
    a.ldr_const(3, "EXP_C13")
    cur, nxt = 3, 4
    for d in range(12, 1, -1):
        a.ldr_const(nxt, f"EXP_C{d}")
        a.fmla_2d(nxt, cur, 2)
        cur, nxt = nxt, cur
    a.ldr_const(nxt, "ONE")
    a.fmla_2d(nxt, cur, 2)  # 1 + r*(1/2 + ...)
    cur, nxt = nxt, cur
    a.ldr_const(5, "ONE")
    a.fmla_2d(5, cur, 2)    # 1 + r*(1 + ...)

    # Scale by 2^k: ((int64(k) + 1023) << 52)
    a.fcvtzs_2d(1, 1)
    a.ldr_const(6, "U64_1023")
    a.add_2d(1, 1, 6)
    a.shl_2d_52(1, 1)
    a.fmul_2d(0, 5, 1)
    # Zero out lanes where original x < EXP_MIN
    a.and_16b(0, 0, 7)
    a.ret()


def emit_vec_log(a: AArch64Asm) -> None:
    """
    vec_log(v0.2d = x > 0) -> v0.2d = ln(x).
    Leaf subroutine: clobbers ONLY v0..v7, preserves v8..v31 and all GPRs.
    """
    a.label("vec_log")
    # v1 = unbiased exponent e = (bits >> 52) - 1023
    a.ushr_2d_52(1, 0)
    a.ldr_const(2, "U64_1023")
    a.sub_2d(1, 1, 2)

    # v2 = mantissa m in [1, 2)
    a.ldr_const(3, "U64_MANT_MASK")
    a.ldr_const(4, "U64_ONE_BITS")
    a.and_16b(2, 0, 3)
    a.orr_16b(2, 2, 4)

    # If m >= sqrt(2): m *= 0.5, e += 1 (sub e, mask because mask is -1)
    a.ldr_const(5, "SQRT2")
    a.fcmge_2d(6, 2, 5)          # mask: all-1s (-1) if m >= sqrt(2)
    a.ldr_const(7, "HALF")
    a.fmul_2d(7, 2, 7)           # m * 0.5
    a.mov_16b(3, 6)
    a.bsl_16b(3, 7, 2)           # v3 = adjusted m in [sqrt(2)/2, sqrt(2))
    a.sub_2d(1, 1, 6)            # e += 1 where mask == -1

    # u = (m - 1) / (m + 1), u2 = u * u
    a.ldr_const(4, "ONE")
    a.fsub_2d(5, 3, 4)           # m - 1
    a.fadd_2d(6, 3, 4)           # m + 1
    a.fdiv_2d(2, 5, 6)           # v2 = u
    a.fmul_2d(3, 2, 2)           # v3 = u2

    # Odd Horner: 1 + u2/3 + u4/5 + ... + u18/19 (register ping-pong)
    a.ldr_const(4, "LOG_C19")
    cur, nxt = 4, 5
    for denom in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_const(nxt, f"LOG_C{denom}")
        a.fmla_2d(nxt, cur, 3)
        cur, nxt = nxt, cur
    a.ldr_const(nxt, "ONE")
    a.fmla_2d(nxt, cur, 3)

    # res = 2*u*poly + e*LN2_LO + e*LN2_HI
    a.ldr_const(6, "TWO")
    a.fmul_2d(2, 2, 6)
    a.fmul_2d(0, 2, nxt)
    a.scvtf_2d(1, 1)
    a.ldr_const(6, "LN2_LO")
    a.ldr_const(7, "LN2_HI")
    a.fmla_2d(0, 1, 6)
    a.fmla_2d(0, 1, 7)
    a.ret()


def emit_vec_erf_small(a: AArch64Asm) -> None:
    """
    vec_erf_small(v0.2d = x, |x| <= 0.46875) -> v0.2d = erf(x) (signed!).
    Leaf subroutine: clobbers ONLY v0..v7.
    """
    a.label("vec_erf_small")
    a.fmul_2d(1, 0, 0)  # v1 = x^2
    # num = (((P1_4*x2 + P1_0)*x2 + P1_1)*x2 + P1_2)*x2 + P1_3 (ping-pong, 0 mov)
    a.ldr_const(2, "P1_4")
    cn, nn = 2, 3
    for idx in (0, 1, 2, 3):
        a.ldr_const(nn, f"P1_{idx}")
        a.fmla_2d(nn, cn, 1)
        cn, nn = nn, cn
    # den = (((x2 + Q1_0)*x2 + Q1_1)*x2 + Q1_2)*x2 + Q1_3 (ping-pong, 0 mov)
    a.ldr_const(4, "Q1_0")
    a.fadd_2d(4, 1, 4)
    cd, nd = 4, 5
    for idx in (1, 2, 3):
        a.ldr_const(nd, f"Q1_{idx}")
        a.fmla_2d(nd, cd, 1)
        cd, nd = nd, cd
    a.fdiv_2d(2, cn, cd)
    a.fmul_2d(0, 0, 2)
    a.ret()


def emit_vec_erfc_pos(a: AArch64Asm) -> None:
    """
    vec_erfc_pos(v0.2d = x >= 0) -> v0.2d = erfc(x).
    3-region Cody (1969) rational with fast-path lane-homogeneity dispatch.
    Clobbers: v0..v13, x0..x3. Preserves: v14..v31, x4..x28.
    """
    a.label("vec_erfc_pos")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_16b(8, 0)  # v8 = x >= 0

    # Classify masks:
    # v9  = mask_r1 (x <= 0.46875, i.e., 0.46875 >= x)
    # v10 = mask_r3 (x > 4.0)
    a.ldr_const(1, "CODY_T1")
    a.fcmge_2d(9, 1, 8)
    a.ldr_const(2, "CODY_T2")
    a.fcmgt_2d(10, 8, 2)

    # Check if both lanes are strictly in Region 2 (mask_r1 == 0 and mask_r3 == 0)
    a.orr_16b(3, 9, 10)
    a.umov_x(0, 3, 0)
    a.umov_x(1, 3, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_only_r2")

    # Check if both lanes are strictly in Region 1 (mask_r1 == all-1s)
    a.umov_x(0, 9, 0)
    a.umov_x(1, 9, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "erfc_only_r1")

    # General mixed/R3 path: compute needed regions and blend!
    # Start with v11 = result (default 0.0)
    a.ldr_const(11, "ZERO")

    # Compute Region 1 if any lane in R1
    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_skip_r1")
    a.mov_16b(0, 8)
    a.bl("vec_erf_small")
    a.ldr_const(1, "ONE")
    a.fsub_2d(11, 1, 0)  # 1 - erf(x)
    a.label("erfc_skip_r1")

    # Compute Region 2 if any lane is in R2 (neither R1 nor R3)
    a.orr_16b(3, 9, 10)
    a.umov_x(0, 3, 0)
    a.umov_x(1, 3, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "erfc_skip_r2")  # both lanes are in R1 or R3 -> no R2 needed
    a.mov_16b(0, 8)
    a.bl("erfc_eval_r2")
    # Blend R2 where ~R1 (i.e. keep v11 where v9, else v0)
    a.mov_16b(1, 9)
    a.bsl_16b(1, 11, 0)
    a.mov_16b(11, 1)
    a.label("erfc_skip_r2")

    # Compute Region 3 if any lane in R3
    a.umov_x(0, 10, 0)
    a.umov_x(1, 10, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_done_mix")
    # Guard x > 4.0 for R3 division (clamp input to >= 4.0 so non-R3 lanes never divide by 0)
    a.ldr_const(1, "CODY_T2")
    a.fmax_2d(0, 8, 1)
    a.bl("erfc_eval_r3")
    a.mov_16b(1, 10)
    a.bsl_16b(1, 0, 11)
    a.mov_16b(11, 1)

    a.label("erfc_done_mix")
    a.mov_16b(0, 11)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # Fast path: both lanes in Region 1
    a.label("erfc_only_r1")
    a.mov_16b(0, 8)
    a.bl("vec_erf_small")
    a.ldr_const(1, "ONE")
    a.fsub_2d(0, 1, 0)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # Fast path: both lanes in Region 2 (99% of Basel IRB inputs! tail-call erfc_eval_r2)
    a.label("erfc_only_r2")
    a.mov_16b(0, 8)
    a.ldp_x_post(29, 30, SP, 16)
    a.b("erfc_eval_r2")

    # --- Helper: erfc_eval_r2(v0 = x) -> v0 ---
    # Clobbers v0..v7, v12, v13; preserves v8..v11!
    a.label("erfc_eval_r2")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_16b(12, 0)  # v12 = x
    # num = P2[8]*x^8 + P2[0]*x^7 + ... + P2[7] (register ping-pong, 0 mov)
    a.ldr_const(1, "P2_8")
    cn, nn = 1, 2
    for idx in range(8):
        a.ldr_const(nn, f"P2_{idx}")
        a.fmla_2d(nn, cn, 12)
        cn, nn = nn, cn
    # den = x + Q2[0], then Horner Q2[1..7] (register ping-pong, 0 mov)
    a.ldr_const(3, "Q2_0")
    a.fadd_2d(3, 12, 3)
    cd, nd = 3, 4
    for idx in range(1, 8):
        a.ldr_const(nd, f"Q2_{idx}")
        a.fmla_2d(nd, cd, 12)
        cd, nd = nd, cd
    a.fdiv_2d(13, cn, cd)  # v13 = P2/Q2

    # Exact square split: ysq = trunc(x * 16) / 16
    a.ldr_const(1, "SIXTEEN")
    a.ldr_const(2, "INV_SIXTEEN")
    a.fmul_2d(3, 12, 1)
    a.frintz_2d(3, 3)
    a.fmul_2d(3, 3, 2)       # v3 = ysq
    a.fsub_2d(4, 12, 3)      # x - ysq
    a.fadd_2d(5, 12, 3)      # x + ysq
    a.fmul_2d(12, 4, 5)      # v12 = del_x = (x - ysq)*(x + ysq)
    a.fneg_2d(12, 12)        # v12 = -del_x

    # exp(-ysq^2)
    a.fmul_2d(0, 3, 3)
    a.fneg_2d(0, 0)
    a.bl("vec_exp")
    a.fmul_2d(13, 13, 0)     # v13 *= exp(-ysq^2)

    # exp(-del_x)
    a.mov_16b(0, 12)
    a.bl("vec_exp")
    a.fmul_2d(0, 13, 0)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # --- Helper: erfc_eval_r3(v0 = x >= 4.0) -> v0 ---
    # Clobbers v0..v7, v12, v13; preserves v8..v11!
    a.label("erfc_eval_r3")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_16b(12, 0)  # v12 = x
    # z = 1 / (x * x)
    a.ldr_const(1, "ONE")
    a.fmul_2d(2, 12, 12)
    a.fdiv_2d(2, 1, 2)       # v2 = z
    a.ldr_const(3, "P3_5")
    cn, nn = 3, 4
    for idx in range(5):
        a.ldr_const(nn, f"P3_{idx}")
        a.fmla_2d(nn, cn, 2)
        cn, nn = nn, cn
    a.ldr_const(5, "Q3_0")
    a.fadd_2d(5, 2, 5)
    cd, nd = 5, 6
    for idx in range(1, 5):
        a.ldr_const(nd, f"Q3_{idx}")
        a.fmla_2d(nd, cd, 2)
        cd, nd = nd, cd
    a.fdiv_2d(3, cn, cd)     # P3/Q3
    a.ldr_const(4, "INV_SQRTPI")
    a.fmls_2d(4, 2, 3)       # INV_SQRTPI - z * (P3/Q3)
    a.fdiv_2d(13, 4, 12)     # v13 = (...) / x

    # Mask out x > 26.5 -> 0.0
    a.ldr_const(5, "CODY_MAX")
    a.fcmge_2d(6, 5, 12)     # 26.5 >= x
    a.and_16b(13, 13, 6)

    # Exact square split exp(-ysq^2) * exp(-del_x)
    a.ldr_const(1, "SIXTEEN")
    a.ldr_const(2, "INV_SIXTEEN")
    a.fmul_2d(3, 12, 1)
    a.frintz_2d(3, 3)
    a.fmul_2d(3, 3, 2)       # v3 = ysq
    a.fsub_2d(4, 12, 3)
    a.fadd_2d(5, 12, 3)
    a.fmul_2d(12, 4, 5)
    a.fneg_2d(12, 12)        # v12 = -del_x

    a.fmul_2d(0, 3, 3)
    a.fneg_2d(0, 0)
    a.bl("vec_exp")
    a.fmul_2d(13, 13, 0)

    a.mov_16b(0, 12)
    a.bl("vec_exp")
    a.fmul_2d(0, 13, 0)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_vec_phi(a: AArch64Asm) -> None:
    """
    vec_phi(v0.2d = z) -> v0.2d = Phi(z).
    Clobbers: v0..v15, x0..x3. Preserves: v16..v31, x4..x28.
    """
    a.label("vec_phi")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_16b(14, 0)             # v14 = z
    a.ldr_const(1, "INV_SQRT2")
    a.fmul_2d(15, 14, 1)         # v15 = z / sqrt(2) (signed)
    a.fabs_2d(0, 15)             # v0 = |z| / sqrt(2)

    # Fast check if BOTH lanes are in central region |x| <= 0.46875
    a.ldr_const(2, "CODY_T1")
    a.fcmge_2d(3, 2, 0)
    a.umov_x(0, 3, 0)
    a.umov_x(1, 3, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "phi_both_central")

    # Compute erfc(|z| / sqrt(2))
    a.bl("vec_erfc_pos")         # v0 = erfc(|z| / sqrt(2))
    a.ldr_const(1, "HALF")
    a.fmul_2d(2, 0, 1)           # v2 = 0.5 * erfc(|z|/sqrt(2)) (used when z < 0)
    a.ldr_const(3, "ONE")
    a.fsub_2d(3, 3, 2)           # v3 = 1 - 0.5 * erfc(|z|/sqrt(2)) (used when z >= 0)
    a.fcmge_zero_2d(4, 14)       # mask: z >= 0
    a.bsl_16b(4, 3, 2)
    a.mov_16b(0, 4)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("phi_both_central")
    a.mov_16b(0, 15)             # signed x = z / sqrt(2)
    a.bl("vec_erf_small")        # v0 = erf(z / sqrt(2))
    a.ldr_const(1, "HALF")
    a.mov_16b(2, 1)
    a.fmla_2d(2, 0, 1)           # 0.5 + 0.5 * erf(z / sqrt(2))
    a.mov_16b(0, 2)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_vec_phi_inv(a: AArch64Asm) -> None:
    """
    vec_phi_inv(v0.2d = p in (0, 1)) -> v0.2d = Phi^{-1}(p).
    Acklam rational approximation + 1 cancellation-free left-tail Halley step.
    Clobbers: v0..v21, x0..x3. Preserves: v22..v31, x4..x28.
    """
    a.label("vec_phi_inv")
    a.stp_x_pre(29, 30, SP, -16)

    # Fold into left tail q <= 0.5 for cancellation-free refinement
    a.ldr_const(1, "HALF")
    a.fcmgt_2d(16, 0, 1)         # v16 = flip_mask (p > 0.5)
    a.ldr_const(2, "ONE")
    a.fsub_2d(2, 2, 0)           # 1 - p
    a.mov_16b(17, 16)
    a.bsl_16b(17, 2, 0)          # v17 = q = min(p, 1 - p) <= 0.5

    # Check Acklam low-tail mask: v19 = (q < 0.02425, i.e., 0.02425 > q)
    a.ldr_const(3, "ACK_PLO")
    a.fcmgt_2d(19, 3, 17)
    a.umov_x(0, 19, 0)
    a.umov_x(1, 19, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "pinv_both_tail")  # >90% of bank credit exposures hit this fast path!

    # Evaluate central Acklam (always safe for any q in (0, 0.5]) -> v18
    a.ldr_const(1, "HALF")
    a.fsub_2d(2, 17, 1)          # r = q - 0.5
    a.fmul_2d(3, 2, 2)           # r2 = r * r
    a.ldr_const(4, "ACK_A0")
    cn, nn = 4, 5
    for idx in range(1, 6):
        a.ldr_const(nn, f"ACK_A{idx}")
        a.fmla_2d(nn, cn, 3)
        cn, nn = nn, cn
    a.fmul_2d(cn, cn, 2)         # num * r
    a.ldr_const(6, "ACK_B0")
    cd, nd = 6, 7
    for idx in range(1, 5):
        a.ldr_const(nd, f"ACK_B{idx}")
        a.fmla_2d(nd, cd, 3)
        cd, nd = nd, cd
    a.ldr_const(nd, "ONE")
    a.fmla_2d(nd, cd, 3)         # den
    a.fdiv_2d(18, cn, nd)        # v18 = z_mid

    # If neither lane is in low tail, skip tail Acklam!
    a.orr_reg(2, 0, 1)
    a.cbz(2, "pinv_halley")

    # Mixed lanes: compute low-tail Acklam -> v0 and blend into v18
    a.mov_16b(0, 17)
    a.bl("vec_log")              # ln(q)
    a.ldr_const(1, "NEG_TWO")
    a.fmul_2d(0, 0, 1)
    a.fsqrt_2d(2, 0)             # t = sqrt(-2 * ln(q))
    a.ldr_const(4, "ACK_C0")
    cn, nn = 4, 5
    for idx in range(1, 6):
        a.ldr_const(nn, f"ACK_C{idx}")
        a.fmla_2d(nn, cn, 2)
        cn, nn = nn, cn
    a.ldr_const(6, "ACK_D0")
    cd, nd = 6, 7
    for idx in range(1, 4):
        a.ldr_const(nd, f"ACK_D{idx}")
        a.fmla_2d(nd, cd, 2)
        cd, nd = nd, cd
    a.ldr_const(nd, "ONE")
    a.fmla_2d(nd, cd, 2)
    a.fdiv_2d(0, cn, nd)         # v0 = z_tail
    a.mov_16b(1, 19)
    a.bsl_16b(1, 0, 18)
    a.mov_16b(18, 1)
    a.b("pinv_halley")

    # Fast path: both lanes in low tail (q < 0.02425)
    a.label("pinv_both_tail")
    a.mov_16b(0, 17)
    a.bl("vec_log")
    a.ldr_const(1, "NEG_TWO")
    a.fmul_2d(0, 0, 1)
    a.fsqrt_2d(2, 0)
    a.ldr_const(4, "ACK_C0")
    cn, nn = 4, 5
    for idx in range(1, 6):
        a.ldr_const(nn, f"ACK_C{idx}")
        a.fmla_2d(nn, cn, 2)
        cn, nn = nn, cn
    a.ldr_const(6, "ACK_D0")
    cd, nd = 6, 7
    for idx in range(1, 4):
        a.ldr_const(nd, f"ACK_D{idx}")
        a.fmla_2d(nd, cd, 2)
        cd, nd = nd, cd
    a.ldr_const(nd, "ONE")
    a.fmla_2d(nd, cd, 2)
    a.fdiv_2d(18, cn, nd)        # v18 = z_tail <= 0

    # --- 1 Halley refinement step in left tail (z = v18 <= 0) ---
    a.label("pinv_halley")
    # Compute err = Phi(z) - q without cancellation near q = 0.5:
    # Let x_abs = -z * INV_SQRT2 >= 0.
    a.ldr_const(1, "INV_SQRT2")
    a.fmul_2d(2, 18, 1)          # signed x = z * INV_SQRT2 <= 0
    a.fneg_2d(0, 2)              # x_abs = -z * INV_SQRT2 >= 0
    a.ldr_const(3, "CODY_T1")
    a.fcmge_2d(21, 3, 0)         # v21 = mask_central (x_abs <= 0.46875)
    a.umov_x(0, 21, 0)
    a.umov_x(1, 21, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "pinv_err_tail_only")

    # At least one lane is central: compute central err = 0.5*erf(z*INV_SQRT2) - (q - 0.5)
    a.ldr_const(1, "INV_SQRT2")
    a.fmul_2d(0, 18, 1)
    a.bl("vec_erf_small")
    a.ldr_const(1, "HALF")
    a.fmul_2d(0, 0, 1)           # 0.5 * erf(z / sqrt(2))
    a.fsub_2d(2, 17, 1)          # q - 0.5
    a.fsub_2d(19, 0, 2)          # v19 = err_central

    # If both lanes are central, skip erfc!
    a.umov_x(0, 21, 0)
    a.umov_x(1, 21, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "pinv_pdf")

    # Mixed: also compute tail err = 0.5*erfc(-z*INV_SQRT2) - q and blend
    a.ldr_const(1, "INV_SQRT2")
    a.fmul_2d(0, 18, 1)
    a.fneg_2d(0, 0)
    a.bl("vec_erfc_pos")
    a.ldr_const(1, "HALF")
    a.fmul_2d(0, 0, 1)
    a.fsub_2d(0, 0, 17)          # err_tail
    a.mov_16b(2, 21)
    a.bsl_16b(2, 19, 0)
    a.mov_16b(19, 2)
    a.b("pinv_pdf")

    a.label("pinv_err_tail_only")
    a.bl("vec_erfc_pos")         # v0 already holds -z * INV_SQRT2
    a.ldr_const(1, "HALF")
    a.fmul_2d(0, 0, 1)
    a.fsub_2d(19, 0, 17)         # v19 = err = 0.5*erfc(-z/sqrt(2)) - q

    # Compute exact-split PDF: pdf = INV_SQRT2PI * exp(-0.5*z_hi^2) * exp(-0.5*z_lo*(z + z_hi))
    a.label("pinv_pdf")
    a.ldr_const(1, "SIXTEEN")
    a.ldr_const(2, "INV_SIXTEEN")
    a.fmul_2d(3, 18, 1)
    a.frintz_2d(3, 3)
    a.fmul_2d(20, 3, 2)          # v20 = z_hi
    a.fsub_2d(4, 18, 20)         # z_lo = z - z_hi
    a.fadd_2d(5, 18, 20)         # z + z_hi
    a.fmul_2d(21, 4, 5)          # z_lo * (z + z_hi)
    a.ldr_const(6, "NEG_HALF")
    a.fmul_2d(21, 21, 6)         # v21 = -0.5 * z_lo * (z + z_hi)

    a.fmul_2d(0, 20, 20)
    a.fmul_2d(0, 0, 6)           # -0.5 * z_hi^2
    a.bl("vec_exp")
    a.ldr_const(1, "INV_SQRT2PI")
    a.fmul_2d(20, 0, 1)          # v20 = INV_SQRT2PI * exp(-0.5*z_hi^2)

    a.mov_16b(0, 21)
    a.bl("vec_exp")
    a.fmul_2d(20, 20, 0)         # v20 = pdf

    # Halley update: u = err / pdf; z = z - u / (1 + 0.5 * z * u)
    a.fdiv_2d(1, 19, 20)         # v1 = u
    a.ldr_const(2, "HALF")
    a.fmul_2d(3, 18, 1)          # z * u
    a.ldr_const(4, "ONE")
    a.fmla_2d(4, 3, 2)           # 1 + 0.5 * z * u
    a.fdiv_2d(1, 1, 4)           # u / (1 + 0.5*z*u)
    a.fsub_2d(18, 18, 1)         # refined z <= 0

    # Restore sign: if flip_mask (p > 0.5), return -z else z
    a.fneg_2d(1, 18)
    a.mov_16b(0, 16)
    a.bsl_16b(0, 1, 18)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_cre31_pair_kernel(a: AArch64Asm) -> None:
    """
    cre31_pair_kernel: compute BCBS CRE31 (R, K, EL, RWA) for a 2-exposure NEON pair.

    Inputs (set by caller before `bl cre31_pair_kernel`):
      v25 = pd_raw, v26 = lgd_raw, v29 = asset_class (uint64.2d),
      v24 = phi_inv_alpha, v30 = pd_mult, v31 = lgd_mult,
      [sp + 64] = lgd_add (16B splat),
      [sp + 80] = scale_12_5 (16B splat: 12.5 or 12.5*1.06),
      [sp + 96] = ead (16B pair),
      [sp + 112] = m (16B pair),
      [sp + 128] = s_eur_m (16B pair),
      x23 = flags.

    Outputs:
      v27 = R, v28 = K, v0 = EL, v1 = RWA.
      Updates running accumulators: v22 += EL, v23 += RWA.
    """
    a.label("cre31_pair_kernel")
    a.stp_x_pre(29, 30, SP, -16)
    # Note: after stp -16, caller stack offsets shift by +16!
    # So: lgd_add=[sp+80], scale_12_5=[sp+96], ead=[sp+112], m=[sp+128], s=[sp+144].

    # 1. Apply scenario shocks: pd = min(pd * pd_mult, 1-1e-12); lgd = min(lgd * lgd_mult + lgd_add, 1.0)
    a.fmul_2d(25, 25, 30)
    a.ldr_const(1, "PD_CAP")
    a.fmin_2d(25, 25, 1)

    a.ldr_q(2, SP, 80)           # lgd_add
    a.fmla_2d(2, 26, 31)         # lgd_add + lgd * lgd_mult
    a.ldr_const(3, "ONE")
    a.fmin_2d(26, 2, 3)

    # 2. Optional CRE31 input floors (flags bit 0)
    a.tbz(23, 0, "cre31_no_floors")
    # PD floor: if bit 1 set -> uniform 0.0003; else 0.0005 (0.0010 for QRRE cls==4)
    a.tbnz(23, 1, "cre31_floor_3bp")
    a.ldr_const(1, "PD_FL_5BP")
    a.ldr_const(2, "PD_FL_10BP")
    a.ldr_const(3, "CLS_4")
    a.cmeq_2d(4, 29, 3)          # cls == 4 (QRRE)
    a.bsl_16b(4, 2, 1)
    a.fmax_2d(25, 25, 4)
    a.b("cre31_lgd_floors")

    a.label("cre31_floor_3bp")
    a.ldr_const(1, "PD_FL_3BP")
    a.fmax_2d(25, 25, 1)

    a.label("cre31_lgd_floors")
    # LGD floors: cls 0,1,2 -> 0.25; cls 3 -> 0.05; cls 4 -> 0.50; cls 5 -> 0.30
    a.ldr_const(1, "LGD_FL_CORP")
    a.ldr_const(2, "LGD_FL_MORT")
    a.ldr_const(3, "CLS_3")
    a.cmeq_2d(4, 29, 3)
    a.bsl_16b(4, 2, 1)
    a.ldr_const(2, "LGD_FL_QRRE")
    a.ldr_const(3, "CLS_4")
    a.cmeq_2d(5, 29, 3)
    a.bsl_16b(5, 2, 4)
    a.ldr_const(2, "LGD_FL_OTH")
    a.ldr_const(3, "CLS_5")
    a.cmeq_2d(6, 29, 3)
    a.bsl_16b(6, 2, 5)
    a.fmax_2d(26, 26, 6)
    a.label("cre31_no_floors")

    # Guard effective pd >= DBL_MIN (prevents subnormal/zero log underflow in wholesale & phi_inv)
    a.ldr_const(1, "DBL_MIN")
    a.fcmge_2d(2, 25, 1)
    a.umov_x(0, 2, 0)
    a.umov_x(1, 2, 1)
    a.and_reg(17, 17, 0)
    a.and_reg(17, 17, 1)
    a.fmax_2d(25, 25, 1)

    # 3. Classify retail vs wholesale FIRST so retail-only pairs skip exp(-50*PD) & log(PD)!
    a.ldr_const(1, "CLS_3")
    a.cmeq_2d(8, 29, 1)          # v8  = mask_mort (cls == 3)
    a.ldr_const(2, "CLS_4")
    a.cmeq_2d(9, 29, 2)          # v9  = mask_qrre (cls == 4)
    a.ldr_const(3, "CLS_5")
    a.cmeq_2d(10, 29, 3)         # v10 = mask_other_ret (cls == 5)
    a.orr_16b(11, 8, 9)
    a.orr_16b(11, 11, 10)        # v11 = mask_retail (cls in {3,4,5})

    a.ldr_const(27, "R_015")     # default R = 0.15
    a.ldr_const(28, "ONE")       # default mat = 1.0

    # If BOTH lanes are retail, skip wholesale R & maturity adjustment completely!
    a.umov_x(0, 11, 0)
    a.umov_x(1, 11, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "cre31_apply_retail")

    # Wholesale R(PD): f50 = (1 - exp(-50 * PD)) * INV_1ME50
    a.ldr_const(1, "NEG_50")
    a.fmul_2d(0, 25, 1)
    a.bl("vec_exp")              # v0 = exp(-50 * PD)
    a.ldr_const(1, "ONE")
    a.fsub_2d(2, 1, 0)
    a.ldr_const(3, "INV_1ME50")
    a.fmul_2d(2, 2, 3)           # v2 = f50
    a.fsub_2d(3, 1, 2)           # 1 - f50
    a.ldr_const(4, "R_012")
    a.ldr_const(5, "R_024")
    a.fmul_2d(27, 4, 2)
    a.fmla_2d(27, 5, 3)          # v27 = R_corp

    # SME firm-size adjustment (cls == 1)
    a.ldr_q(1, SP, 144)          # s_eur_m
    a.ldr_const(2, "SME_5")
    a.ldr_const(3, "SME_50")
    a.fmax_2d(1, 1, 2)
    a.fmin_2d(1, 1, 3)
    a.fsub_2d(1, 1, 2)
    a.ldr_const(4, "SME_INV45")
    a.fmul_2d(1, 1, 4)
    a.ldr_const(5, "ONE")
    a.fsub_2d(1, 5, 1)
    a.ldr_const(6, "SME_004")
    a.fmul_2d(1, 1, 6)
    a.fsub_2d(2, 27, 1)
    a.ldr_const(3, "CLS_1")
    a.cmeq_2d(4, 29, 3)
    a.bsl_16b(4, 2, 27)
    a.mov_16b(27, 4)

    # Large FI 1.25x AVCM multiplier (cls == 2)
    a.ldr_const(1, "AVCM_125")
    a.fmul_2d(2, 27, 1)
    a.ldr_const(3, "CLS_2")
    a.cmeq_2d(4, 29, 3)
    a.bsl_16b(4, 2, 27)
    a.mov_16b(27, 4)

    # Wholesale maturity adjustment: b = (0.11852 - 0.05478 * ln(PD))^2
    a.mov_16b(0, 25)
    a.bl("vec_log")
    a.ldr_const(1, "MAT_A")
    a.ldr_const(2, "MAT_B")
    a.fmls_2d(1, 2, 0)
    a.fmul_2d(1, 1, 1)           # v1 = b(PD)
    a.ldr_q(2, SP, 128)          # M
    a.ldr_const(3, "MAT_25")
    a.fsub_2d(2, 2, 3)
    a.ldr_const(4, "ONE")
    a.fmla_2d(4, 2, 1)           # 1 + (M - 2.5) * b
    a.ldr_const(5, "ONE")
    a.ldr_const(6, "MAT_15")
    a.fmls_2d(5, 6, 1)           # 1 - 1.5 * b
    # Guard wholesale maturity denominator pole: require (1 - 1.5*b) > 0 for non-retail lanes
    a.ldr_const(1, "ONE")
    a.mov_16b(2, 11)             # mask_retail -> safe denominator 1.0
    a.bsl_16b(2, 1, 5)           # v2 = mat_den
    a.ldr_const(1, "ZERO")
    a.fcmgt_2d(6, 2, 1)          # v6 = all-1s iff mat_den > 0.0 (false for <=0 or NaN)
    a.umov_x(0, 6, 0)
    a.umov_x(1, 6, 1)
    a.and_reg(17, 17, 0)
    a.and_reg(17, 17, 1)
    a.fdiv_2d(28, 4, 2)
    a.ldr_const(1, "ONE")
    a.mov_16b(2, 11)             # mask_retail -> mat = 1.0
    a.bsl_16b(2, 1, 28)
    a.mov_16b(28, 2)

    a.label("cre31_apply_retail")
    # Apply Mortgage R = 0.15 and QRRE R = 0.04
    a.ldr_const(1, "R_015")
    a.mov_16b(2, 8)
    a.bsl_16b(2, 1, 27)
    a.mov_16b(27, 2)
    a.ldr_const(1, "R_004")
    a.mov_16b(2, 9)
    a.bsl_16b(2, 1, 27)
    a.mov_16b(27, 2)

    # Only call vec_exp(-35*PD) if at least one lane is Retail Other (cls == 5)!
    a.umov_x(0, 10, 0)
    a.umov_x(1, 10, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "cre31_asrf")
    a.ldr_const(1, "NEG_35")
    a.fmul_2d(0, 25, 1)
    a.bl("vec_exp")
    a.ldr_const(1, "ONE")
    a.fsub_2d(2, 1, 0)
    a.ldr_const(3, "INV_1ME35")
    a.fmul_2d(2, 2, 3)
    a.fsub_2d(3, 1, 2)
    a.ldr_const(4, "R_003")
    a.ldr_const(5, "R_016")
    a.fmul_2d(6, 4, 2)
    a.fmla_2d(6, 5, 3)
    a.mov_16b(7, 10)
    a.bsl_16b(7, 6, 27)
    a.mov_16b(27, 7)

    # 5. Vasicek ASRF Capital Requirement K:
    # z = (Phi^-1(PD) + sqrt(R) * Phi^-1(alpha)) / sqrt(1 - R)
    # K = (LGD * Phi(z) - PD * LGD) * mat
    a.label("cre31_asrf")
    a.mov_16b(0, 25)
    a.bl("vec_phi_inv")          # v0 = Phi^-1(PD) (preserves v22..v31!)
    a.fsqrt_2d(1, 27)            # sqrt(R)
    a.fmla_2d(0, 1, 24)          # Phi^-1(PD) + sqrt(R) * Phi^-1(alpha)
    a.ldr_const(2, "ONE")
    a.fsub_2d(2, 2, 27)          # 1 - R
    a.fsqrt_2d(2, 2)             # sqrt(1 - R)
    a.fdiv_2d(0, 0, 2)           # v0 = z
    a.bl("vec_phi")              # v0 = Phi(z) (preserves v16..v31!)

    a.fsub_2d(0, 0, 25)          # Phi(z) - PD
    a.fmul_2d(0, 0, 26)          # LGD * (Phi(z) - PD)
    a.fmul_2d(28, 0, 28)         # v28 = K

    # Guard K >= 0 and finite (<= DBL_MAX); catches negative K, NaN, and +/-Inf
    a.fcmge_zero_2d(2, 28)
    a.ldr_const(3, "DBL_MAX")
    a.fcmge_2d(4, 3, 28)
    a.and_16b(2, 2, 4)
    a.umov_x(0, 2, 0)
    a.umov_x(1, 2, 1)
    a.and_reg(17, 17, 0)
    a.and_reg(17, 17, 1)

    # 6. EL = PD * LGD * EAD; RWA = scale_12_5 * K * EAD
    a.ldr_q(3, SP, 112)          # EAD
    a.fmul_2d(0, 25, 26)
    a.fmul_2d(0, 0, 3)           # v0 = EL
    a.ldr_q(4, SP, 96)           # scale_12_5
    a.fmul_2d(1, 28, 4)
    a.fmul_2d(1, 1, 3)           # v1 = RWA

    # Accumulate scenario totals
    a.fadd_2d(22, 22, 0)
    a.fadd_2d(23, 23, 1)

    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_program(a: AArch64Asm) -> None:
    """Emit full _main entry point + validation + IRB1 & IRBM pipelines."""
    a.label("_main")
    # Reserve stack frame (512 bytes, 16-byte aligned):
    #   [sp +   0 .. 143]: struct stat st_in  (144 B)
    #   [sp + 144 .. 287]: struct stat st_out (144 B)
    #   [sp + 304]: saved argv[1] (in_path)
    #   [sp + 312]: saved argv[2] (out_path)
    #   [sp + 320]: in_size
    #   [sp + 328]: out_size
    #   [sp + 336]: total_ead (double)
    #   [sp + 344]: total_sa_rwa (double)
    #   [sp + 352]: confidence (double)
    #   [sp + 360]: output_floor_pct (double)
    #   [sp + 368]: base ptr of exposure arrays (in_base + 64 + s*24)
    #   [sp + 376]: per_exposure_out_base (out_base + 64 + s*40)
    #   [sp + 384]: scenario loop index s_idx
    #   --- Inner kernel arg slots (passed relative to SP during compute loop!):
    #   Wait: let's place the kernel slots at [sp + 64..143] ONLY AFTER stat is done?
    #   Even cleaner: put st_in at [sp + 192], st_out at [sp + 336], and kernel slots at [sp + 64..143]!
    #   Let's keep ZERO overlap!
    #   [sp +   0 ..  63]: local scratch / saved pointers:
    #     +0:  in_path
    #     +8:  out_path
    #     +16: in_size
    #     +24: out_size
    #     +32: total_ead
    #     +40: total_sa_rwa
    #     +48: exp_base (in_base + 64 + s*24)
    #     +56: out_exp_base (out_base + 64 + s*40)
    #   [sp +  64 .. 143]: NEON kernel args (16-byte aligned!):
    #     +64:  lgd_add (16B splat)
    #     +80:  scale_12_5 (16B splat)
    #     +96:  ead (16B pair)
    #     +112: m (16B pair)
    #     +128: s_eur_m (16B pair)
    #   [sp + 144 .. 191]: extra scalars:
    #     +144: confidence
    #     +152: output_floor_pct
    #     +160: s_idx
    #     +168: n_bytes (n_exposures * 8)
    #   [sp + 192 .. 335]: struct stat st_in  (144 B)
    #   [sp + 336 .. 479]: struct stat st_out (144 B)
    # Total frame = 512 bytes!
    a.sub_imm(SP, SP, 512, allow_sp=True)

    # Load PC-relative constant pool base into x28
    a.adr(28, "CONST_POOL")

    # 1. Check argc == 3 (exit 1 otherwise)
    a.cmp_imm(0, 3)
    a.b_cond("ne", "exit_1")
    a.ldr_x(2, 1, 8)             # argv[1] = in_path
    a.ldr_x(3, 1, 16)            # argv[2] = out_path
    a.str_x(2, SP, 0)
    a.str_x(3, SP, 8)

    # 2. open(in_path, O_RDONLY, 0)
    a.mov_reg(0, 2)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.mov_reg(24, 0)             # x24 = in_fd

    # 3. fstat64(in_fd, &st_in)
    a.mov_reg(0, 24)
    a.add_imm(1, SP, 192, allow_sp=True)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "exit_2")

    # 4. Check in_size >= 64 (aliasing is checked TOCTOU-free via fstat64 on opened out_fd)
    a.ldr_x(0, SP, 192 + STAT_ST_SIZE_OFF)
    a.str_x(0, SP, 16)           # save in_size
    a.cmp_imm(0, 64)
    a.b_cond("lt", "exit_4")

    # 6. mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0)
    a.movz(0, 0)
    a.ldr_x(1, SP, 16)
    a.movz(2, PROT_READ)
    a.movz(3, MAP_PRIVATE)
    a.mov_reg(4, 24)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.mov_reg(19, 0)             # x19 = in_base

    # 7. Dispatch magic & version
    a.ldr_w(0, 19, 0)            # magic
    a.ldr_w(1, 19, 4)            # version
    a.cmp_imm(1, VERSION)
    a.b_cond("ne", "exit_4")

    a.mov_imm64(2, MAGIC_PROBE)
    a.cmp_reg(0, 2)
    a.b_cond("eq", "handle_math_probe")

    a.mov_imm64(2, MAGIC_IN)
    a.cmp_reg(0, 2)
    a.b_cond("ne", "exit_4")

    # =========================================================================
    # IRB1 PIPELINE: Validate header, finiteness, domains, compute CRE31
    # =========================================================================
    a.ldr_x(21, 19, 8)           # x21 = n_exposures
    a.cbz(21, "exit_4")
    a.mov_imm64(0, MAX_EXPOSURES)
    a.cmp_reg(21, 0)
    a.b_cond("hi", "exit_4")

    a.ldr_w(22, 19, 16)          # x22 = n_scenarios
    a.cbz(22, "exit_4")
    a.movz(0, MAX_SCENARIOS)
    a.cmp_reg(22, 0)
    a.b_cond("hi", "exit_4")

    a.ldr_w(23, 19, 20)          # x23 = flags
    a.mov_imm64(0, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(1, 23, 0)
    a.cbnz(1, "exit_4")
    # Reject flag 0x2 (legacy 3bp PD floor) when flag 0x1 (input floors) is unset
    a.tbz(23, 1, "flags_valid")
    a.tbz(23, 0, "exit_4")
    a.label("flags_valid")

    # Validate header confidence (finite, 0.5 <= c < 1.0) & floor (finite, 0 <= f <= 1)
    a.ldr_x(0, 19, 24)
    a.lsr_imm(1, 0, 52)
    a.movz(2, 0x7FF)
    a.and_reg(1, 1, 2)
    a.cmp_reg(1, 2)
    a.b_cond("eq", "exit_4")
    a.ldr_d(0, 19, 24)
    a.str_d(0, SP, 144)
    a.ldr_const(1, "HALF")
    a.fcmp_d(0, 1)
    a.b_cond("lt", "exit_4")
    a.ldr_const(1, "ONE")
    a.fcmp_d(0, 1)
    a.b_cond("ge", "exit_4")

    a.ldr_x(0, 19, 32)
    a.lsr_imm(1, 0, 52)
    a.movz(2, 0x7FF)
    a.and_reg(1, 1, 2)
    a.cmp_reg(1, 2)
    a.b_cond("eq", "exit_4")
    a.ldr_d(0, 19, 32)
    a.str_d(0, SP, 152)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_4")
    a.ldr_const(1, "ONE")
    a.fcmp_d(0, 1)
    a.b_cond("gt", "exit_4")

    # Overflow-checked expected input size: 64 + s*24 + n*56
    a.movz(0, 24)
    a.mul(1, 22, 0)              # s * 24
    a.add_imm(2, 1, 64)          # 64 + s*24
    a.add_reg(3, 19, 2)          # exp_base = in_base + 64 + s*24
    a.str_x(3, SP, 48)
    a.movz(0, 56)
    a.mul(4, 21, 0)              # n * 56
    a.add_reg(2, 2, 4)           # expected_in_size
    a.ldr_x(5, SP, 16)           # actual st_size
    a.cmp_reg(2, 5)
    a.b_cond("ne", "exit_4")

    # Save n_bytes = n * 8
    a.lsl_imm(0, 21, 3)
    a.str_x(0, SP, 168)

    # --- PASS 1: Strict finiteness scan over ALL (3*s + 6*n) contiguous doubles ---
    # Exponent mask 0x7FF catches BOTH NaN AND +/-Inf! Returns exit 5.
    a.movz(0, 3)
    a.mul(1, 22, 0)              # 3*s
    a.movz(0, 6)
    a.mul(2, 21, 0)              # 6*n
    a.add_reg(3, 1, 2)           # total_doubles = 3*s + 6*n
    a.add_imm(4, 19, 64)         # ptr = in_base + 64
    a.movz(5, 0x7FF)
    a.label("fin_loop")
    a.ldr_x(6, 4, 0)
    a.lsr_imm(6, 6, 52)
    a.and_reg(6, 6, 5)
    a.cmp_reg(6, 5)
    a.b_cond("eq", "exit_5")
    a.add_imm(4, 4, 8)
    a.sub_imm(3, 3, 1)
    a.cbnz(3, "fin_loop")

    # --- PASS 2: Strict domain validation on scenario table (exit 6) ---
    a.movz(0, 0)                 # s_idx = 0
    a.lsl_imm(1, 22, 3)          # s_bytes = s * 8
    a.add_imm(2, 19, 64)         # ptr_pd_mult
    a.add_reg(3, 2, 1)           # ptr_lgd_mult
    a.add_reg(4, 3, 1)           # ptr_lgd_add
    a.label("scen_dom_loop")
    a.lsl_imm(5, 0, 3)
    a.ldr_d_reg(0, 2, 5)         # pd_mult > 0
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_6")
    a.ldr_d_reg(0, 3, 5)         # lgd_mult >= 0
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    a.ldr_d_reg(0, 4, 5)         # lgd_add >= 0
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    a.add_imm(0, 0, 1)
    a.cmp_reg(0, 22)
    a.b_cond("lo", "scen_dom_loop")

    # --- PASS 3: Strict domain validation on exposure arrays (exit 6) ---
    # pd in (0,1), lgd in [0,1], ead >= 0, m in [1,5], s >= 0, sa_rw >= 0, cls <= 5
    a.ldr_x(1, SP, 168)          # n_bytes = n * 8
    a.ldr_x(2, SP, 48)           # x2 = pd_ptr
    a.add_reg(3, 2, 1)           # x3 = lgd_ptr
    a.add_reg(4, 3, 1)           # x4 = ead_ptr
    a.add_reg(5, 4, 1)           # x5 = m_ptr
    a.add_reg(6, 5, 1)           # x6 = s_ptr
    a.add_reg(7, 6, 1)           # x7 = sa_rw_ptr
    a.add_reg(8, 7, 1)           # x8 = cls_ptr
    a.ldr_const(1, "ONE")
    a.ldr_const(2, "VAL_FIVE")
    a.movz(9, 0)                 # byte offset
    a.label("exp_dom_loop")
    # 0 < pd < 1
    a.ldr_d_reg(0, 2, 9)
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_6")
    a.fcmp_d(0, 1)
    a.b_cond("ge", "exit_6")
    # 0 <= lgd <= 1
    a.ldr_d_reg(0, 3, 9)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 1)
    a.b_cond("gt", "exit_6")
    # ead >= 0
    a.ldr_d_reg(0, 4, 9)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    # 1 <= m <= 5
    a.ldr_d_reg(0, 5, 9)
    a.fcmp_d(0, 1)
    a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 2)
    a.b_cond("gt", "exit_6")
    # s >= 0
    a.ldr_d_reg(0, 6, 9)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    # sa_rw >= 0
    a.ldr_d_reg(0, 7, 9)
    a.fcmp_d_zero(0)
    a.b_cond("lt", "exit_6")
    # cls <= 5
    a.ldr_x_reg(10, 8, 9)
    a.cmp_imm(10, 5)
    a.b_cond("hi", "exit_6")

    a.add_imm(9, 9, 8)
    a.cmp_reg(9, 1)
    a.b_cond("lo", "exp_dom_loop")

    # 8. Compute output file size and create/ftruncate/mmap output
    a.movz(0, 40)
    a.mul(1, 22, 0)              # s * 40
    a.add_imm(2, 1, 64)          # 64 + s * 40
    a.tbnz(23, 3, "out_sz_summary_only")
    a.lsl_imm(3, 21, 5)          # n * 32
    a.add_reg(2, 2, 3)
    a.label("out_sz_summary_only")
    a.str_x(2, SP, 24)           # save out_size

    # TOCTOU-free open (NO O_TRUNC) -> fstat64(out_fd) -> alias check -> ftruncate(0) -> ftruncate(out_size) -> mmap
    a.bl("open_output_safe")

    # Compute out_exp_base = out_base + 64 + s * 40 (only when full per-exposure output active)
    a.tbnz(23, 3, "skip_out_exp_base")
    a.movz(0, 40)
    a.mul(1, 22, 0)
    a.add_imm(1, 1, 64)
    a.add_reg(1, 20, 1)
    a.str_x(1, SP, 56)
    a.label("skip_out_exp_base")

    # Set scale_12_5 slot at [sp + 80]
    a.ldr_const(0, "RWA_125")
    a.tbz(23, 2, "use_scale_100")
    a.ldr_const(0, "RWA_125_106")
    a.label("use_scale_100")
    a.str_q(0, SP, 80)

    # =========================================================================
    # TIMED COMPUTE REGION (CNTVCT_EL0 delta covers ONLY pure compute!)
    # =========================================================================
    a.isb()
    a.mrs_cntvct(26)             # x26 = t0

    # Live computation of Phi^{-1}(confidence) via our own vec_phi_inv!
    a.ldr_d(0, SP, 144)
    a.dup_2d_elem0(0, 0)
    a.bl("vec_phi_inv")
    a.dup_2d_elem0(24, 0)        # v24 = splatted Phi^{-1}(alpha)

    # Precompute total_ead & total_sa_rwa in NEON .2d
    a.ldr_x(1, SP, 168)          # n_bytes
    a.ldr_x(2, SP, 48)           # pd_ptr
    a.add_reg(3, 2, 1)           # lgd_ptr
    a.add_reg(4, 3, 1)           # ead_ptr
    a.add_reg(5, 4, 1)           # m_ptr
    a.add_reg(6, 5, 1)           # s_ptr
    a.add_reg(7, 6, 1)           # sa_rw_ptr
    a.ldr_const(22, "ZERO")      # acc_ead
    a.ldr_const(23, "ZERO")      # acc_sa_rwa
    a.movz(9, 0)
    # Process 2 exposures per iteration
    a.mov_imm64(10, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(11, 1, 10)         # even_bytes = n_bytes & ~15
    a.cbz(11, "ead_sa_tail")
    a.label("ead_sa_loop")
    a.ldr_q_reg(0, 4, 9)         # ead pair
    a.ldr_q_reg(1, 7, 9)         # sa_rw pair
    a.fadd_2d(22, 22, 0)
    a.fmla_2d(23, 0, 1)
    a.add_imm(9, 9, 16)
    a.cmp_reg(9, 11)
    a.b_cond("lo", "ead_sa_loop")

    a.label("ead_sa_tail")
    a.faddp_d(22, 22)
    a.faddp_d(23, 23)
    a.tbz(21, 0, "ead_sa_done")  # even n?
    a.ldr_d_reg(0, 4, 9)
    a.ldr_d_reg(1, 7, 9)
    a.fadd_d(22, 22, 0)
    a.fmul_d(0, 0, 1)
    a.fadd_d(23, 23, 0)
    a.label("ead_sa_done")
    a.str_d(22, SP, 32)          # total_ead
    a.str_d(23, SP, 40)          # total_sa_rwa

    # --- Outer Scenario Loop: s_idx = 0 .. n_scenarios - 1 ---
    a.mov_imm64(17, 0xFFFFFFFFFFFFFFFF)  # sticky runtime domain/pole/K validity mask
    a.movz(0, 0)
    a.str_x(0, SP, 160)          # s_idx = 0
    a.label("scenario_loop")
    a.ldr_x(12, SP, 160)         # x12 = s_idx
    a.lsl_imm(13, 12, 3)         # s_idx * 8
    a.lsl_imm(14, 22, 3)         # s * 8
    a.add_imm(15, 19, 64)        # ptr_pd_mult
    a.ldr_d_reg(30, 15, 13)
    a.dup_2d_elem0(30, 30)       # v30 = pd_mult
    a.add_reg(15, 15, 14)        # ptr_lgd_mult
    a.ldr_d_reg(31, 15, 13)
    a.dup_2d_elem0(31, 31)       # v31 = lgd_mult
    a.add_reg(15, 15, 14)        # ptr_lgd_add
    a.ldr_d_reg(0, 15, 13)
    a.dup_2d_elem0(0, 0)
    a.str_q(0, SP, 64)           # [sp + 64] = lgd_add

    # Zero scenario accumulators
    a.ldr_const(22, "ZERO")      # acc_el
    a.ldr_const(23, "ZERO")      # acc_irb_rwa

    # Set up exposure array pointers in x4..x10 (preserved by all math subroutines!)
    # Note: vec_erfc_pos / vec_phi / vec_phi_inv clobber ONLY x0..x3!
    # So x4..x17 are 100% preserved across ALL subroutine calls!
    a.ldr_x(11, SP, 168)         # x11 = n_bytes
    a.ldr_x(4, SP, 48)           # x4  = pd_ptr
    a.add_reg(5, 4, 11)          # x5  = lgd_ptr
    a.add_reg(6, 5, 11)          # x6  = ead_ptr
    a.add_reg(7, 6, 11)          # x7  = m_ptr
    a.add_reg(8, 7, 11)          # x8  = s_ptr
    a.add_reg(9, 8, 11)          # x9  = sa_rw_ptr
    a.add_reg(10, 9, 11)         # x10 = cls_ptr

    # Determine write_per_exp flag in x15: 1 iff (s_idx == 0 && !(flags & 8))
    a.movz(15, 0)
    a.cbnz(12, "no_write_exp")
    a.tbnz(23, 3, "no_write_exp")
    a.movz(15, 1)
    a.label("no_write_exp")

    # x13 = even_bytes = n_bytes & ~15; x14 = byte offset i*8
    a.mov_imm64(0, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(13, 11, 0)
    a.movz(14, 0)
    a.cbz(13, "exp_odd_tail")

    # --- Inner NEON .2d Exposure Pair Loop (2 exposures per iteration!) ---
    a.label("exp_pair_loop")
    a.ldr_q_reg(25, 4, 14)       # pd pair
    a.ldr_q_reg(26, 5, 14)       # lgd pair
    a.ldr_q_reg(0, 6, 14)        # ead pair
    a.str_q(0, SP, 96)
    a.ldr_q_reg(1, 7, 14)        # m pair
    a.str_q(1, SP, 112)
    a.ldr_q_reg(2, 8, 14)        # s pair
    a.str_q(2, SP, 128)
    a.ldr_q_reg(29, 10, 14)      # cls pair

    a.bl("cre31_pair_kernel")    # returns v27=R, v28=K, v0=EL, v1=RWA

    a.cbz(15, "exp_pair_next")
    a.ldr_x(2, SP, 56)           # out_R_ptr
    a.str_q_reg(27, 2, 14)
    a.add_reg(2, 2, 11)          # out_K_ptr
    a.str_q_reg(28, 2, 14)
    a.add_reg(2, 2, 11)          # out_EL_ptr
    a.str_q_reg(0, 2, 14)
    a.add_reg(2, 2, 11)          # out_RWA_ptr
    a.str_q_reg(1, 2, 14)

    a.label("exp_pair_next")
    a.add_imm(14, 14, 16)
    a.cmp_reg(14, 13)
    a.b_cond("lo", "exp_pair_loop")

    # --- Odd Tail Element (if N is odd) ---
    a.label("exp_odd_tail")
    a.tbz(21, 0, "scenario_store")
    # Duplicate lane 0 into lane 1 for pd/lgd/m/s/cls so lane 1 never causes false pole errors,
    # and set lane 1 EAD = 0.0 so lane 1 contributes 0.0 to EL and RWA accumulators.
    a.ldr_d_reg(25, 4, 14)
    a.dup_2d_elem0(25, 25)
    a.ldr_d_reg(26, 5, 14)
    a.dup_2d_elem0(26, 26)
    a.ldr_const(1, "ZERO")
    a.ldr_x_reg(0, 6, 14)
    a.ins_d(1, 0, 0)
    a.str_q(1, SP, 96)
    a.ldr_d_reg(1, 7, 14)
    a.dup_2d_elem0(1, 1)
    a.str_q(1, SP, 112)
    a.ldr_d_reg(1, 8, 14)
    a.dup_2d_elem0(1, 1)
    a.str_q(1, SP, 128)
    a.ldr_d_reg(29, 10, 14)
    a.dup_2d_elem0(29, 29)

    a.bl("cre31_pair_kernel")

    a.cbz(15, "scenario_store")
    a.ldr_x(2, SP, 56)           # store lane 0 ONLY (str_d_reg)
    a.str_d_reg(27, 2, 14)
    a.add_reg(2, 2, 11)
    a.str_d_reg(28, 2, 14)
    a.add_reg(2, 2, 11)
    a.str_d_reg(0, 2, 14)
    a.add_reg(2, 2, 11)
    a.str_d_reg(1, 2, 14)

    # --- Store Scenario Summary (5 doubles = 40 bytes) ---
    a.label("scenario_store")
    a.faddp_d(22, 22)            # total_el
    a.faddp_d(23, 23)            # total_irb_rwa
    a.ldr_d(0, SP, 32)           # total_ead
    a.ldr_d(1, SP, 40)           # total_sa_rwa
    a.ldr_d(2, SP, 152)          # output_floor_pct
    a.fmul_d(2, 1, 2)            # floor_pct * total_sa_rwa
    a.fmax_d(2, 23, 2)           # floored_rwa = max(irb_rwa, floor * sa_rwa)

    # Reject any runtime pole/K<0/pd<DBL_MIN or non-finite output/aggregate (exit 6, no IRBO header)
    a.add_imm(3, 17, 1)
    a.cbnz(3, "cleanup_exit_6")
    a.movz(4, 0x7FF)
    for dreg in (0, 22, 23, 1, 2):
        a.fmov_x_d(3, dreg)
        a.lsr_imm(3, 3, 52)
        a.and_reg(3, 3, 4)
        a.cmp_reg(3, 4)
        a.b_cond("eq", "cleanup_exit_6")

    a.ldr_x(12, SP, 160)         # s_idx
    a.movz(3, 40)
    a.mul(3, 12, 3)
    a.add_imm(3, 3, 64)
    a.add_reg(3, 20, 3)          # out_base + 64 + s_idx * 40
    a.str_d(0, 3, 0)             # total_ead
    a.str_d(22, 3, 8)            # total_el
    a.str_d(23, 3, 16)           # total_irb_rwa
    a.str_d(1, 3, 24)            # total_sa_rwa
    a.str_d(2, 3, 32)            # floored_rwa

    a.add_imm(12, 12, 1)
    a.str_x(12, SP, 160)
    a.cmp_reg(12, 22)
    a.b_cond("lo", "scenario_loop")

    # End timed compute region!
    a.isb()
    a.mrs_cntvct(27)             # x27 = t1

    # Write 64-byte IRBO output header
    a.mov_imm64(0, MAGIC_OUT)
    a.str_w(0, 20, 0)
    a.movz(0, VERSION)
    a.str_w(0, 20, 4)
    a.str_x(21, 20, 8)           # n_exposures
    a.str_w(22, 20, 16)          # n_scenarios
    a.str_w(23, 20, 20)          # flags
    a.sub_reg(0, 27, 26)         # compute_ticks = t1 - t0
    a.str_x(0, 20, 24)
    a.mrs_cntfrq(0)              # live CNTFRQ_EL0
    a.str_x(0, 20, 32)
    a.str_d(24, 20, 40)          # phi_inv_alpha
    a.mov_reg(0, 21)
    a.tbz(23, 3, "hdr_per_exp_set")
    a.movz(0, 0)
    a.label("hdr_per_exp_set")
    a.str_x(0, 20, 48)
    a.str_x(XZR, 20, 56)

    # Cleanup & exit(0)
    a.mov_reg(0, 20)
    a.ldr_x(1, SP, 24)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 25)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.mov_reg(0, 19)
    a.ldr_x(1, SP, 16)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 24)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc()

    # =========================================================================
    # IRBM MATH-PROBE MODE (direct accuracy check on shipped binary!)
    # Input:  64B hdr + z_in[n] + p_in[n] + x_exp_in[n] + x_log_in[n]
    # Output: 64B hdr + phi[n]  + phi_inv[n] + exp[n]   + log[n]
    # =========================================================================
    a.label("handle_math_probe")
    a.ldr_x(21, 19, 8)           # n_points
    a.cbz(21, "exit_4")
    a.mov_imm64(0, MAX_EXPOSURES)
    a.cmp_reg(21, 0)
    a.b_cond("hi", "exit_4")
    a.lsl_imm(1, 21, 5)          # n * 32
    a.add_imm(2, 1, 64)          # 64 + n * 32
    a.ldr_x(3, SP, 16)
    a.cmp_reg(2, 3)
    a.b_cond("ne", "exit_4")
    a.str_x(2, SP, 24)           # out_size = in_size

    # Finiteness check across all 4*n doubles (exit 5)
    a.lsl_imm(3, 21, 2)          # 4*n
    a.add_imm(4, 19, 64)
    a.movz(5, 0x7FF)
    a.label("probe_fin_loop")
    a.ldr_x(6, 4, 0)
    a.lsr_imm(6, 6, 52)
    a.and_reg(6, 6, 5)
    a.cmp_reg(6, 5)
    a.b_cond("eq", "exit_5")
    a.add_imm(4, 4, 8)
    a.sub_imm(3, 3, 1)
    a.cbnz(3, "probe_fin_loop")

    # Domain check: DBL_MIN <= p_in < 1, x_exp_in <= 709.0, x_log_in >= DBL_MIN (exit 6)
    a.lsl_imm(11, 21, 3)         # n_bytes = n * 8
    a.add_imm(4, 19, 64)         # z_in
    a.add_reg(5, 4, 11)          # p_in
    a.add_reg(6, 5, 11)          # x_exp_in
    a.add_reg(7, 6, 11)          # x_log_in
    a.ldr_const(1, "ONE")
    a.ldr_const(2, "DBL_MIN")
    a.ldr_const(3, "EXP_MAX_PROBE")
    a.movz(9, 0)
    a.label("probe_dom_loop")
    a.ldr_d_reg(0, 5, 9)
    a.fcmp_d(0, 2)               # p_in >= DBL_MIN (rejects <=0 and positive subnormals)
    a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 1)               # p_in < 1.0
    a.b_cond("ge", "exit_6")
    a.ldr_d_reg(0, 6, 9)
    a.fcmp_d(0, 3)               # x_exp_in <= 709.0 (prevents exp2 exponent overflow)
    a.b_cond("gt", "exit_6")
    a.ldr_d_reg(0, 7, 9)
    a.fcmp_d(0, 2)               # x_log_in >= DBL_MIN (rejects <=0 and positive subnormals)
    a.b_cond("lt", "exit_6")
    a.add_imm(9, 9, 8)
    a.cmp_reg(9, 11)
    a.b_cond("lo", "probe_dom_loop")

    # TOCTOU-free open (NO O_TRUNC) -> fstat64(out_fd) -> alias check -> ftruncate -> mmap
    a.bl("open_output_safe")

    a.lsl_imm(11, 21, 3)         # n_bytes
    a.add_imm(4, 19, 64)         # in_z
    a.add_reg(5, 4, 11)          # in_p
    a.add_reg(6, 5, 11)          # in_xexp
    a.add_reg(7, 6, 11)          # in_xlog
    a.add_imm(8, 20, 64)         # out_phi
    a.add_reg(9, 8, 11)          # out_phi_inv
    a.add_reg(10, 9, 11)         # out_exp
    a.add_reg(12, 10, 11)        # out_log

    a.isb()
    a.mrs_cntvct(26)

    a.mov_imm64(0, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(13, 11, 0)         # even_bytes
    a.movz(14, 0)
    a.cbz(13, "probe_odd_tail")
    a.label("probe_pair_loop")
    a.ldr_q_reg(0, 4, 14)
    a.bl("vec_phi")
    a.str_q_reg(0, 8, 14)

    a.ldr_q_reg(0, 5, 14)
    a.bl("vec_phi_inv")
    a.str_q_reg(0, 9, 14)

    a.ldr_q_reg(0, 6, 14)
    a.bl("vec_exp")
    a.str_q_reg(0, 10, 14)

    a.ldr_q_reg(0, 7, 14)
    a.bl("vec_log")
    a.str_q_reg(0, 12, 14)

    a.add_imm(14, 14, 16)
    a.cmp_reg(14, 13)
    a.b_cond("lo", "probe_pair_loop")

    a.label("probe_odd_tail")
    a.tbz(21, 0, "probe_done")
    a.ldr_d_reg(0, 4, 14)
    a.dup_2d_elem0(0, 0)
    a.bl("vec_phi")
    a.str_d_reg(0, 8, 14)

    a.ldr_d_reg(0, 5, 14)
    a.dup_2d_elem0(0, 0)
    a.bl("vec_phi_inv")
    a.str_d_reg(0, 9, 14)

    a.ldr_d_reg(0, 6, 14)
    a.dup_2d_elem0(0, 0)
    a.bl("vec_exp")
    a.str_d_reg(0, 10, 14)

    a.ldr_d_reg(0, 7, 14)
    a.dup_2d_elem0(0, 0)
    a.bl("vec_log")
    a.str_d_reg(0, 12, 14)

    a.label("probe_done")
    a.isb()
    a.mrs_cntvct(27)

    a.mov_imm64(0, MAGIC_PROBE)
    a.str_w(0, 20, 0)
    a.movz(0, VERSION)
    a.str_w(0, 20, 4)
    a.str_x(21, 20, 8)
    a.sub_reg(0, 27, 26)
    a.str_x(0, 20, 16)
    a.mrs_cntfrq(0)
    a.str_x(0, 20, 24)
    a.str_x(XZR, 20, 32)
    a.str_x(XZR, 20, 40)
    a.str_x(XZR, 20, 48)
    a.str_x(XZR, 20, 56)

    a.mov_reg(0, 20)
    a.ldr_x(1, SP, 24)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 25)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.mov_reg(0, 19)
    a.ldr_x(1, SP, 16)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 24)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc()

    # --- TOCTOU-Free Output Open, fstat64 Alias Check, ftruncate(0/out_size), mmap ---
    # Leaf routine: uses caller's SP directly (no SP adjustment), sets x25=out_fd, x20=out_base.
    a.label("open_output_safe")
    a.ldr_x(0, SP, 8)            # out_path
    a.movz(1, O_RDWR_CREAT)      # O_RDWR | O_CREAT (NO O_TRUNC!)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.mov_reg(25, 0)             # x25 = out_fd

    # fstat64(out_fd, &st_out) -- fail closed on error!
    a.mov_reg(0, 25)
    a.add_imm(1, SP, 336, allow_sp=True)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "out_open_fail_7")

    # Compare (st_dev, st_ino) between opened in_fd and opened out_fd BEFORE any ftruncate!
    a.ldr_w(0, SP, 192 + STAT_ST_DEV_OFF)
    a.ldr_w(1, SP, 336 + STAT_ST_DEV_OFF)
    a.cmp_w_reg(0, 1)
    a.b_cond("ne", "open_out_no_alias")
    a.ldr_x(0, SP, 192 + STAT_ST_INO_OFF)
    a.ldr_x(1, SP, 336 + STAT_ST_INO_OFF)
    a.cmp_reg(0, 1)
    a.b_cond("eq", "out_alias_exit_3")

    a.label("open_out_no_alias")
    # First truncate to 0, then size to out_size (guarantees zeroed header if compute fails)
    a.mov_reg(0, 25)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cs", "out_open_fail_7")

    a.mov_reg(0, 25)
    a.ldr_x(1, SP, 24)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cs", "out_open_fail_7")

    a.movz(0, 0)
    a.ldr_x(1, SP, 24)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_SHARED)
    a.mov_reg(4, 25)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "out_open_fail_7")
    a.mov_reg(20, 0)
    a.ret()

    a.label("out_alias_exit_3")
    a.mov_reg(0, 25)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.mov_reg(0, 19)
    a.ldr_x(1, SP, 16)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 24)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_3")

    a.label("out_open_fail_7")
    a.mov_reg(0, 25)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_7")

    a.label("cleanup_exit_6")
    a.mov_reg(0, 20)
    a.ldr_x(1, SP, 24)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 25)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.mov_reg(0, 19)
    a.ldr_x(1, SP, 16)
    a.movz(16, SYS_MUNMAP)
    a.svc()
    a.mov_reg(0, 24)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_6")

    # --- Deterministic Exit Stubs (1..7) ---
    for code in range(1, 8):
        a.label(f"exit_{code}")
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc()


def build_macho(code_bytes: bytes, const_bytes: bytes, text_off: int, const_off: int) -> bytes:
    """Wrap raw ARM64 machine code + const pool in a strict Apple Silicon Mach-O."""
    page = 0x4000
    text_seg_size = ((const_off + len(const_bytes) + page - 1) // page) * page
    assert text_seg_size <= 0xC000, f"__TEXT too large: {text_seg_size}"

    # Single defined symbol '_main' in __TEXT,__text -> nm -u returns rc=0 & empty!
    strtab = b"\x00_main\x00\x00\x00"  # 8-byte aligned
    symtab = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100000000 + text_off)
    symoff = text_seg_size
    stroff = symoff + len(symtab)
    le_size = len(symtab) + len(strtab)

    seg_pz = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0
    )
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", 0x100000000 + text_off, len(code_bytes),
        text_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const", b"__TEXT", 0x100000000 + const_off, len(const_bytes),
        const_off, 4, 0, 0, 0, 0, 0, 0,
    )
    seg_text = (
        struct.pack(
            "<II16sQQQQIIII",
            0x19, 72 + 160, b"__TEXT", 0x100000000, text_seg_size, 0, text_seg_size, 5, 5, 2, 0,
        )
        + sect_text
        + sect_const
    )
    seg_le = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT", 0x100000000 + text_seg_size, page, text_seg_size, le_size, 1, 1, 0, 0,
    )

    def lc_pad8(raw: bytes) -> bytes:
        rem = len(raw) % 8
        return raw + (b"\x00" * (8 - rem) if rem else b"")

    dylinker = lc_pad8(struct.pack("<III", 0x0E, 0, 12) + b"/usr/lib/dyld\x00")
    dylinker = struct.pack("<III", 0x0E, len(dylinker), 12) + dylinker[12:]

    dylib = lc_pad8(
        struct.pack("<IIIIII", 0x0C, 0, 24, 2, 0x05280000, 0x00010000)
        + b"/usr/lib/libSystem.B.dylib\x00"
    )
    dylib = struct.pack("<IIIIII", 0x0C, len(dylib), 24, 2, 0x05280000, 0x00010000) + dylib[24:]

    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off, 0)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_symtab = struct.pack("<IIIIII", 0x02, 24, symoff, 1, stroff, len(strtab))
    lc_dysymtab = struct.pack("<20I", 0x0B, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))

    cmds = seg_pz + seg_text + seg_le + dylinker + dylib + lc_main + lc_build + lc_symtab + lc_dysymtab
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 9, len(cmds), 0x00200085, 0)
    assert len(hdr) + len(cmds) <= text_off

    buf = bytearray(text_seg_size + le_size)
    buf[:len(hdr)] = hdr
    buf[len(hdr):len(hdr) + len(cmds)] = cmds
    buf[text_off:text_off + len(code_bytes)] = code_bytes
    buf[const_off:const_off + len(const_bytes)] = const_bytes
    buf[symoff:symoff + len(symtab)] = symtab
    buf[stroff:stroff + len(strtab)] = strtab
    return bytes(buf)


def compile_binary(out_path: Path = OUT_BIN) -> Path:
    asm = AArch64Asm()
    register_constants(asm)
    emit_program(asm)
    emit_cre31_pair_kernel(asm)
    emit_vec_phi_inv(asm)
    emit_vec_phi(asm)
    emit_vec_erfc_pos(asm)
    emit_vec_erf_small(asm)
    emit_vec_log(asm)
    emit_vec_exp(asm)

    text_off = 0x400
    raw_code_len = len(asm.insns) * 4
    const_rel = (raw_code_len + 15) & ~15
    code_bytes = asm.resolve(extra_labels={"CONST_POOL": const_rel})
    const_bytes = asm.const_bytes()

    macho = build_macho(code_bytes, const_bytes, text_off, text_off + const_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(macho)
    os.chmod(out_path, 0o755)
    subprocess.run(["codesign", "-s", "-", "-f", str(out_path)], check=True, capture_output=True)

    size = out_path.stat().st_size
    print(
        f"Compiled {out_path}: {size:,} bytes "
        f"(code={len(code_bytes):,} B, {len(asm.insns)} insns, const={len(const_bytes):,} B)"
    )
    if size > 65_536:
        raise RuntimeError(f"Binary size {size} exceeds 65,536 B limit!")
    return out_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_BIN
    compile_binary(out)
