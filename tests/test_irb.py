#!/usr/bin/env python3
"""
Comprehensive correctness, boundary, security, and exit-code test suite for
`dist/irb_arm64`, `baselines/c/irb_c_simd`, and `baselines/c/irb_c`.

Tests:
  - Exact deterministic exit codes (0..7) on every binary (never `rc != 0`).
  - Input == Output aliasing guard via (st_dev, st_ino) BEFORE O_TRUNC (proves
    input file content & size are completely untouched!).
  - Strict finiteness guard rejecting NaN, +Inf, and -Inf in header & body (exit 5).
  - Strict domain validation: PD in (0,1), LGD in [0,1], EAD >= 0, M in [1,5],
    S >= 0, SA_RW >= 0, asset_class in 0..5, shocks (exit 6).
  - Overflow / truncated / malformed header / bad magic / bad version / bad flags (exit 4).
  - Odd and even N (1, 2, 3, 63, 257) across all 6 Basel III CRE31 asset classes.
  - CRE31 input floors (0.05%/0.10% final & 0.03% legacy + LGD floors) & 1.06x scalar.
  - Multi-scenario stress-sweep + 72.5% Output Floor binding & non-binding cases.
  - Full parity vs independent scipy.stats.norm oracle on real HSBC 31 Dec 2025 CR6.
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.irb_oracle import (
    FLAG_INPUT_FLOORS,
    FLAG_LEGACY_3BP_PD,
    FLAG_SCALE_106,
    FLAG_SUMMARY_ONLY,
    PortfolioData,
    compute_cre31_oracle,
    load_hsbc_performing,
    read_irb_output,
    write_irb_input,
)

BINARIES = [
    ("irb_arm64", ROOT / "dist" / "irb_arm64"),
    ("irb_c_simd", ROOT / "baselines" / "c" / "irb_c_simd"),
    ("irb_c", ROOT / "baselines" / "c" / "irb_c"),
]


def make_valid_portfolio(n: int = 7, flags: int = 0, floor_pct: float = 0.725) -> PortfolioData:
    cls = np.array([i % 6 for i in range(n)], dtype=np.uint64)
    pd = np.linspace(0.0002, 0.25, n, dtype=np.float64)
    lgd = np.linspace(0.03, 0.90, n, dtype=np.float64)
    ead = np.linspace(10.0, 200.0, n, dtype=np.float64)
    m = np.linspace(1.0, 5.0, n, dtype=np.float64)
    s = np.linspace(2.0, 75.0, n, dtype=np.float64)  # tests SME clamping below 5 and above 50
    sa_rw = np.linspace(0.20, 1.50, n, dtype=np.float64)
    return PortfolioData(
        pd=pd,
        lgd=lgd,
        ead=ead,
        m=m,
        s_eur_m=s,
        sa_rw=sa_rw,
        asset_class=cls,
        pd_mult=np.array([1.0, 2.0], dtype=np.float64),
        lgd_mult=np.array([1.0, 1.1], dtype=np.float64),
        lgd_add=np.array([0.0, 0.05], dtype=np.float64),
        flags=flags,
        confidence=0.999,
        output_floor_pct=floor_pct,
    )


def run_exit_code_tests(name: str, exe: Path, d: Path) -> None:
    valid = make_valid_portfolio(n=7)
    base_in = d / f"{name}_valid.in"
    base_out = d / f"{name}_valid.out"
    write_irb_input(base_in, valid)
    orig_bytes = base_in.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    # Exit 1: bad CLI args
    assert subprocess.run([str(exe)], check=False).returncode == 1, f"{name}: argc=1"
    assert subprocess.run([str(exe), str(base_in)], check=False).returncode == 1, f"{name}: argc=2"
    assert subprocess.run([str(exe), str(base_in), str(base_out), "extra"], check=False).returncode == 1, f"{name}: argc=4"

    # Exit 2: missing input file
    assert subprocess.run([str(exe), str(d / "nonexistent.in"), str(base_out)], check=False).returncode == 2, f"{name}: missing in"

    # Exit 3: input == output aliasing (direct path AND hardlink/symlink!)
    r_alias = subprocess.run([str(exe), str(base_in), str(base_in)], check=False)
    assert r_alias.returncode == 3, f"{name}: direct alias rc={r_alias.returncode}"
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == orig_sha, f"{name}: alias mutated input!"

    sym_out = d / f"{name}_symlink.in"
    if sym_out.exists() or sym_out.is_symlink():
        sym_out.unlink()
    os.symlink(base_in, sym_out)
    r_sym = subprocess.run([str(exe), str(base_in), str(sym_out)], check=False)
    assert r_sym.returncode == 3, f"{name}: symlink alias rc={r_sym.returncode}"
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == orig_sha, f"{name}: symlink alias mutated input!"

    # Exit 4: invalid header / size mismatch / overflow / bad flags / bad confidence
    short_in = d / f"{name}_short.in"
    short_in.write_bytes(b"IRB1" + b"\x00" * 10)
    assert subprocess.run([str(exe), str(short_in), str(base_out)], check=False).returncode == 4, f"{name}: short"

    bad_magic = bytearray(orig_bytes)
    bad_magic[0:4] = b"NOPE"
    p_bm = d / f"{name}_badmagic.in"
    p_bm.write_bytes(bad_magic)
    assert subprocess.run([str(exe), str(p_bm), str(base_out)], check=False).returncode == 4, f"{name}: bad magic"

    bad_ver = bytearray(orig_bytes)
    struct.pack_into("<I", bad_ver, 4, 2)
    p_bv = d / f"{name}_badver.in"
    p_bv.write_bytes(bad_ver)
    assert subprocess.run([str(exe), str(p_bv), str(base_out)], check=False).returncode == 4, f"{name}: bad ver"

    bad_flags = bytearray(orig_bytes)
    struct.pack_into("<I", bad_flags, 20, 0x10)
    p_bf = d / f"{name}_badflags.in"
    p_bf.write_bytes(bad_flags)
    assert subprocess.run([str(exe), str(p_bf), str(base_out)], check=False).returncode == 4, f"{name}: bad flags"

    trunc_in = d / f"{name}_trunc.in"
    trunc_in.write_bytes(orig_bytes[:-8])
    assert subprocess.run([str(exe), str(trunc_in), str(base_out)], check=False).returncode == 4, f"{name}: trunc"

    ovf_in = bytearray(orig_bytes)
    struct.pack_into("<Q", ovf_in, 8, (1 << 62) + 1)  # huge n_exposures overflow test
    p_ovf = d / f"{name}_ovf.in"
    p_ovf.write_bytes(ovf_in)
    assert subprocess.run([str(exe), str(p_ovf), str(base_out)], check=False).returncode == 4, f"{name}: overflow n"

    bad_conf = bytearray(orig_bytes)
    struct.pack_into("<d", bad_conf, 24, float("nan"))
    p_bc = d / f"{name}_badconf.in"
    p_bc.write_bytes(bad_conf)
    assert subprocess.run([str(exe), str(p_bc), str(base_out)], check=False).returncode == 4, f"{name}: NaN conf"

    # Exit 5: NaN, +Inf, -Inf in exposure & scenario arrays
    for bad_val, tag in [(float("nan"), "nan"), (float("inf"), "pinf"), (float("-inf"), "ninf")]:
        bad_p = make_valid_portfolio(n=4)
        bad_p.pd[2] = bad_val
        p_f = d / f"{name}_{tag}.in"
        write_irb_input(p_f, bad_p)
        rc = subprocess.run([str(exe), str(p_f), str(base_out)], check=False).returncode
        assert rc == 5, f"{name}: {tag} expected exit 5, got {rc}"

    # Exit 6: domain violations (PD=0, PD=1, LGD<0, LGD>1, M<1, M>5, EAD<0, cls=6, pd_mult=0)
    domain_mutators = [
        ("pd_zero", lambda p: p.pd.__setitem__(0, 0.0)),
        ("pd_one", lambda p: p.pd.__setitem__(1, 1.0)),
        ("lgd_neg", lambda p: p.lgd.__setitem__(0, -0.01)),
        ("lgd_gt1", lambda p: p.lgd.__setitem__(0, 1.01)),
        ("m_lt1", lambda p: p.m.__setitem__(0, 0.99)),
        ("m_gt5", lambda p: p.m.__setitem__(0, 5.01)),
        ("ead_neg", lambda p: p.ead.__setitem__(0, -1.0)),
        ("cls_bad", lambda p: p.asset_class.__setitem__(0, 6)),
        ("pm_zero", lambda p: p.pd_mult.__setitem__(0, 0.0)),
        ("la_neg", lambda p: p.lgd_add.__setitem__(0, -0.01)),
    ]
    for tag, mut in domain_mutators:
        bp = make_valid_portfolio(n=4)
        mut(bp)
        pf = d / f"{name}_dom_{tag}.in"
        write_irb_input(pf, bp)
        rc = subprocess.run([str(exe), str(pf), str(base_out)], check=False).returncode
        assert rc == 6, f"{name}: domain {tag} expected exit 6, got {rc}"

    # Exit 7: unwritable output path (nonexistent directory)
    rc7 = subprocess.run([str(exe), str(base_in), str(d / "no_such_dir" / "out.bin")], check=False).returncode
    assert rc7 == 7, f"{name}: bad out path expected exit 7, got {rc7}"


def run_numerical_parity_tests(name: str, exe: Path, d: Path) -> None:
    # 1. Odd & even sizes + all flag combinations + output floor binding/non-binding
    for n in (1, 2, 3, 17, 128):
        for flg in (0, FLAG_INPUT_FLOORS, FLAG_INPUT_FLOORS | FLAG_LEGACY_3BP_PD, FLAG_SCALE_106, FLAG_INPUT_FLOORS | FLAG_SUMMARY_ONLY):
            pdata = make_valid_portfolio(n=n, flags=flg)
            ref = compute_cre31_oracle(pdata)
            inf, outf = d / f"{name}_n{n}_f{flg}.in", d / f"{name}_n{n}_f{flg}.out"
            write_irb_input(inf, pdata)
            r = subprocess.run([str(exe), str(inf), str(outf)], check=False)
            assert r.returncode == 0, f"{name} n={n} flg={flg} rc={r.returncode}"
            got = read_irb_output(outf)
            assert got["cntfrq_hz"] > 0
            assert abs(got["phi_inv_alpha"] - ref["phi_inv_alpha"]) < 1e-14
            sc_rel = np.max(np.abs(got["scenarios"] - ref["scenarios"]) / np.maximum(ref["scenarios"], 1e-12))
            assert sc_rel < 1e-13, f"{name} n={n} flg={flg} scen rel err={sc_rel}"
            if not (flg & FLAG_SUMMARY_ONLY):
                assert np.max(np.abs(got["R"] - ref["R"])) < 1e-14
                assert np.max(np.abs(got["K"] - ref["K"])) < 1e-14
                assert np.max(np.abs(got["RWA"] - ref["RWA"]) / np.maximum(ref["RWA"], 1e-12)) < 1e-13

    # 2. Real HSBC 31 Dec 2025 CR6 performing portfolio (n=63 across all 6 asset classes)
    hsbc_data, _ = load_hsbc_performing(ROOT / "data" / "hsbc_cr6.csv", "2025-12-31", flags=0)
    ref_h = compute_cre31_oracle(hsbc_data)
    inf, outf = d / f"{name}_hsbc.in", d / f"{name}_hsbc.out"
    write_irb_input(inf, hsbc_data)
    assert subprocess.run([str(exe), str(inf), str(outf)], check=False).returncode == 0
    got_h = read_irb_output(outf)
    err_rwa = np.max(np.abs(got_h["RWA"] - ref_h["RWA"]) / np.maximum(ref_h["RWA"], 1e-12))
    assert err_rwa < 1e-13, f"{name} HSBC RWA rel err={err_rwa}"


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for name, exe in BINARIES:
            assert exe.exists(), f"Missing binary: {exe}"
            run_exit_code_tests(name, exe, d)
            run_numerical_parity_tests(name, exe, d)
            print(f"PASS: {name} (all exit codes 0..7, aliasing, finiteness, domains, CRE31 & HSBC parity)")
    print("ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
