#!/usr/bin/env python3
"""
Comprehensive correctness, boundary, security, and exit-code test suite for
`dist/irb_arm64`, `baselines/c/irb_c_simd`, and `baselines/c/irb_c` (plus Python oracle).

Tests:
  - Exact deterministic exit codes (0..7) on every binary (never `rc != 0`).
  - TOCTOU-free Input == Output aliasing guard via fstat64(in_fd) vs fstat64(out_fd)
    BEFORE ftruncate on direct path, symlink, AND real hardlink (proves input content
    and SHA-256 are completely untouched on both IRB1 and IRBM modes!).
  - Strict header validation (bad magic/version/flags, flag 0x2 without 0x1, bad/NaN
    confidence & output_floor_pct, size mismatch, overflow n_exposures -> exit 4).
  - Strict finiteness guard rejecting NaN, +Inf, and -Inf in exposure & scenario body (exit 5).
  - Strict domain & runtime safety validation: PD in (0,1), LGD in [0,1], EAD >= 0,
    M in [1,5], S >= 0, SA_RW >= 0, asset_class in 0..5, shocks, maturity denominator
    pole (PD=1e-6 floors off with M=2.5 and M=1.0), finite-input output overflow
    (EAD=1e308 * SA_RW=2 and IRB RWA overflow), and IRBM probe bounds (exp>709,
    subnormal log) -> exit 6 (and ValueError in Python oracle).
  - Odd and even N (1, 2, 3, 17, 63, 128, 257) across all 6 Basel III CRE31 asset classes,
    all valid flag combinations, and explicit binding & non-binding 72.5% output floor checks.
  - Full per-exposure R, K, EL, RWA parity vs independent scipy.stats.norm oracle on
    synthetic portfolios and HSBC 31 Dec 2025 CR6 (63 matched performing bands).
  - Fail-closed manifest CLI enforcement (`scripts/fetch_data.py`).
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
    write_math_probe,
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

    # Exit 3: input == output aliasing (direct path, symlink, AND real hardlink!)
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

    hard_out = d / f"{name}_hardlink.in"
    if hard_out.exists():
        hard_out.unlink()
    os.link(base_in, hard_out)
    r_hard = subprocess.run([str(exe), str(base_in), str(hard_out)], check=False)
    assert r_hard.returncode == 3, f"{name}: hardlink alias rc={r_hard.returncode}"
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == orig_sha, f"{name}: hardlink alias mutated input!"

    # Exit 4: invalid header / size mismatch / overflow / bad flags / flag 0x2 without 0x1 / bad conf & floor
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

    for flg_bad, tag in [(0x10, "unknown_flag"), (FLAG_LEGACY_3BP_PD, "flag2_without_flag1")]:
        bad_flags = bytearray(orig_bytes)
        struct.pack_into("<I", bad_flags, 20, flg_bad)
        p_bf = d / f"{name}_badflags_{tag}.in"
        p_bf.write_bytes(bad_flags)
        rc = subprocess.run([str(exe), str(p_bf), str(base_out)], check=False).returncode
        assert rc == 4, f"{name}: {tag} expected exit 4, got {rc}"

    trunc_in = d / f"{name}_trunc.in"
    trunc_in.write_bytes(orig_bytes[:-8])
    assert subprocess.run([str(exe), str(trunc_in), str(base_out)], check=False).returncode == 4, f"{name}: trunc"

    ovf_in = bytearray(orig_bytes)
    struct.pack_into("<Q", ovf_in, 8, (1 << 62) + 1)  # huge n_exposures overflow test
    p_ovf = d / f"{name}_ovf.in"
    p_ovf.write_bytes(ovf_in)
    assert subprocess.run([str(exe), str(p_ovf), str(base_out)], check=False).returncode == 4, f"{name}: overflow n"

    for off, val, tag in [
        (24, float("nan"), "conf_nan"),
        (24, float("inf"), "conf_inf"),
        (24, 0.49, "conf_low"),
        (24, 1.0, "conf_one"),
        (32, float("nan"), "floor_nan"),
        (32, -0.01, "floor_neg"),
        (32, 1.01, "floor_gt1"),
    ]:
        bh = bytearray(orig_bytes)
        struct.pack_into("<d", bh, off, val)
        p_bh = d / f"{name}_{tag}.in"
        p_bh.write_bytes(bh)
        rc = subprocess.run([str(exe), str(p_bh), str(base_out)], check=False).returncode
        assert rc == 4, f"{name}: {tag} expected exit 4, got {rc}"

    # Exit 5: NaN, +Inf, -Inf in exposure AND scenario arrays
    for bad_val, tag in [(float("nan"), "nan"), (float("inf"), "pinf"), (float("-inf"), "ninf")]:
        bad_p = make_valid_portfolio(n=4)
        bad_p.pd[2] = bad_val
        p_f = d / f"{name}_{tag}.in"
        write_irb_input(p_f, bad_p)
        rc = subprocess.run([str(exe), str(p_f), str(base_out)], check=False).returncode
        assert rc == 5, f"{name}: exp {tag} expected exit 5, got {rc}"

    for field in ("pd_mult", "lgd_mult", "lgd_add"):
        for bad_val, tag in [(float("nan"), "nan"), (float("inf"), "inf")]:
            bad_s = make_valid_portfolio(n=4)
            getattr(bad_s, field)[0] = bad_val
            p_sf = d / f"{name}_scen_{field}_{tag}.in"
            write_irb_input(p_sf, bad_s)
            rc = subprocess.run([str(exe), str(p_sf), str(base_out)], check=False).returncode
            assert rc == 5, f"{name}: scen {field} {tag} expected exit 5, got {rc}"

    # Exit 6: input domain violations (incl. negative S, SA_RW, LGD_mult)
    domain_mutators = [
        ("pd_zero", lambda p: p.pd.__setitem__(0, 0.0)),
        ("pd_one", lambda p: p.pd.__setitem__(1, 1.0)),
        ("lgd_neg", lambda p: p.lgd.__setitem__(0, -0.01)),
        ("lgd_gt1", lambda p: p.lgd.__setitem__(0, 1.01)),
        ("m_lt1", lambda p: p.m.__setitem__(0, 0.99)),
        ("m_gt5", lambda p: p.m.__setitem__(0, 5.01)),
        ("ead_neg", lambda p: p.ead.__setitem__(0, -1.0)),
        ("s_neg", lambda p: p.s_eur_m.__setitem__(0, -5.0)),
        ("sa_rw_neg", lambda p: p.sa_rw.__setitem__(0, -0.1)),
        ("cls_bad", lambda p: p.asset_class.__setitem__(0, 6)),
        ("pm_zero", lambda p: p.pd_mult.__setitem__(0, 0.0)),
        ("lm_neg", lambda p: p.lgd_mult.__setitem__(0, -0.5)),
        ("la_neg", lambda p: p.lgd_add.__setitem__(0, -0.01)),
    ]
    for tag, mut in domain_mutators:
        bp = make_valid_portfolio(n=4)
        mut(bp)
        pf = d / f"{name}_dom_{tag}.in"
        write_irb_input(pf, bp)
        rc = subprocess.run([str(exe), str(pf), str(base_out)], check=False).returncode
        assert rc == 6, f"{name}: domain {tag} expected exit 6, got {rc}"

    # Exit 6: Maturity denominator pole (PD=1e-6 wholesale, floors off) with M=2.5 AND M=1.0!
    for m_val, tag in [(2.5, "pole_m25"), (1.0, "pole_m10")]:
        pole_p = PortfolioData(
            pd=np.array([1e-6], dtype=np.float64),
            lgd=np.array([0.45], dtype=np.float64),
            ead=np.array([100.0], dtype=np.float64),
            m=np.array([m_val], dtype=np.float64),
            s_eur_m=np.array([50.0], dtype=np.float64),
            sa_rw=np.array([1.0], dtype=np.float64),
            asset_class=np.array([0], dtype=np.uint64),
            pd_mult=np.array([1.0], dtype=np.float64),
            lgd_mult=np.array([1.0], dtype=np.float64),
            lgd_add=np.array([0.0], dtype=np.float64),
            flags=0,
            confidence=0.999,
            output_floor_pct=0.725,
        )
        p_pole = d / f"{name}_{tag}.in"
        write_irb_input(p_pole, pole_p)
        rc = subprocess.run([str(exe), str(p_pole), str(base_out)], check=False).returncode
        assert rc == 6, f"{name}: {tag} expected exit 6, got {rc}"
        # Same PD=1e-6 with input floors ON lifts PD to 5bp and MUST succeed (rc=0)!
        pole_p.flags = FLAG_INPUT_FLOORS
        p_pole_fl = d / f"{name}_{tag}_floored.in"
        write_irb_input(p_pole_fl, pole_p)
        rc_fl = subprocess.run([str(exe), str(p_pole_fl), str(base_out)], check=False).returncode
        assert rc_fl == 0, f"{name}: {tag} floored expected exit 0, got {rc_fl}"

    # Exit 6: Finite-input output overflow (EAD=1e308 * SA_RW=2 and EAD=1e308 IRB RWA overflow)
    for lgd_val, m_val, sa_val, tag in [
        (0.45, 2.5, 2.0, "ovf_sa_rwa"),
        (0.90, 5.0, 0.0, "ovf_irb_rwa"),
    ]:
        ovf_p = PortfolioData(
            pd=np.array([0.05], dtype=np.float64),
            lgd=np.array([lgd_val], dtype=np.float64),
            ead=np.array([1e308], dtype=np.float64),
            m=np.array([m_val], dtype=np.float64),
            s_eur_m=np.array([50.0], dtype=np.float64),
            sa_rw=np.array([sa_val], dtype=np.float64),
            asset_class=np.array([0], dtype=np.uint64),
            pd_mult=np.array([1.0], dtype=np.float64),
            lgd_mult=np.array([1.0], dtype=np.float64),
            lgd_add=np.array([0.0], dtype=np.float64),
            flags=0,
            confidence=0.999,
            output_floor_pct=0.725,
        )
        p_ov = d / f"{name}_{tag}.in"
        write_irb_input(p_ov, ovf_p)
        rc = subprocess.run([str(exe), str(p_ov), str(base_out)], check=False).returncode
        assert rc == 6, f"{name}: {tag} expected exit 6, got {rc}"

    # IRBM math-probe exit codes: aliasing (3), bad size (4), NaN (5), exp>709 / subnormal log (6)
    z0 = np.array([0.0, 1.0], dtype=np.float64)
    p0 = np.array([0.5, 0.999], dtype=np.float64)
    xe0 = np.array([0.0, 1.0], dtype=np.float64)
    xl0 = np.array([1.0, 2.0], dtype=np.float64)
    pr_ok = d / f"{name}_probe_ok.in"
    write_math_probe(pr_ok, z0, p0, xe0, xl0)
    pr_sha = hashlib.sha256(pr_ok.read_bytes()).hexdigest()
    assert subprocess.run([str(exe), str(pr_ok), str(pr_ok)], check=False).returncode == 3, f"{name}: probe alias"
    assert hashlib.sha256(pr_ok.read_bytes()).hexdigest() == pr_sha, f"{name}: probe alias mutated input!"

    pr_trunc = d / f"{name}_probe_trunc.in"
    pr_trunc.write_bytes(pr_ok.read_bytes()[:-8])
    assert subprocess.run([str(exe), str(pr_trunc), str(base_out)], check=False).returncode == 4, f"{name}: probe trunc"

    pr_nan = d / f"{name}_probe_nan.in"
    write_math_probe(pr_nan, np.array([float("nan"), 1.0]), p0, xe0, xl0)
    assert subprocess.run([str(exe), str(pr_nan), str(base_out)], check=False).returncode == 5, f"{name}: probe nan"

    for zp, pp, xep, xlp, tag in [
        (z0, np.array([0.0, 0.5]), xe0, xl0, "probe_p_zero"),
        (z0, np.array([1e-315, 0.5]), xe0, xl0, "probe_p_subnorm"),
        (z0, p0, np.array([710.0, 1.0]), xl0, "probe_exp_ovf"),
        (z0, p0, xe0, np.array([0.0, 1.0]), "probe_log_zero"),
        (z0, p0, xe0, np.array([1e-315, 1.0]), "probe_log_subnorm"),
    ]:
        pf = d / f"{name}_{tag}.in"
        write_math_probe(pf, zp, pp, xep, xlp)
        rc = subprocess.run([str(exe), str(pf), str(base_out)], check=False).returncode
        assert rc == 6, f"{name}: {tag} expected exit 6, got {rc}"

    # Exit 7: unwritable output path (nonexistent directory)
    rc7 = subprocess.run([str(exe), str(base_in), str(d / "no_such_dir" / "out.bin")], check=False).returncode
    assert rc7 == 7, f"{name}: bad out path expected exit 7, got {rc7}"


def run_numerical_parity_tests(name: str, exe: Path, d: Path) -> None:
    # 1. Odd & even sizes (1, 2, 3, 17, 63, 128, 257) + all valid flag combinations
    valid_flags = (
        0,
        FLAG_INPUT_FLOORS,
        FLAG_INPUT_FLOORS | FLAG_LEGACY_3BP_PD,
        FLAG_SCALE_106,
        FLAG_INPUT_FLOORS | FLAG_SCALE_106,
        FLAG_INPUT_FLOORS | FLAG_LEGACY_3BP_PD | FLAG_SCALE_106,
        FLAG_SUMMARY_ONLY,
        FLAG_INPUT_FLOORS | FLAG_SUMMARY_ONLY,
    )
    for n in (1, 2, 3, 17, 63, 128, 257):
        for flg in valid_flags:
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
                assert np.max(np.abs(got["EL"] - ref["EL"]) / np.maximum(ref["EL"], 1e-12)) < 1e-14
                assert np.max(np.abs(got["RWA"] - ref["RWA"]) / np.maximum(ref["RWA"], 1e-12)) < 1e-13

    # 2. Explicit 72.5% Output Floor binding AND non-binding assertions
    p_bind = make_valid_portfolio(n=7, flags=0, floor_pct=0.725)
    p_bind.sa_rw[:] = 5.0  # forces 0.725 * SA_RWA >> IRB_RWA
    inf_b, outf_b = d / f"{name}_floor_bind.in", d / f"{name}_floor_bind.out"
    write_irb_input(inf_b, p_bind)
    assert subprocess.run([str(exe), str(inf_b), str(outf_b)], check=False).returncode == 0
    gb = read_irb_output(outf_b)["scenarios"][0]
    assert gb[4] > gb[2] and abs(gb[4] - 0.725 * gb[3]) < 1e-11, f"{name}: expected binding floor"

    p_nobind = make_valid_portfolio(n=7, flags=0, floor_pct=0.725)
    p_nobind.sa_rw[:] = 0.05  # forces IRB_RWA >> 0.725 * SA_RWA
    inf_nb, outf_nb = d / f"{name}_floor_nobind.in", d / f"{name}_floor_nobind.out"
    write_irb_input(inf_nb, p_nobind)
    assert subprocess.run([str(exe), str(inf_nb), str(outf_nb)], check=False).returncode == 0
    gnb = read_irb_output(outf_nb)["scenarios"][0]
    assert gnb[2] > 0.725 * gnb[3] and abs(gnb[4] - gnb[2]) < 1e-11, f"{name}: expected non-binding floor"

    # 3. Odd-tail retail exposure with tiny pd_mult (proves odd-tail lane 1 doesn't trigger false wholesale pole!)
    p_odd_ret = PortfolioData(
        pd=np.array([1e-5], dtype=np.float64),
        lgd=np.array([0.15], dtype=np.float64),
        ead=np.array([100.0], dtype=np.float64),
        m=np.array([2.5], dtype=np.float64),
        s_eur_m=np.array([50.0], dtype=np.float64),
        sa_rw=np.array([0.35], dtype=np.float64),
        asset_class=np.array([3], dtype=np.uint64),  # Retail Mortgage (no maturity adjustment)
        pd_mult=np.array([0.01], dtype=np.float64),  # eff PD = 1e-7 (would hit pole if wholesale!)
        lgd_mult=np.array([1.0], dtype=np.float64),
        lgd_add=np.array([0.0], dtype=np.float64),
        flags=0,
        confidence=0.999,
        output_floor_pct=0.725,
    )
    inf_r, outf_r = d / f"{name}_odd_ret.in", d / f"{name}_odd_ret.out"
    write_irb_input(inf_r, p_odd_ret)
    assert subprocess.run([str(exe), str(inf_r), str(outf_r)], check=False).returncode == 0
    ref_r = compute_cre31_oracle(p_odd_ret)
    got_r = read_irb_output(outf_r)
    assert np.max(np.abs(got_r["RWA"] - ref_r["RWA"]) / np.maximum(ref_r["RWA"], 1e-12)) < 1e-13

    # 4. Real HSBC 31 Dec 2025 CR6 matched performing sample (n=63 across 6 selected portfolios)
    hsbc_data, _ = load_hsbc_performing(ROOT / "data" / "hsbc_cr6.csv", "2025-12-31", flags=0)
    ref_h = compute_cre31_oracle(hsbc_data)
    inf, outf = d / f"{name}_hsbc.in", d / f"{name}_hsbc.out"
    write_irb_input(inf, hsbc_data)
    assert subprocess.run([str(exe), str(inf), str(outf)], check=False).returncode == 0
    got_h = read_irb_output(outf)
    assert np.max(np.abs(got_h["EL"] - ref_h["EL"]) / np.maximum(ref_h["EL"], 1e-12)) < 1e-14
    err_rwa = np.max(np.abs(got_h["RWA"] - ref_h["RWA"]) / np.maximum(ref_h["RWA"], 1e-12))
    assert err_rwa < 1e-13, f"{name} HSBC RWA rel err={err_rwa}"


def run_oracle_and_manifest_tests() -> None:
    # Verify Python oracle rejects flag 0x2 without 0x1, maturity pole, and output overflow
    bad_flg = make_valid_portfolio(n=2, flags=FLAG_LEGACY_3BP_PD)
    try:
        compute_cre31_oracle(bad_flg)
        raise AssertionError("Oracle should reject flag 0x2 without 0x1")
    except ValueError:
        pass

    pole = PortfolioData(
        pd=np.array([1e-6]), lgd=np.array([0.45]), ead=np.array([100.0]), m=np.array([2.5]),
        s_eur_m=np.array([50.0]), sa_rw=np.array([1.0]), asset_class=np.array([0], dtype=np.uint64),
        pd_mult=np.array([1.0]), lgd_mult=np.array([1.0]), lgd_add=np.array([0.0]), flags=0,
    )
    try:
        compute_cre31_oracle(pole)
        raise AssertionError("Oracle should reject maturity denominator pole")
    except ValueError:
        pass

    ovf = PortfolioData(
        pd=np.array([0.05]), lgd=np.array([0.45]), ead=np.array([1e308]), m=np.array([2.5]),
        s_eur_m=np.array([50.0]), sa_rw=np.array([2.0]), asset_class=np.array([0], dtype=np.uint64),
        pd_mult=np.array([1.0]), lgd_mult=np.array([1.0]), lgd_add=np.array([0.0]), flags=0,
    )
    try:
        compute_cre31_oracle(ovf)
        raise AssertionError("Oracle should reject infinite SA RWA overflow")
    except ValueError:
        pass

    # Verify fetch_data.py CLI rejects combining --verify with --extract or --update-manifest
    fd_script = str(ROOT / "scripts" / "fetch_data.py")
    assert subprocess.run([sys.executable, fd_script, "--verify", "--extract"], capture_output=True, check=False).returncode != 0
    assert subprocess.run([sys.executable, fd_script, "--verify", "--update-manifest"], capture_output=True, check=False).returncode != 0


def main() -> int:
    run_oracle_and_manifest_tests()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for name, exe in BINARIES:
            assert exe.exists(), f"Missing binary: {exe}"
            run_exit_code_tests(name, exe, d)
            run_numerical_parity_tests(name, exe, d)
            print(f"PASS: {name} (exit codes 0..7, hardlink/symlink aliasing, pole/overflow guards, CRE31 & HSBC parity)")
    print("ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
