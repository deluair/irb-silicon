#!/usr/bin/env python3
"""
Independent 50-digit arbitrary-precision (mpmath) verification of:
  1. Elementary & statistical kernels directly inside the shipped `dist/irb_arm64`
     binary via IRBM math-probe mode: Phi(z), Phi^{-1}(p), exp(x), ln(x)
     across p in [1e-12, 1-1e-12], z in [-8, +8], x_exp in [-700, 10], x_log in [1e-12, 100].
  2. Full BCBS CRE31 ASRF capital formula (R, b, K, EL, RWA) across all 6 Basel III
     asset classes (Corporate, SME, Large FI 1.25x AVCM, Retail Mortgage, QRRE, Other Retail).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.irb_oracle import (
    PortfolioData,
    read_irb_output,
    read_math_probe_output,
    write_irb_input,
    write_math_probe,
)

mp.mp.dps = 50


def mp_phi(z: float) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(-mp.mpf(z) / mp.sqrt(2))


def mp_phi_inv(p: float) -> mp.mpf:
    pm = mp.mpf(p)
    if pm <= mp.mpf("0.5"):
        return -mp.sqrt(2) * mp.erfinv(1 - 2 * pm)
    return mp.sqrt(2) * mp.erfinv(2 * pm - 1)


def _checked_rel_err(got_val: float, ref: mp.mpf, label: str) -> float:
    """NaN/Inf-safe relative error helper (never silently swallows NaN in max())."""
    fv = float(got_val)
    if not math.isfinite(fv):
        raise AssertionError(f"Non-finite output detected in {label}: {fv!r}")
    err = abs(fv) if ref == 0 else float(abs(mp.mpf(fv) - ref) / abs(ref))
    if not math.isfinite(err):
        raise AssertionError(f"Non-finite error computed in {label}: {err!r}")
    return err


def mp_cre31_one(pd: float, lgd: float, ead: float, m: float, s_eur: float, cls: int, alpha: float = 0.999) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
    pdm, lgdm, eadm, mm, sm = mp.mpf(pd), mp.mpf(lgd), mp.mpf(ead), mp.mpf(m), mp.mpf(s_eur)
    if cls in (0, 1, 2):
        f50 = (1 - mp.exp(-50 * pdm)) / (1 - mp.exp(-50))
        r = mp.mpf("0.12") * f50 + mp.mpf("0.24") * (1 - f50)
        if cls == 1:
            sc = max(mp.mpf(5), min(mp.mpf(50), sm))
            r -= mp.mpf("0.04") * (1 - (sc - 5) / 45)
        elif cls == 2:
            r *= mp.mpf("1.25")
        b = (mp.mpf("0.11852") - mp.mpf("0.05478") * mp.log(pdm)) ** 2
        mat = (1 + (mm - mp.mpf("2.5")) * b) / (1 - mp.mpf("1.5") * b)
    elif cls == 3:
        r, mat = mp.mpf("0.15"), mp.mpf(1)
    elif cls == 4:
        r, mat = mp.mpf("0.04"), mp.mpf(1)
    else:
        f35 = (1 - mp.exp(-35 * pdm)) / (1 - mp.exp(-35))
        r = mp.mpf("0.03") * f35 + mp.mpf("0.16") * (1 - f35)
        mat = mp.mpf(1)
    z = (mp_phi_inv(pd) + mp.sqrt(r) * mp_phi_inv(alpha)) / mp.sqrt(1 - r)
    k = (lgdm * (mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2))) - pdm * lgdm) * mat
    el = pdm * lgdm * eadm
    rwa = mp.mpf("12.5") * k * eadm
    return r, k, el, rwa


def run_mpmath_audit(binary: Path) -> dict:
    # Build dense 101-point probe grid spanning extreme tails, boundaries, and Basel quantiles
    z_grid = np.concatenate([
        np.array([-8.0, -7.0, -5.66, -4.0, -3.0902323061678136, -0.6629126, -0.1, 0.0,
                  0.1, 0.6629126, 3.0902323061678136, 4.0, 5.66, 7.0, 8.0]),
        np.linspace(-6.5, 6.5, 86),
    ])
    p_grid = np.concatenate([
        np.array([1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 3e-4, 5e-4, 1e-3,
                  0.02424, 0.02425, 0.02426, 0.4999999, 0.5, 0.5000001,
                  0.97575, 0.999, 1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-10, 1.0 - 1e-12]),
        np.geomspace(1e-11, 0.49, 40),
        1.0 - np.geomspace(1e-11, 0.49, 40),
    ])
    xe_grid = np.concatenate([
        np.array([-708.0, -700.0, -100.0, -50.0, -35.0, -10.0, -1.0, -1e-6, 0.0,
                  1e-6, 0.34657, 1.0, 5.0, 10.0, -709.0]),
        np.linspace(-650.0, 9.0, 86),
    ])
    xl_grid = np.concatenate([
        np.array([1e-12, 1e-10, 1e-8, 1e-6, 3e-4, 5e-4, 0.5, 0.70710678, 1.0,
                  1.41421356, 1.41421357, 2.0, 10.0, 50.0, 100.0]),
        np.geomspace(1e-11, 50.0, 86),
    ])
    assert len(z_grid) == len(p_grid) == len(xe_grid) == len(xl_grid) == 101

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        pin, pout = d / "probe.in", d / "probe.out"
        write_math_probe(pin, z_grid, p_grid, xe_grid, xl_grid)
        r = subprocess.run([str(binary), str(pin), str(pout)], check=False)
        if r.returncode != 0:
            raise RuntimeError(f"{binary} failed IRBM probe with rc={r.returncode}")
        out = read_math_probe_output(pout)

        max_phi = max(
            _checked_rel_err(g, mp_phi(float(z)), f"phi({z})")
            for z, g in zip(z_grid, out["phi"])
        )
        max_pinv = max(
            _checked_rel_err(g, mp_phi_inv(float(p)), f"phi_inv({p})")
            for p, g in zip(p_grid, out["phi_inv"])
        )

        max_exp = 0.0
        for x, g in zip(xe_grid, out["exp"]):
            if x < -708.3964185322641:
                err = _checked_rel_err(g, mp.mpf(0), f"exp({x})")
            else:
                err = _checked_rel_err(g, mp.exp(mp.mpf(float(x))), f"exp({x})")
            max_exp = max(max_exp, err)

        max_log = max(
            _checked_rel_err(g, mp.log(mp.mpf(float(x))), f"log({x})")
            for x, g in zip(xl_grid, out["log"])
        )

        # Full CRE31 check across all 6 asset classes (odd count n=13)
        cases = [
            (0.0005, 0.45, 100.0, 2.5, 50.0, 0),
            (0.0250, 0.40, 250.0, 4.2, 50.0, 0),
            (0.0037, 0.41, 50.0,  1.6, 15.0, 1),
            (0.0154, 0.35, 30.0,  2.0, 5.0,  1),
            (0.0410, 0.43, 20.0,  1.7, 50.0, 1),
            (0.0004, 0.38, 500.0, 1.2, 50.0, 2),
            (0.0114, 0.42, 80.0,  3.5, 50.0, 2),
            (0.0008, 0.12, 300.0, 2.5, 50.0, 3),
            (0.0399, 0.15, 75.0,  2.5, 50.0, 3),
            (0.0006, 0.89, 120.0, 2.5, 50.0, 4),
            (0.0444, 0.86, 40.0,  2.5, 50.0, 4),
            (0.0036, 0.48, 60.0,  2.5, 50.0, 5),
            (0.1312, 0.85, 15.0,  2.5, 50.0, 5),
        ]
        pdata = PortfolioData(
            pd=np.array([c[0] for c in cases], dtype=np.float64),
            lgd=np.array([c[1] for c in cases], dtype=np.float64),
            ead=np.array([c[2] for c in cases], dtype=np.float64),
            m=np.array([c[3] for c in cases], dtype=np.float64),
            s_eur_m=np.array([c[4] for c in cases], dtype=np.float64),
            sa_rw=np.ones(len(cases), dtype=np.float64),
            asset_class=np.array([c[5] for c in cases], dtype=np.uint64),
            pd_mult=np.array([1.0], dtype=np.float64),
            lgd_mult=np.array([1.0], dtype=np.float64),
            lgd_add=np.array([0.0], dtype=np.float64),
            flags=0,
            confidence=0.999,
            output_floor_pct=0.725,
        )
        cin, cout = d / "cre31.in", d / "cre31.out"
        write_irb_input(cin, pdata)
        r2 = subprocess.run([str(binary), str(cin), str(cout)], check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"{binary} failed CRE31 check with rc={r2.returncode}")
        got = read_irb_output(cout)

        max_rel_r = max_rel_k = max_rel_el = max_rel_rwa = 0.0
        for i, c in enumerate(cases):
            rr, rk, rel_ref, rrwa = mp_cre31_one(*c)
            max_rel_r = max(max_rel_r, _checked_rel_err(got["R"][i], rr, f"R[{i}]"))
            max_rel_k = max(max_rel_k, _checked_rel_err(got["K"][i], rk, f"K[{i}]"))
            max_rel_el = max(max_rel_el, _checked_rel_err(got["EL"][i], rel_ref, f"EL[{i}]"))
            max_rel_rwa = max(max_rel_rwa, _checked_rel_err(got["RWA"][i], rrwa, f"RWA[{i}]"))

    try:
        bin_label = str(binary.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        bin_label = binary.name
    return {
        "binary": bin_label,
        "probe_points": len(z_grid),
        "max_rel_err_phi": max_phi,
        "max_rel_err_phi_inv": max_pinv,
        "max_rel_err_exp": max_exp,
        "max_rel_err_log": max_log,
        "cre31_max_rel_err_R": max_rel_r,
        "cre31_max_rel_err_K": max_rel_k,
        "cre31_max_rel_err_EL": max_rel_el,
        "cre31_max_rel_err_RWA": max_rel_rwa,
    }


def main() -> int:
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist" / "irb_arm64"
    res = run_mpmath_audit(binary)
    print(json.dumps(res, indent=2))
    assert res["max_rel_err_phi"] < 1e-14, f"Phi error too large: {res['max_rel_err_phi']}"
    assert res["max_rel_err_phi_inv"] < 1e-14, f"Phi^-1 error too large: {res['max_rel_err_phi_inv']}"
    assert res["max_rel_err_exp"] < 1e-14, f"exp error too large: {res['max_rel_err_exp']}"
    assert res["max_rel_err_log"] < 1e-14, f"log error too large: {res['max_rel_err_log']}"
    assert res["cre31_max_rel_err_R"] < 1e-14, f"CRE31 R error too large: {res['cre31_max_rel_err_R']}"
    assert res["cre31_max_rel_err_K"] < 1e-14, f"CRE31 K error too large: {res['cre31_max_rel_err_K']}"
    assert res["cre31_max_rel_err_EL"] < 1e-14, f"CRE31 EL error too large: {res['cre31_max_rel_err_EL']}"
    assert res["cre31_max_rel_err_RWA"] < 1e-14, f"CRE31 RWA error too large: {res['cre31_max_rel_err_RWA']}"
    print("PASS: 50-digit mpmath audit (< 1e-14 relative error across all kernels & CRE31 R/K/EL/RWA)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
