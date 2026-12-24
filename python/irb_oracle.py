#!/usr/bin/env python3
"""
Independent BCBS CRE31 (Basel III Final Reforms) IRB / ASRF Credit Risk Oracle
using scipy.stats.norm, plus binary I/O helpers (IRB1 / IRBO / IRBM) and
HSBC Holdings plc Pillar 3 CR6 reconciliation.

Regulatory note (2026-12-10):
  On 2026-12-10 the US Fed/OCC/FDIC finalized the US capital rule (effective
  2028-01-01) removing internal models for US credit and operational risk.
  This oracle and the ARM64+NEON engine implement BCBS CRE31 (Basel III Final
  Reforms) and reconcile against UK/EU Pillar 3 disclosures (HSBC Holdings plc
  31 Dec 2025 / 31 Dec 2024 UK CR6 tables).
"""

from __future__ import annotations

import csv
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

MAGIC_IN = 0x31425249     # "IRB1"
MAGIC_OUT = 0x4F425249    # "IRBO"
MAGIC_PROBE = 0x4D425249  # "IRBM"
VERSION = 1

FLAG_INPUT_FLOORS = 0x1
FLAG_LEGACY_3BP_PD = 0x2
FLAG_SCALE_106 = 0x4
FLAG_SUMMARY_ONLY = 0x8

# Asset classes (BCBS CRE31)
CLS_CORPORATE = 0
CLS_CORP_SME = 1          # SME firm-size adjustment (CRE31.8)
CLS_LARGE_FI = 2          # 1.25x AVCM correlation multiplier (CRE31.7)
CLS_RETAIL_MORTGAGE = 3   # R = 0.15, no maturity adjustment (CRE31.14)
CLS_RETAIL_QRRE = 4       # R = 0.04, no maturity adjustment (CRE31.15)
CLS_RETAIL_OTHER = 5      # R in [0.03, 0.16] with k=-35, no maturity (CRE31.16)

CLASS_NAMES = {
    CLS_CORPORATE: "Corporate",
    CLS_CORP_SME: "Corporate SME",
    CLS_LARGE_FI: "Financial Institution (1.25x AVCM)",
    CLS_RETAIL_MORTGAGE: "Retail Residential Mortgage",
    CLS_RETAIL_QRRE: "Retail Qualifying Revolving (QRRE)",
    CLS_RETAIL_OTHER: "Retail Other",
}

# CRE32 Final Reforms benchmark A-IRB LGD input floors (unsecured/collateral-undifferentiated;
# CRE32.16 / CRE32.58 -- actual CRE32 secured floors vary by collateral type):
#   Corporate / SME / Large FI: 0.25 (unsecured corporate A-IRB floor)
#   Retail Residential Mortgage: 0.05 (residential mortgage LGD floor)
#   Retail QRRE: 0.50 (QRRE unsecured LGD floor)
#   Retail Other: 0.30 (other retail unsecured LGD floor)
LGD_FLOORS = np.array([0.25, 0.25, 0.25, 0.05, 0.50, 0.30], dtype=np.float64)

# CRE32 Final Reforms PD input floors (CRE32.4 / CRE32.58):
#   0.0005 (5 bps) for Corporate, SME, FI, Retail Mortgage, Retail Other;
#   0.0010 (10 bps) for QRRE revolvers (QRRE transactors carry a 5 bps floor in CRE32.58,
#   not distinguished here). Legacy pre-final mode uses 0.0003 (3 bps) uniform.
PD_FLOORS_FINAL = np.array([0.0005, 0.0005, 0.0005, 0.0005, 0.0010, 0.0005], dtype=np.float64)
PD_FLOORS_LEGACY = np.full(6, 0.0003, dtype=np.float64)

EXP_NEG50 = math.exp(-50.0)
EXP_NEG35 = math.exp(-35.0)
INV_1_MINUS_EXP50 = 1.0 / (1.0 - EXP_NEG50)
INV_1_MINUS_EXP35 = 1.0 / (1.0 - EXP_NEG35)


@dataclass
class PortfolioData:
    pd: np.ndarray          # float64 (N,)
    lgd: np.ndarray         # float64 (N,)
    ead: np.ndarray         # float64 (N,)
    m: np.ndarray           # float64 (N,)
    s_eur_m: np.ndarray     # float64 (N,)
    sa_rw: np.ndarray       # float64 (N,)
    asset_class: np.ndarray  # uint64  (N,)
    pd_mult: np.ndarray     # float64 (S,)
    lgd_mult: np.ndarray    # float64 (S,)
    lgd_add: np.ndarray     # float64 (S,)
    flags: int = 0
    confidence: float = 0.999
    output_floor_pct: float = 0.725


def write_irb_input(path: Path, data: PortfolioData) -> None:
    n = len(data.pd)
    s = len(data.pd_mult)
    header = struct.pack(
        "<IIQIIQQQQ",
        MAGIC_IN,
        VERSION,
        n,
        s,
        data.flags,
        struct.unpack("<Q", struct.pack("<d", data.confidence))[0],
        struct.unpack("<Q", struct.pack("<d", data.output_floor_pct))[0],
        0,
        0,
    )
    # Pad header to exactly 64 bytes (currently 4+4+8+4+4+8+8+8+8 = 56 -> add 8 bytes reserved2)
    header += struct.pack("<Q", 0)
    assert len(header) == 64

    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(data.pd_mult, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.lgd_mult, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.lgd_add, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.pd, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.lgd, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.ead, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.m, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.s_eur_m, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.sa_rw, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(data.asset_class, dtype="<u8").tobytes())


def read_irb_output(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Output too short: {len(raw)} bytes")
    magic, version, n, s, flags, ticks, cntfrq, phi_inv_a, per_exp, _ = struct.unpack(
        "<IIQIIQQdQQ", raw[:64]
    )
    if magic != MAGIC_OUT or version != VERSION:
        raise ValueError(f"Bad output header: magic={magic:#x} version={version}")
    off = 64
    scen_bytes = s * 40
    scen = np.frombuffer(raw[off : off + scen_bytes], dtype="<f8").reshape(s, 5).copy()
    off += scen_bytes
    res = {
        "n_exposures": n,
        "n_scenarios": s,
        "flags": flags,
        "compute_ticks": ticks,
        "cntfrq_hz": cntfrq,
        "phi_inv_alpha": phi_inv_a,
        "per_exposure_count": per_exp,
        "scenarios": scen,  # columns: total_ead, total_el, total_irb_rwa, total_sa_rwa, floored_rwa
    }
    if per_exp > 0:
        arr = np.frombuffer(raw[off : off + per_exp * 32], dtype="<f8").reshape(4, per_exp).copy()
        res["R"] = arr[0]
        res["K"] = arr[1]
        res["EL"] = arr[2]
        res["RWA"] = arr[3]
    return res


def write_math_probe(
    path: Path, z_in: np.ndarray, p_in: np.ndarray, x_exp_in: np.ndarray, x_log_in: np.ndarray
) -> None:
    n = len(z_in)
    assert len(p_in) == n and len(x_exp_in) == n and len(x_log_in) == n
    header = struct.pack("<IIQQQQQQQ", MAGIC_PROBE, VERSION, n, 0, 0, 0, 0, 0, 0)
    assert len(header) == 64
    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(z_in, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(p_in, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(x_exp_in, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(x_log_in, dtype="<f8").tobytes())


def read_math_probe_output(path: Path) -> dict:
    raw = path.read_bytes()
    magic, version, n, ticks, cntfrq, _, _, _, _ = struct.unpack("<IIQQQQQQQ", raw[:64])
    if magic != MAGIC_PROBE or version != VERSION:
        raise ValueError(f"Bad probe output header: magic={magic:#x}")
    arr = np.frombuffer(raw[64 : 64 + n * 32], dtype="<f8").reshape(4, n).copy()
    return {
        "n": n,
        "compute_ticks": ticks,
        "cntfrq_hz": cntfrq,
        "phi": arr[0],
        "phi_inv": arr[1],
        "exp": arr[2],
        "log": arr[3],
    }


def compute_cre31_oracle(data: PortfolioData) -> dict:
    """Independent reference implementation using scipy.stats.norm."""
    cls = data.asset_class.astype(np.int64)
    apply_floors = bool(data.flags & FLAG_INPUT_FLOORS)
    legacy_3bp = bool(data.flags & FLAG_LEGACY_3BP_PD)
    if legacy_3bp and not apply_floors:
        raise ValueError("FLAG_LEGACY_3BP_PD (0x2) requires FLAG_INPUT_FLOORS (0x1)")
    scale = 1.06 if (data.flags & FLAG_SCALE_106) else 1.0
    summary_only = bool(data.flags & FLAG_SUMMARY_ONLY)

    pd_floor_vec = (PD_FLOORS_LEGACY if legacy_3bp else PD_FLOORS_FINAL)[cls]
    lgd_floor_vec = LGD_FLOORS[cls]
    phi_inv_a = float(norm.ppf(data.confidence))

    n_scen = len(data.pd_mult)
    scenarios = np.zeros((n_scen, 5), dtype=np.float64)
    out_r = out_k = out_el = out_rwa = None

    with np.errstate(over="ignore", invalid="ignore"):
        total_ead = float(np.sum(data.ead))
        total_sa_rwa = float(np.sum(data.ead * data.sa_rw))
    if not (math.isfinite(total_ead) and math.isfinite(total_sa_rwa)):
        raise ValueError("Non-finite total EAD or Standardized Approach RWA overflow")
    s_clamped = np.clip(data.s_eur_m, 5.0, 50.0)
    sme_adj = np.where(cls == CLS_CORP_SME, -0.04 * (1.0 - (s_clamped - 5.0) / 45.0), 0.0)
    is_wholesale = cls <= CLS_LARGE_FI
    is_fi = cls == CLS_LARGE_FI
    is_mort = cls == CLS_RETAIL_MORTGAGE
    is_qrre = cls == CLS_RETAIL_QRRE
    is_other_ret = cls == CLS_RETAIL_OTHER

    for s_idx in range(n_scen):
        pd = np.minimum(data.pd * data.pd_mult[s_idx], 1.0 - 1e-12)
        lgd = np.minimum(data.lgd * data.lgd_mult[s_idx] + data.lgd_add[s_idx], 1.0)
        if apply_floors:
            pd = np.maximum(pd, pd_floor_vec)
            lgd = np.maximum(lgd, lgd_floor_vec)
        if np.any(pd < sys.float_info.min):
            raise ValueError("Effective PD underflowed below DBL_MIN")

        # Asset correlation R(PD)
        f50 = (1.0 - np.exp(-50.0 * pd)) * INV_1_MINUS_EXP50
        r_corp = 0.12 * f50 + 0.24 * (1.0 - f50) + sme_adj
        r_ws = np.where(is_fi, 1.25 * r_corp, r_corp)

        f35 = (1.0 - np.exp(-35.0 * pd)) * INV_1_MINUS_EXP35
        r_other = 0.03 * f35 + 0.16 * (1.0 - f35)

        r = np.where(
            is_wholesale,
            r_ws,
            np.where(is_mort, 0.15, np.where(is_qrre, 0.04, np.where(is_other_ret, r_other, 0.0))),
        )

        # Maturity adjustment (wholesale only)
        b = (0.11852 - 0.05478 * np.log(pd)) ** 2
        mat_den = np.where(is_wholesale, 1.0 - 1.5 * b, 1.0)
        if np.any(~(mat_den > 0.0)):
            raise ValueError("CRE31 wholesale maturity denominator (1 - 1.5*b(PD)) <= 0")
        mat = np.where(is_wholesale, (1.0 + (data.m - 2.5) * b) / mat_den, 1.0)

        # Vasicek ASRF capital requirement K
        z = (norm.ppf(pd) + np.sqrt(r) * phi_inv_a) / np.sqrt(1.0 - r)
        k = (lgd * norm.cdf(z) - pd * lgd) * mat
        if np.any(~np.isfinite(k)) or np.any(k < 0.0):
            raise ValueError("Negative or non-finite CRE31 capital requirement K")

        el = pd * lgd * data.ead
        rwa = 12.5 * scale * k * data.ead
        if np.any(~np.isfinite(el)) or np.any(~np.isfinite(rwa)):
            raise ValueError("Non-finite per-exposure EL or RWA overflow")

        tot_el = float(np.sum(el))
        tot_irb = float(np.sum(rwa))
        floored = max(tot_irb, data.output_floor_pct * total_sa_rwa)
        if not (math.isfinite(tot_el) and math.isfinite(tot_irb) and math.isfinite(floored)):
            raise ValueError("Non-finite scenario aggregate overflow")
        scenarios[s_idx] = [total_ead, tot_el, tot_irb, total_sa_rwa, floored]

        if s_idx == 0 and not summary_only:
            out_r, out_k, out_el, out_rwa = r, k, el, rwa

    res = {
        "n_exposures": len(data.pd),
        "n_scenarios": n_scen,
        "flags": data.flags,
        "phi_inv_alpha": phi_inv_a,
        "scenarios": scenarios,
    }
    if not summary_only:
        res["R"] = out_r
        res["K"] = out_k
        res["EL"] = out_el
        res["RWA"] = out_rwa
    return res


def load_hsbc_performing(
    csv_path: Path, report_date: str = "2025-12-31", flags: int = 0
) -> tuple[PortfolioData, list[dict]]:
    """Load real performing HSBC CR6 leaf PD bands (0 < PD < 1, EAD > 0)."""
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["report_date"] != report_date:
                continue
            if int(r["is_default"]) == 1:
                continue
            ead = float(r["ead_bn"])
            pd_pct = float(r["pd_pct"])
            if ead <= 0.0 or pd_pct <= 0.0 or pd_pct >= 100.0:
                continue
            rows.append(r)

    data = PortfolioData(
        pd=np.array([float(r["pd_pct"]) / 100.0 for r in rows], dtype=np.float64),
        lgd=np.array([float(r["lgd_pct"]) / 100.0 for r in rows], dtype=np.float64),
        ead=np.array([float(r["ead_bn"]) for r in rows], dtype=np.float64),
        m=np.array([float(r["maturity_cre31_yr"]) for r in rows], dtype=np.float64),
        s_eur_m=np.array([float(r["sme_sales_eur_m"]) for r in rows], dtype=np.float64),
        sa_rw=np.array([float(r["sa_rw_benchmark"]) for r in rows], dtype=np.float64),
        asset_class=np.array([int(r["asset_class"]) for r in rows], dtype=np.uint64),
        pd_mult=np.array([1.0], dtype=np.float64),
        lgd_mult=np.array([1.0], dtype=np.float64),
        lgd_add=np.array([0.0], dtype=np.float64),
        flags=flags,
        confidence=0.999,
        output_floor_pct=0.725,
    )
    return data, rows


def build_stress_portfolio(
    csv_path: Path, n_exposures: int = 1_000_000, seed: int = 20261224, summary_only: bool = True
) -> PortfolioData:
    """
    Generate a deterministic synthetic N-exposure benchmark portfolio sampled with
    band-EAD probabilities from the 63 matched HSBC 31 Dec 2025 CR6 performing bands
    (with log-normal/normal within-band dispersion and band-EAD scaling), paired with
    a 9-scenario PD/LGD macro stress grid (baseline -> severe downturn).
    """
    base, _ = load_hsbc_performing(csv_path, report_date="2025-12-31", flags=0)
    weights = base.ead / np.sum(base.ead)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(base.pd), size=n_exposures, p=weights)

    # Smooth within-band log-normal dispersion around real CR6 band averages
    pd = np.clip(base.pd[idx] * rng.lognormal(0.0, 0.15, size=n_exposures), 1e-4, 0.95)
    lgd = np.clip(base.lgd[idx] + rng.normal(0.0, 0.02, size=n_exposures), 0.01, 0.99)
    ead = np.maximum(1e-4, base.ead[idx] * rng.lognormal(0.0, 0.35, size=n_exposures))
    m = np.clip(base.m[idx] + rng.normal(0.0, 0.25, size=n_exposures), 1.0, 5.0)
    s_eur_m = np.clip(rng.uniform(5.0, 50.0, size=n_exposures), 5.0, 50.0)
    sa_rw = base.sa_rw[idx].copy()
    cls = base.asset_class[idx].copy()

    # 3x3 Stress Grid: PD multipliers (1.0x, 1.5x, 2.5x) x LGD shocks (+0pp, +5pp, +10pp)
    pd_grid = np.array([1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5], dtype=np.float64)
    lgd_mult_grid = np.ones(9, dtype=np.float64)
    lgd_add_grid = np.array([0.0, 0.05, 0.10, 0.0, 0.05, 0.10, 0.0, 0.05, 0.10], dtype=np.float64)

    flags = FLAG_INPUT_FLOORS | (FLAG_SUMMARY_ONLY if summary_only else 0)
    return PortfolioData(
        pd=pd,
        lgd=lgd,
        ead=ead,
        m=m,
        s_eur_m=s_eur_m,
        sa_rw=sa_rw,
        asset_class=cls,
        pd_mult=pd_grid,
        lgd_mult=lgd_mult_grid,
        lgd_add=lgd_add_grid,
        flags=flags,
        confidence=0.999,
        output_floor_pct=0.725,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "hsbc_cr6.csv"
    for label, flg in [("BCBS CRE31 (1.00x, raw)", 0), ("CRR II (1.06x, raw)", FLAG_SCALE_106)]:
        pdata, rows = load_hsbc_performing(csv_path, "2025-12-31", flags=flg)
        out = compute_cre31_oracle(pdata)
        print(f"\n=== HSBC 31 Dec 2025 Performing CR6 Reconciliation: {label} ===")
        by_port: dict[str, list[float]] = {}
        for i, r in enumerate(rows):
            p = r["portfolio"]
            by_port.setdefault(p, [0.0, 0.0, 0.0])
            by_port[p][0] += float(r["ead_bn"])
            by_port[p][1] += float(r["reported_rwa_bn"])
            by_port[p][2] += float(out["RWA"][i])
        print(f"{'Portfolio':30s} {'EAD($bn)':>9s} {'HSBC RWA':>9s} {'Model RWA':>10s} {'Diff':>8s}")
        for p, (e, h, m_rwa) in by_port.items():
            pct = (m_rwa - h) / h * 100.0 if h > 0 else 0.0
            print(f"{p:30s} {e:9.1f} {h:9.1f} {m_rwa:10.2f} {pct:+7.1f}%")
        tot_ead, _, tot_irb, tot_sa, floored = out["scenarios"][0]
        tot_h = sum(v[1] for v in by_port.values())
        print(
            f"TOTAL PERFORMING: EAD=${tot_ead:.1f}bn | HSBC RWA=${tot_h:.1f}bn | "
            f"Model RWA=${tot_irb:.2f}bn | 72.5% SA Floor=${0.725*tot_sa:.2f}bn | "
            f"Floored RWA=${floored:.2f}bn"
        )
