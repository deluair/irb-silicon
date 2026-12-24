#!/usr/bin/env python3
"""
Interleaved multi-rep benchmark harness & HSBC Pillar 3 CR6 reconciliation.

Writes all verified measurements (binary SHA-256s, live CNTFRQ_EL0 per binary,
overflow-safe ns conversion, 50-digit mpmath error audit, NEON opcode counts,
9M-eval stress-sweep timings, 1M full-output timings, and HSBC 31 Dec 2025 CR6
reconciliation) to `data/benchmark_results.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.irb_oracle import (
    FLAG_INPUT_FLOORS,
    FLAG_SCALE_106,
    build_stress_portfolio,
    compute_cre31_oracle,
    load_hsbc_performing,
    read_irb_output,
    write_irb_input,
)
from scripts.mpmath_check import run_mpmath_audit

OUT_JSON = ROOT / "data" / "benchmark_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ticks_to_ns_safe(ticks: int, freq_hz: int) -> int:
    """Overflow-safe integer tick-to-nanosecond conversion."""
    secs = ticks // freq_hz
    rem = ticks % freq_hz
    return secs * 1_000_000_000 + (rem * 1_000_000_000) // freq_hz


def get_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return out
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def inspect_binary_opcodes(binary: Path) -> dict:
    txt = subprocess.check_output(["otool", "-tvj", str(binary)], text=True)
    lines = [l for l in txt.splitlines() if "\t" in l]
    neon_2d = sum(1 for l in lines if ".2d" in l)
    neon_16b = sum(1 for l in lines if ".16b" in l)
    x18_hits = sum(1 for l in lines if re.search(r"\b[xw]18\b", l))
    udf_hits = sum(1 for l in lines if ".long" in l or "\tudf" in l)
    return {
        "total_insns": len(lines),
        "neon_2d_insns": neon_2d,
        "neon_16b_insns": neon_16b,
        "x18_hits": x18_hits,
        "bad_or_udf_insns": udf_hits,
    }


def run_binary_once(exe: Path, in_path: Path, out_path: Path) -> tuple[int, int, int, dict]:
    r = subprocess.run([str(exe), str(in_path), str(out_path)], check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} failed with exit code {r.returncode}")
    out = read_irb_output(out_path)
    ticks = int(out["compute_ticks"])
    freq = int(out["cntfrq_hz"])
    ns = ticks_to_ns_safe(ticks, freq)
    return ns, ticks, freq, out


def benchmark_workload(
    in_path: Path,
    pdata,
    total_evals: int,
    reps: int,
    include_scipy: bool,
    work_dir: Path,
) -> dict:
    bins = [
        ("irb_arm64", ROOT / "dist" / "irb_arm64"),
        ("irb_c_simd", ROOT / "baselines" / "c" / "irb_c_simd"),
        ("irb_c", ROOT / "baselines" / "c" / "irb_c"),
    ]
    samples_ns: dict[str, list[int]] = {name: [] for name, _ in bins}
    freqs: dict[str, int] = {}
    last_out: dict[str, dict] = {}
    if include_scipy:
        samples_ns["python_scipy"] = []

    # Warmup pass
    for name, exe in bins:
        _, _, fq, _ = run_binary_once(exe, in_path, work_dir / f"warm_{name}.out")
        freqs[name] = fq
    if include_scipy:
        compute_cre31_oracle(pdata)

    # Interleaved multi-rep rounds (rotated order per round to cancel thermal drift)
    order = [name for name, _ in bins] + (["python_scipy"] if include_scipy else [])
    bin_map = dict(bins)
    for rep in range(reps):
        rot = order[rep % len(order) :] + order[: rep % len(order)]
        for name in rot:
            if name == "python_scipy":
                t0 = time.perf_counter_ns()
                ref = compute_cre31_oracle(pdata)
                t1 = time.perf_counter_ns()
                samples_ns[name].append(t1 - t0)
                last_out[name] = ref
            else:
                ns, _, fq, out = run_binary_once(bin_map[name], in_path, work_dir / f"{name}.out")
                samples_ns[name].append(ns)
                freqs[name] = fq
                last_out[name] = out

    # Cross-check exact numerical parity between binaries AND Python/SciPy oracle
    arm_out = last_out["irb_arm64"]
    arm_sc = arm_out["scenarios"]
    scen_parity = {}
    for other in ("irb_c_simd", "irb_c", "python_scipy"):
        if other not in last_out:
            continue
        osc = last_out[other]["scenarios"]
        scen_parity[other] = float(np.max(np.abs(arm_sc - osc) / np.maximum(np.abs(osc), 1e-12)))

    per_exposure_parity = None
    if "RWA" in arm_out:
        per_exposure_parity = {}
        for other in ("irb_c_simd", "irb_c", "python_scipy"):
            if other not in last_out or "RWA" not in last_out[other]:
                continue
            o = last_out[other]
            entry_p = {}
            for field in ("R", "K", "EL", "RWA"):
                a_arr = arm_out[field]
                b_arr = o[field]
                rel = float(np.max(np.abs(a_arr - b_arr) / np.maximum(np.abs(b_arr), 1e-12)))
                n_diff = int(np.count_nonzero(a_arr != b_arr))
                entry_p[f"max_rel_err_{field}"] = rel
                entry_p[f"diff_count_{field}"] = n_diff
            per_exposure_parity[other] = entry_p

    engines_summary = {}
    for name, ns_list in samples_ns.items():
        med_ns = int(statistics.median(ns_list))
        min_ns = min(ns_list)
        max_ns = max(ns_list)
        med_ms = med_ns / 1e6
        m_evals_s = (total_evals / (med_ns / 1e9)) / 1e6
        entry = {
            "reps": len(ns_list),
            "median_ns": med_ns,
            "min_ns": min_ns,
            "max_ns": max_ns,
            "median_ms": round(med_ms, 3),
            "m_evals_per_sec": round(m_evals_s, 3),
        }
        if name in freqs:
            entry["cntfrq_hz"] = freqs[name]
        engines_summary[name] = entry

    arm_med = engines_summary["irb_arm64"]["median_ns"]
    speedups = {
        f"arm64_vs_{k}": round(v["median_ns"] / arm_med, 3)
        for k, v in engines_summary.items()
        if k != "irb_arm64"
    }

    res_dict = {
        "n_exposures": len(pdata.pd),
        "n_scenarios": len(pdata.pd_mult),
        "total_evals": total_evals,
        "scenario_parity_max_rel": scen_parity,
        "engines": engines_summary,
        "speedups": speedups,
        "scenario_summary": [
            {
                "scenario_idx": i,
                "pd_mult": float(pdata.pd_mult[i]),
                "lgd_add": float(pdata.lgd_add[i]),
                "total_ead": float(arm_sc[i, 0]),
                "total_el": float(arm_sc[i, 1]),
                "total_irb_rwa": float(arm_sc[i, 2]),
                "total_sa_rwa": float(arm_sc[i, 3]),
                "floored_rwa": float(arm_sc[i, 4]),
            }
            for i in range(len(pdata.pd_mult))
        ],
    }
    if per_exposure_parity is not None:
        res_dict["per_exposure_parity"] = per_exposure_parity
    return res_dict


def reconcile_hsbc(work_dir: Path) -> dict:
    import csv as _csv

    csv_path = ROOT / "data" / "hsbc_cr6.csv"
    arm_bin = ROOT / "dist" / "irb_arm64"
    results = {}

    # Compute complete 6-portfolio performing totals including rounded-zero-EAD bands
    with csv_path.open("r", encoding="utf-8") as f:
        all_perf_2025 = [
            r for r in _csv.DictReader(f)
            if r["report_date"] == "2025-12-31" and int(r["is_default"]) == 0
        ]
    all_perf_rwa_bn = round(sum(float(r["reported_rwa_bn"]) for r in all_perf_2025), 2)
    zero_ead_nonempty = [
        r for r in all_perf_2025
        if float(r["ead_bn"]) <= 0.0 and (int(r["obligors"]) > 0 or float(r["reported_rwa_bn"]) > 0.0)
    ]

    for key, flg in [
        ("cre31_raw_100x", 0),
        ("crr2_raw_106x", FLAG_SCALE_106),
        ("cre31_floored_100x", FLAG_INPUT_FLOORS),
    ]:
        pdata, rows = load_hsbc_performing(csv_path, "2025-12-31", flags=flg)
        inf, outf = work_dir / f"hsbc_{key}.in", work_dir / f"hsbc_{key}.out"
        write_irb_input(inf, pdata)
        _, _, _, got = run_binary_once(arm_bin, inf, outf)
        ref = compute_cre31_oracle(pdata)
        oracle_rel = float(np.max(np.abs(got["RWA"] - ref["RWA"]) / np.maximum(ref["RWA"], 1e-12)))

        by_port: dict[str, dict] = {}
        for i, r in enumerate(rows):
            p = r["portfolio"]
            if p not in by_port:
                by_port[p] = {
                    "portfolio": p,
                    "asset_class": int(r["asset_class"]),
                    "ead_bn": 0.0,
                    "hsbc_reported_rwa_bn": 0.0,
                    "model_rwa_bn": 0.0,
                    "model_el_bn": 0.0,
                    "sa_rwa_bn": 0.0,
                    "obligors": 0,
                }
            by_port[p]["ead_bn"] += float(r["ead_bn"])
            by_port[p]["hsbc_reported_rwa_bn"] += float(r["reported_rwa_bn"])
            by_port[p]["model_rwa_bn"] += float(got["RWA"][i])
            by_port[p]["model_el_bn"] += float(got["EL"][i])
            by_port[p]["sa_rwa_bn"] += float(r["ead_bn"]) * float(r["sa_rw_benchmark"])
            by_port[p]["obligors"] += int(r["obligors"])

        port_list = []
        for entry in by_port.values():
            h = entry["hsbc_reported_rwa_bn"]
            m = entry["model_rwa_bn"]
            entry["ead_bn"] = round(entry["ead_bn"], 2)
            entry["hsbc_reported_rwa_bn"] = round(h, 2)
            entry["model_rwa_bn"] = round(m, 2)
            entry["model_el_bn"] = round(entry["model_el_bn"], 3)
            entry["sa_rwa_bn"] = round(entry["sa_rwa_bn"], 2)
            entry["diff_pct"] = round((m - h) / h * 100.0, 2) if h > 0 else 0.0
            port_list.append(entry)

        sc0 = got["scenarios"][0]
        tot_h = sum(e["hsbc_reported_rwa_bn"] for e in port_list)
        results[key] = {
            "n_selected_portfolios": len(port_list),
            "n_all_performing_bands_in_6_portfolios": len(all_perf_2025),
            "n_matched_performing_bands": len(rows),
            "n_omitted_zero_ead_nonempty_bands": len(zero_ead_nonempty),
            "oracle_max_rel_err_rwa": oracle_rel,
            "total_ead_bn": round(float(sc0[0]), 2),
            "total_hsbc_rwa_all_6_portfolios_bn": all_perf_rwa_bn,
            "total_hsbc_rwa_matched_sample_bn": round(tot_h, 2),
            "total_model_rwa_bn": round(float(sc0[2]), 2),
            "total_model_el_bn": round(float(sc0[1]), 3),
            "total_sa_rwa_bn": round(float(sc0[3]), 2),
            "output_floor_725_bn": round(0.725 * float(sc0[3]), 2),
            "floored_rwa_bn": round(float(sc0[4]), 2),
            "total_diff_pct": round((float(sc0[2]) - tot_h) / tot_h * 100.0, 2),
            "portfolios": port_list,
        }
    return results


def main() -> int:
    arm_bin = ROOT / "dist" / "irb_arm64"
    simd_bin = ROOT / "baselines" / "c" / "irb_c_simd"
    scal_bin = ROOT / "baselines" / "c" / "irb_c"

    print("1/4 Running 50-digit mpmath audit on shipped dist/irb_arm64...")
    mp_audit = run_mpmath_audit(arm_bin)
    opcodes = inspect_binary_opcodes(arm_bin)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        print("2/4 Reconciling HSBC Holdings plc 31 Dec 2025 CR6 performing book ($921.2bn EAD)...")
        hsbc_rec = reconcile_hsbc(d)

        print("3/4 Running interleaved 9M-eval stress sweep (1,000,000 exposures x 9 scenarios, 7 reps)...")
        stress_9m = build_stress_portfolio(ROOT / "data" / "hsbc_cr6.csv", n_exposures=1_000_000, summary_only=True)
        in_9m = d / "stress_9m.in"
        write_irb_input(in_9m, stress_9m)
        bench_9m = benchmark_workload(in_9m, stress_9m, total_evals=9_000_000, reps=7, include_scipy=True, work_dir=d)

        print("4/4 Running interleaved 1M-exposure full per-exposure output (1,000,000 x 1, 7 reps)...")
        full_1m = build_stress_portfolio(ROOT / "data" / "hsbc_cr6.csv", n_exposures=1_000_000, summary_only=False)
        full_1m.pd_mult = np.array([1.0], dtype=np.float64)
        full_1m.lgd_mult = np.array([1.0], dtype=np.float64)
        full_1m.lgd_add = np.array([0.0], dtype=np.float64)
        in_1m = d / "full_1m.in"
        write_irb_input(in_1m, full_1m)
        bench_1m = benchmark_workload(in_1m, full_1m, total_evals=1_000_000, reps=7, include_scipy=True, work_dir=d)

    os_label = (
        f"macOS {platform.mac_ver()[0]}"
        if platform.system() == "Darwin"
        else f"{platform.system()} {platform.release()}"
    )
    payload = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "cpu": get_cpu_brand(),
            "arch": platform.machine(),
            "os": os_label,
        },
        "binaries": {
            "irb_arm64": {
                "path": "dist/irb_arm64",
                "bytes": arm_bin.stat().st_size,
                "sha256": sha256_file(arm_bin),
                "opcodes": opcodes,
            },
            "irb_c_simd": {
                "path": "baselines/c/irb_c_simd",
                "bytes": simd_bin.stat().st_size,
                "sha256": sha256_file(simd_bin),
            },
            "irb_c": {
                "path": "baselines/c/irb_c",
                "bytes": scal_bin.stat().st_size,
                "sha256": sha256_file(scal_bin),
            },
        },
        "mpmath_50digit_audit": mp_audit,
        "hsbc_pillar3_2025": hsbc_rec,
        "benchmark_stress_9m": bench_9m,
        "benchmark_full_1m": bench_1m,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")
    print("\n=== BENCHMARK SUMMARY (9M-eval Stress Sweep, median of 7 interleaved reps) ===")
    for eng, st in bench_9m["engines"].items():
        print(f"  {eng:14s}: {st['median_ms']:8.2f} ms | {st['m_evals_per_sec']:6.2f} M evals/s")
    print("Speedups:", bench_9m["speedups"])
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_irb")
    sys.exit(main())
