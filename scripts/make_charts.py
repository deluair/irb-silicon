#!/usr/bin/env python3
"""
Generate dark-mode publication charts directly from `data/benchmark_results.json`:
  - `assets/irb_benchmark.png` : 2-panel throughput + HSBC Pillar 3 CR6 reconciliation
  - `assets/header.jpg`        : Clean technical repo header (zero premature audit badges)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_irb_charts")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import norm

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
OUT_BENCH = ROOT / "assets" / "irb_benchmark.png"
OUT_HEADER = ROOT / "assets" / "header.jpg"

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
PURPLE = "#bc8cff"
CORAL = "#f78166"


def make_benchmark_chart(data: dict) -> None:
    b9 = data["benchmark_stress_9m"]
    eng = b9["engines"]
    hsbc_crr = data["hsbc_pillar3_2025"]["crr2_raw_106x"]
    hsbc_cre = data["hsbc_pillar3_2025"]["cre31_raw_100x"]
    cpu = data["platform"]["cpu"]
    arm_bytes = data["binaries"]["irb_arm64"]["bytes"]
    neon_cnt = data["binaries"]["irb_arm64"]["opcodes"]["neon_2d_insns"]

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "grid.color": BORDER,
        "font.family": "DejaVu Sans",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=200)
    fig.subplots_adjust(left=0.145, right=0.97, top=0.82, bottom=0.16, wspace=0.25)

    # --- Panel A: 9M-Eval Stress Sweep Throughput ---
    labels = [
        f"Raw ARM64+NEON\n({arm_bytes/1024:.2f} KiB, 0 libc)",
        "NEON-C\n(clang -O3)",
        "Scalar-C\n(-fno-vectorize)",
        "Python\n(NumPy + SciPy)",
    ]
    keys = ["irb_arm64", "irb_c_simd", "irb_c", "python_scipy"]
    vals = [eng[k]["m_evals_per_sec"] for k in keys]
    ms_vals = [eng[k]["median_ms"] for k in keys]
    colors = [GREEN, CYAN, AMBER, PURPLE]

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=colors, height=0.56, edgecolor="none", zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Throughput (Million CRE31 ASRF Evaluations / sec)", fontsize=9.5, labelpad=8)
    ax1.set_title("9M-Eval Stress Sweep (1M Exposures x 9 Scenarios)", fontsize=11, fontweight="bold", pad=12, color=TEXT)
    ax1.grid(axis="x", linestyle="--", alpha=0.55, zorder=0)
    ax1.set_xlim(0, max(vals) * 1.52)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    arm_ms = eng["irb_arm64"]["median_ms"]
    for bar, v, ms, k in zip(bars, vals, ms_vals, keys):
        ratio = ms / arm_ms
        tag = f"{v:.2f} M/s ({ms:.1f} ms)" if k == "irb_arm64" else f"{v:.2f} M/s ({ms:.1f} ms, {ratio:.2f}x slower)"
        ax1.text(
            bar.get_width() + max(vals) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            tag,
            va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold" if k == "irb_arm64" else "normal",
        )

    # --- Panel B: HSBC Holdings plc 31 Dec 2025 CR6 Reconciliation ---
    short_names = {
        "AIRB_Corporate_Other": "Corp Other\n($373B)",
        "AIRB_Retail_Mortgage_NonSME": "Mortgages\n($350B)",
        "AIRB_Institutions": "Institutions\n($85B)",
        "AIRB_Retail_QRRE": "QRRE\n($72B)",
        "AIRB_Retail_Other_NonSME": "Other Retail\n($31B)",
        "AIRB_Corporate_SME": "Corp SME\n($9B)",
    }
    cre_map = {p["portfolio"]: p for p in hsbc_cre["portfolios"]}
    crr_map = {p["portfolio"]: p for p in hsbc_crr["portfolios"]}
    order = [
        "AIRB_Corporate_Other",
        "AIRB_Retail_Mortgage_NonSME",
        "AIRB_Institutions",
        "AIRB_Retail_QRRE",
        "AIRB_Retail_Other_NonSME",
        "AIRB_Corporate_SME",
    ]
    x = np.arange(len(order))
    w = 0.27
    hsbc_rwa = [crr_map[p]["hsbc_reported_rwa_bn"] for p in order]
    crr_rwa = [crr_map[p]["model_rwa_bn"] for p in order]
    cre_rwa = [cre_map[p]["model_rwa_bn"] for p in order]

    ax2.bar(x - w, hsbc_rwa, width=w, color=CORAL, label="HSBC Reported (UK CRR II)", zorder=3)
    ax2.bar(x, crr_rwa, width=w, color=CYAN, label="irb-silicon CRR II (1.06x)", zorder=3)
    ax2.bar(x + w, cre_rwa, width=w, color=GREEN, label="irb-silicon BCBS CRE31 (1.00x)", zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names[p] for p in order], fontsize=8.5)
    ax2.set_ylabel("Risk-Weighted Assets ($ Billions)", fontsize=9.5)
    ax2.set_title("HSBC 31 Dec 2025: 6 Selected AIRB Portfolios ($921.2B EAD)", fontsize=10.5, fontweight="bold", pad=12, color=TEXT)
    ax2.grid(axis="y", linestyle="--", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.2, loc="upper right")

    fig.suptitle(
        f"irb-silicon  |  BCBS CRE31 IRB / ASRF Credit Risk Engine on {cpu}  ({neon_cnt} NEON .2d ops)",
        fontsize=13, fontweight="bold", y=0.95, color=TEXT,
    )
    fig.text(
        0.5, 0.03,
        f"Median of {b9['engines']['irb_arm64']['reps']} interleaved runs (live CNTVCT_EL0/CNTFRQ_EL0)  |  "
        f"Max rel err vs 50-digit mpmath: Phi^-1={data['mpmath_50digit_audit']['max_rel_err_phi_inv']:.2e}, "
        f"CRE31 RWA={data['mpmath_50digit_audit']['cre31_max_rel_err_RWA']:.2e}  |  Source: HSBC Pillar 3 (31 Dec 2025)",
        ha="center", fontsize=8.2, color=MUTED,
    )

    OUT_BENCH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_BENCH, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {OUT_BENCH} ({OUT_BENCH.stat().st_size:,} B)")


def make_header_image(data: dict) -> None:
    """Create a clean 1280x420 dark-mode banner with exact CRE31 K(PD) curves."""
    w, h = 1280, 420
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.52, 0.16, 0.44, 0.72], facecolor=PANEL)

    pds = np.geomspace(0.0005, 0.20, 400)
    inv1me50 = 1.0 / (1.0 - math.exp(-50.0))
    inv1me35 = 1.0 / (1.0 - math.exp(-35.0))
    a999 = float(norm.ppf(0.999))

    def rw_curve(cls: str) -> np.ndarray:
        if cls == "fi":
            f = (1.0 - np.exp(-50.0 * pds)) * inv1me50
            r = 1.25 * (0.12 * f + 0.24 * (1.0 - f))
            b = (0.11852 - 0.05478 * np.log(pds)) ** 2
            mat = (1.0 + (2.5 - 2.5) * b) / (1.0 - 1.5 * b)
            lgd = 0.45
        elif cls == "corp":
            f = (1.0 - np.exp(-50.0 * pds)) * inv1me50
            r = 0.12 * f + 0.24 * (1.0 - f)
            b = (0.11852 - 0.05478 * np.log(pds)) ** 2
            mat = 1.0 / (1.0 - 1.5 * b)
            lgd = 0.45
        elif cls == "mort":
            r = np.full_like(pds, 0.15)
            mat = 1.0
            lgd = 0.15
        else:
            f = (1.0 - np.exp(-35.0 * pds)) * inv1me35
            r = 0.03 * f + 0.16 * (1.0 - f)
            mat = 1.0
            lgd = 0.45
        z = (norm.ppf(pds) + np.sqrt(r) * a999) / np.sqrt(1.0 - r)
        k = (lgd * norm.cdf(z) - pds * lgd) * mat
        return 12.5 * k * 100.0

    ax.plot(pds * 100, rw_curve("fi"), color=CORAL, lw=2.2, label="Large FI (1.25x AVCM)")
    ax.plot(pds * 100, rw_curve("corp"), color=CYAN, lw=2.2, label="Corporate (M=2.5y)")
    ax.plot(pds * 100, rw_curve("other"), color=AMBER, lw=2.0, label="Other Retail")
    ax.plot(pds * 100, rw_curve("mort"), color=GREEN, lw=2.0, label="Mortgage (R=0.15)")
    ax.set_xscale("log")
    ax.set_xlabel("Probability of Default PD (%)", color=MUTED, fontsize=9)
    ax.set_ylabel("CRE31 Risk Weight (%)", color=MUTED, fontsize=9)
    ax.set_title("BCBS CRE31 Vasicek ASRF Risk-Weight Curves (99.9%)", color=TEXT, fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(True, which="major", color=BORDER, linestyle="--", alpha=0.55)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BORDER)
    ax.legend(frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8, labelcolor=TEXT, loc="upper left")

    tmp_png = ROOT / "assets" / "_tmp_header.png"
    fig.savefig(tmp_png, facecolor=BG)
    plt.close(fig)

    img = Image.open(tmp_png).convert("RGB")
    draw = ImageDraw.Draw(img)

    def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
            if bold
            else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        )
        for fp in candidates:
            if Path(fp).exists():
                try:
                    return ImageFont.truetype(fp, size)
                except OSError:
                    pass
        return ImageFont.load_default()

    f_title = load_font(48, bold=True)
    f_sub = load_font(20, bold=False)
    f_pill = load_font(15, bold=True)
    f_meta = load_font(15, bold=False)

    arm_sz = data["binaries"]["irb_arm64"]["bytes"]
    neon_cnt = data["binaries"]["irb_arm64"]["opcodes"]["neon_2d_insns"]
    rate = data["benchmark_stress_9m"]["engines"]["irb_arm64"]["m_evals_per_sec"]

    draw.text((48, 56), "irb-silicon", fill="#e6edf3", font=f_title)
    draw.text((50, 120), "Raw Apple Silicon ARM64+NEON Engine", fill="#58a6ff", font=f_sub)
    draw.text((50, 150), "BCBS CRE31 Basel III IRB / ASRF Credit Risk", fill="#8b949e", font=f_sub)

    # Clean technical stat pills (no premature audit text!)
    pills = [
        (f"{arm_sz/1024:.2f} KiB Mach-O", "#238636"),
        ("0 libc / libm", "#1f6feb"),
        (f"{neon_cnt} NEON .2d", "#8957e5"),
        (f"{rate:.1f} M evals/s", "#9e6a03"),
    ]
    px, py = 50, 212
    for text, color in pills:
        bbox = draw.textbbox((0, 0), text, font=f_pill)
        tw = bbox[2] - bbox[0]
        bw = tw + 24
        if px + bw > 610:
            px = 50
            py += 44
        draw.rounded_rectangle([px, py, px + bw, py + 32], radius=6, fill=color)
        draw.text((px + 12, py + 7), text, fill="#ffffff", font=f_pill)
        px += bw + 12

    draw.text((50, 326), "IEEE-754 FP64 Cody erfc + Acklam-Halley Phi^-1 (< 1e-14 rel err)", fill="#c9d1d9", font=f_meta)
    draw.text((50, 352), "HSBC 31 Dec 2025 Pillar 3 CR6: 6 Selected AIRB Portfolios ($921.2B EAD)", fill="#8b949e", font=f_meta)

    img.save(OUT_HEADER, format="JPEG", quality=93, optimize=True)
    tmp_png.unlink(missing_ok=True)
    print(f"Wrote {OUT_HEADER} ({OUT_HEADER.stat().st_size:,} B)")


def main() -> int:
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    make_benchmark_chart(data)
    make_header_image(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
