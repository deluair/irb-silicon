<p align="center">
  <img src="assets/header.jpg" alt="irb-silicon: Raw Apple Silicon ARM64+NEON BCBS CRE31 IRB Credit Risk Engine" width="100%">
</p>

# irb-silicon

**Raw Apple Silicon ARM64+NEON Mach-O engine for BCBS CRE31 (Basel III Final Reforms) Internal Ratings-Based (IRB / ASRF) credit risk capital requirements.**

A standalone Python-to-ARM64 compiler (`compiler/emit_irb.py`) emits a **16,752-byte (`16.36 KiB`)** Apple Silicon Mach-O executable (`dist/irb_arm64`) with **zero libc/libm symbol imports** (`nm -u` empty, `rc=0`; the Mach-O retains a standard `LC_LOAD_DYLIB` command for `/usr/lib/libSystem.B.dylib` as required by macOS `dyld`, with zero imported symbols), **276 genuine NEON `.2d` FP64 SIMD opcodes**, custom IEEE-754 FP64 transcendental and Normal distribution kernels (`< 1e-14` relative error vs 50-digit `mpmath`), and direct Darwin `svc #0x80` syscalls.

> **2026 Regulatory Scope Notice:** On **2026-12-10**, the US Federal Reserve, OCC, and FDIC finalized the US capital rule (effective **2028-01-01**) eliminating internal models (IRB and AMA) for US credit and operational risk. Accordingly, `irb-silicon` implements **BCBS CRE31 (Basel III Final Reforms)** as adopted across **EU (CRR3), UK (PRA Basel 3.1), and Basel Committee jurisdictions**, and reconciles against **UK/EU Pillar 3 disclosures** (HSBC Holdings plc 31 December 2025 UK CR6) — **not** future post-2028 US capital rules.

---

## Benchmarks & Primary-Source Reconciliation

<p align="center">
  <img src="assets/irb_benchmark.png" alt="irb-silicon 9M-Eval Stress Sweep Benchmark and HSBC 31 Dec 2025 CR6 Reconciliation" width="100%">
</p>

### 1. Interleaved Performance Benchmarks (Apple M5 Max, `macOS 27.3.1`, Single-Threaded)

All binaries execute the same algorithm, binary SoA I/O format (`IRB1` -> `IRBO`), input/runtime validation, and hardware timer boundaries (`CNTVCT_EL0` / live `CNTFRQ_EL0`, overflow-safe integer nanosecond conversion), measured as the **median of 7 interleaved rounds** after warmup (source: [`data/benchmark_results.json`](data/benchmark_results.json)).

**Benchmark Portfolio Construction:** Workloads A and B evaluate a **synthetic** 1,000,000-exposure portfolio generated deterministically (`seed=20261224`) by sampling bands from HSBC's 63 matched performing CR6 bands with band-EAD sampling probabilities, adding within-band log-normal/normal dispersion, and scaling individual exposures by band EAD (`python/irb_oracle.py:build_stress_portfolio`).

#### Workload A: 9M-Eval Macro Stress Sweep (`1,000,000` synthetic exposures × `9` PD/LGD shock scenarios, summary output)

| Engine | Implementation | Binary Size | Live `CNTFRQ_EL0` | Median Compute (ms) | Throughput (M evals/s) | Speedup (`irb_arm64` vs) | Scenario Agg Max Rel Err vs `irb_arm64` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dist/irb_arm64`** | **Raw Python-emitted AArch64+NEON (0 libc/libm imports)** | **16,752 B (16.36 KiB)** | **24,000,000 Hz** | **255.63 ms** | **35.21 M/s** | **1.00× (baseline)** | — |
| `baselines/c/irb_c_simd` | Matched NEON-C (`clang -O3 -mcpu=native`, strict IEEE-754) | 33,800 B (33.01 KiB) | 1,000,000,000 Hz | 266.99 ms | 33.71 M/s | **1.04× faster** | `3.32e-16` |
| `python/irb_oracle.py` | Vectorized NumPy + SciPy (`scipy.stats.norm`) | — | `perf_counter_ns` | 337.80 ms | 26.64 M/s | **1.32× faster** | `3.26e-14` |
| `baselines/c/irb_c` | Matched Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 33,832 B (33.04 KiB) | 1,000,000,000 Hz | 437.50 ms | 20.57 M/s | **1.71× faster** | `6.48e-14` |

#### Workload B: 1M-Exposure Full Per-Exposure Output (`1,000,000` synthetic exposures × `1` scenario, writing 32 MB `R, K, EL, RWA`)

Measured directly across all `1,000,000` per-exposure `R`, `K`, `EL`, and `RWA` output elements (not just scenario totals):

| Engine | Median Compute (ms) | Throughput (M evals/s) | Speedup (`irb_arm64` vs) | Per-Exp Max Rel Err (`R` / `K` / `EL` / `RWA`) | Scenario Agg Max Rel Err |
| :--- | ---: | ---: | ---: | :--- | ---: |
| **`dist/irb_arm64`** | **30.70 ms** | **32.57 M/s** | **1.00×** | — | — |
| `baselines/c/irb_c_simd` | 31.83 ms | 31.42 M/s | **1.04× faster** | `0.00e+00` / `3.61e-15` / `0.00e+00` / `3.58e-15` (`276,058` 1–2 ULP RWA diffs) | `0.00e+00` |
| `python/irb_oracle.py` | 47.66 ms | 20.98 M/s | **1.55× faster** | `4.44e-16` / `6.37e-15` / `0.00e+00` / `6.29e-15` (`892,791` RWA diffs) | `3.14e-14` |
| `baselines/c/irb_c` | 51.74 ms | 19.33 M/s | **1.69× faster** | `4.44e-16` / `3.69e-15` / `0.00e+00` / `3.67e-15` (`414,144` RWA diffs) | `3.25e-14` |

#### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Verified Value (Apple M5 Max, `macOS 27.3.1`, Apple clang 21.0.0) |
| :--- | :--- |
| **`arm64_ms`** | **`255.63 ms`** (`255.629 ms` median / `255.07 ms` min of 7 interleaved reps, `35.21 M evals/s`; 15-rep confirmation `262.83 ms`, min `254.99 ms`; Workload B 1M full: `30.70 ms`) |
| **`fair_c_ms`** | **`266.99 ms`** (`266.985 ms` median / `266.53 ms` min of 7 interleaved reps, `33.71 M evals/s`; 15-rep confirmation `274.24 ms`, min `266.77 ms`; Workload B 1M full: `31.83 ms`; `clang -O3 -mcpu=native -Wall -Wextra -Werror`) |
| **`live_ratio`** | **`1.044×`** (`266.985 / 255.629 = 1.0444×`; 15-rep confirmation `1.0434×`; Workload B `1.037×`) |
| **`prior_ratio`** | `1.037×` (`1.04×` on Apple M5, `356.186 / 343.583 ms`, Dec 24, 2026) |
| **`handicap_fixed`** | Symmetric — ARM64: eliminated 56 redundant `mov.16b` in Cody/Acklam Horner chains (`vec_erf_small`, `erfc_eval_r2`, `erfc_eval_r3`, `vec_phi_inv`) via register ping-pong + tail-called `erfc_only_r2 -> erfc_eval_r2` (`1,329 -> 1,272` insns; 0 `eor.16b` stalls, 0 2-branch loops verified); C-SIMD: added `restrict` to all 15 SoA pointers + peeled `is_tail` check out of inner pair loop (`-mcpu=native` already present) |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math` / `-Ofast` anywhere in repo; strict IEEE-754 FP64 parity (`3.32e-16` scenario agg, `3.58e-15` per-exposure RWA, `< 1e-14` vs 50-digit `mpmath`) |
| **`verdict`** | **STATISTICAL TIE (`1.044×`)** — `scripts/verify.sh` 6/6 gates 100% PASS; raw ARM64+NEON holds a modest +4.4% edge in `16,752 B` zero-libc via custom register-tier ABI, while Rust/C + explicit NEON intrinsics remains pragmatic for portable multi-core production |

> **Apple Silicon Timer Note (`CNTFRQ_EL0`):** On modern macOS / Apple Silicon, binaries stamped with macOS 15+ SDK (`clang` outputs) receive ARMv8.6 Enhanced Counter `1,000,000,000 Hz` ticks from `CNTVCT_EL0`, whereas macOS 14 SDK Mach-Os (`dist/irb_arm64`) receive legacy `24,000,000 Hz` ticks. Every binary reads its own live `CNTFRQ_EL0` register and writes it into the `IRBO` header so wall-clock conversion is exact and immune to clock-rate mismatch.

---

### 2. Primary-Source Pillar 3 Reconciliation: HSBC Holdings plc (31 Dec 2025 UK CR6 — 6 Selected Performing AIRB Portfolios)

Primary CR6 fields (`on_bs`, `off_bs`, `ccf`, `ead`, `pd`, `obligors`, `lgd`, `maturity_reported_yr`, `reported_rwa`, `rwa_density`, `el`, `provisions`) are extracted from **HSBC Holdings plc Pillar 3 Disclosures at 31 December 2025** (Table 44: UK CR6, pages 54, 56, 57, 59, 60, 62, published 2026-02-25) and cryptographically pinned via SHA-256 in [`data/manifest.json`](data/manifest.json) (`data/raw/hsbc_pillar3_2025.pdf` + `data/hsbc_cr6.csv`, covering both 31 Dec 2025 and comparative 31 Dec 2024 leaf PD bands).

**Scope & Omissions Disclosed:**
- **Selected 6 AIRB portfolios only (not HSBC's full IRB book):** The table below covers 6 selected performing AIRB portfolios (`AIRB_Corporate_Other`, `AIRB_Corporate_SME`, `AIRB_Institutions`, `AIRB_Retail_Mortgage_NonSME`, `AIRB_Retail_QRRE`, `AIRB_Retail_Other_NonSME`). It **excludes** HSBC's other Table 44 AIRB portfolios: **Central governments & central banks** (`$505.9B EAD / $53.5B RWA`, p. 53), **Corporate – Specialised lending** (`$15.8B EAD / $6.7B RWA`, p. 55), **Retail – Secured by immovable property SME** (`$0.1B EAD / $0.1B RWA`, p. 58), **Retail – Other SME** (`$3.7B EAD / $2.9B RWA`, p. 61), all `100.00% (Default)` bands, and all FIRB portfolios (pp. 63+).
- **Rounded-to-zero EAD bands excluded from matched sample:** In HSBC's PDF, `—` denotes nil or `< $0.05B` and parses as `0.0`. Filtering to `EAD > 0` leaves **63 matched-sample performing leaf bands** (`$921.2B EAD`, `$269.9B` reported RWA) out of **70 performing rows** in these 6 portfolios (`$270.0B` reported RWA). Specifically, **5 non-empty performing bands** with rounded-to-zero EAD are excluded, including `AIRB_Institutions` band `2.5 to <5` (`16` obligors, **`$0.1B` reported RWA**), which accounts for the `$270.0B` vs `$269.9B` difference.
- **Obligor count caveat:** Summing band obligor counts across the 63 matched bands yields `26.68 million` band-obligor entries; per Pillar 3 reporting rules, obligors with exposures across multiple PD bands are counted in each applicable band.

Across the **63 matched-sample performing leaf PD bands**, `dist/irb_arm64` matches the independent `scipy.stats.norm` CRE31 oracle to **`2.19e-15`** max relative RWA error (`1.00×`) / **`2.21e-15`** (`1.06×`):

| HSBC UK CR6 Portfolio (31 Dec 2025, 6 Selected Performing Portfolios) | CRE31 Class | Performing EAD ($B) | HSBC Reported RWA ($B) | `irb-silicon` CRR II `1.06×` ($B) | Diff vs HSBC | `irb-silicon` Illustrative `1.00×` ($B)* | Diff vs HSBC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AIRB_Corporate_Other` | Corporate (`0`) | 373.2 | 178.3 | 172.09 | -3.5% | 162.35 | -8.9% |
| `AIRB_Corporate_SME` | Corporate SME (`1`) | 9.4 | 5.7 | 6.94 | +21.8% | 6.55 | +14.9% |
| `AIRB_Institutions` | Large FI `1.25×` AVCM (`2`) | 85.4 | 15.4 | 15.98 | +3.8% | 15.08 | -2.1% |
| `AIRB_Retail_Mortgage_NonSME` | Retail Mortgage (`3`) | 349.5 | 42.0 | 33.00 | -21.4% | 31.13 | -25.9% |
| `AIRB_Retail_QRRE` | Retail QRRE (`4`) | 72.3 | 16.4 | 13.41 | -18.2% | 12.65 | -22.8% |
| `AIRB_Retail_Other_NonSME` | Retail Other (`5`) | 31.4 | 12.1 | 11.40 | -5.8% | 10.76 | -11.1% |
| **6 Selected Performing Portfolios (Matched Sample, 63 bands)** | **6 Classes** | **921.2** | **269.9** *(all 70 bands: 270.0)* | **252.83** | **-6.3%** | **238.52** | **-11.6%** |

*\*The illustrative `1.00×` column removes the CRR II `1.06×` scalar while retaining HSBC's disclosed A-IRB own-estimate LGDs across all 6 portfolios. Under Basel III Final Reforms (`CRE30`), A-IRB is removed for financial institutions and large corporates (`> €500m` consolidated revenue), which must migrate to F-IRB supervisory LGDs; Pillar 3 CR6 does not split `AIRB_Corporate_Other` by the `€500m` revenue threshold.*

**Modeling Assumptions Stored Alongside Extracted PDF Fields (`data/hsbc_cr6.csv`):**
1. **Assumed SME turnover (`S = €25m`):** HSBC's CR6 table does not disclose firm-level annual sales; `sme_sales_eur_m = 25.0` is a modeling assumption (not extracted from the PDF) that directly affects the SME firm-size correlation adjustment and the `+21.8%` SME difference.
2. **Assumed benchmark SA risk weights (`sa_rw_benchmark`):** Unrated benchmark weights (`100%` Corp, `85%` SME, `40%` Inst, `35%` Mortgage, `75%` Retail) are modeling assumptions stored in the CSV for the illustrative floor sensitivity — not extracted from HSBC's PDF.
3. **Maturity defaults:** Retail bands report `—` maturity and use `maturity_cre31_yr = 2.5` as a placeholder (unused since retail `mat = 1.0`); wholesale bands with reported maturity `< 1.0 yr` are clamped to `[1.0, 5.0]` per CRE31.
4. **Universal `1.25×` AVCM on `AIRB_Institutions`:** All `AIRB_Institutions` bands receive the `1.25×` correlation multiplier; `CRE31.7` restricts AVCM to regulated financial institutions with assets `≥ $100B` and unregulated financial institutions, a split not disclosed in CR6.
5. **Simplified input floors (`flag 0x1`) & sub-portfolio output floor (`RBC20`):** When input floors are enabled, all QRRE exposures receive the `10 bps` revolver PD floor (CR6 does not separate QRRE transactors, which carry a `5 bps` floor under `CRE32.58`), and LGD floors use fixed unsecured/benchmark values without collateral differentiation (`CRE32.16`/`CRE32.58`). The illustrative `72.5% × $615.45B SA RWA = $446.20B` figure applies the `72.5%` ratio to this 6-portfolio credit subset only, whereas the regulatory output floor (`RBC20`) applies to aggregate bank-wide RWA across all risk types.

**Unexplained Residual Gaps (Honest Attribution):**
- Because `K(PD)` is concave over most of the PD range, evaluating `K` at band-average `PD` tends to push recomputed RWA **upward** rather than downward — so band-averaging alone does **not** explain the `-6.3%` CRR II gap.
- Page 53 of HSBC's Pillar 3 states *"The risk parameters within this table do not reflect the application of PMAs"* (Post-Model Adjustments), and UK CRR II applies national/PRA floors and a tiered Art. 501 SME supporting factor. However, HSBC's CR6 tables do not disclose PMA magnitudes, loan-level dispersion, or SME tier splits; accordingly, the `-21.4%` mortgage, `-18.2%` QRRE, `+21.8%` SME, and `-6.3%` aggregate residuals remain **unquantified** without loan-level tapes and confidential regulatory add-on schedules.

---

## BCBS CRE31 / CRE32 Mathematical Specification

Implemented identically across `dist/irb_arm64`, `baselines/c/irb_c_simd.c`, `baselines/c/irb_c.c`, and `python/irb_oracle.py`:

- **Asset Correlation `R(PD)` (BCBS CRE31):**
  - **Corporate (`0`):** $R = 0.12 \cdot f_{50}(PD) + 0.24 \cdot (1 - f_{50}(PD))$, where $f_k(PD) = \frac{1 - e^{-k \cdot PD}}{1 - e^{-k}}$ (`CRE31.5`).
  - **Corporate SME (`1`):** $R_{\text{SME}} = R_{\text{corp}} - 0.04 \cdot \left(1 - \frac{\mathrm{clamp}(S, 5, 50) - 5}{45}\right)$ where $S$ is annual sales in EUR millions (`CRE31.8`).
  - **Large / Unregulated Financial Institution (`2`):** $R_{\text{FI}} = 1.25 \cdot R_{\text{corp}}$ (1.25× AVCM multiplier, `CRE31.7`).
  - **Retail Residential Mortgage (`3`):** $R = 0.15$ (`CRE31.14`).
  - **Retail Qualifying Revolving / QRRE (`4`):** $R = 0.04$ (`CRE31.15`).
  - **Retail Other (`5`):** $R = 0.03 \cdot f_{35}(PD) + 0.16 \cdot (1 - f_{35}(PD))$ (`CRE31.16`).
- **Maturity Adjustment (wholesale classes `0..2`; `1.0` for retail `3..5`):**
  $$b(PD) = (0.11852 - 0.05478 \cdot \ln(PD))^2, \qquad \mathrm{Mat}(M, PD) = \frac{1 + (M - 2.5)\,b(PD)}{1 - 1.5\,b(PD)}$$
  Wholesale exposures where $1 - 1.5\,b(PD) \le 0$ ($PD \lesssim 2.93 \times 10^{-6}$ when input floors are disabled) are explicitly rejected with deterministic exit code `6` (and `ValueError` in the Python oracle) rather than producing negative or infinite capital.
- **Vasicek ASRF Unexpected-Loss Capital Requirement `K`:**
  $$K = \left[LGD \cdot \Phi\!\left(\frac{\Phi^{-1}(PD) + \sqrt{R}\,\Phi^{-1}(\alpha)}{\sqrt{1 - R}}\right) - PD \cdot LGD\right] \cdot \mathrm{Mat}(M, PD), \qquad \alpha = 0.999$$
- **Expected Loss, RWA & Illustrative Floor Comparison:**
  $$EL = PD \cdot LGD \cdot EAD, \qquad RWA_{\text{IRB}} = 12.5 \cdot s_{\text{reg}} \cdot K \cdot EAD, \qquad RWA_{\text{floored}} = \max\!\left(\sum RWA_{\text{IRB}},\; f_{\text{out}} \sum RWA_{\text{SA}}\right)$$
- **Input Floors (optional header bit `0x1`; `CRE32.4`, `CRE32.16`, `CRE32.58`):** Final PD floor `0.05%` (`0.10%` QRRE revolver; or legacy uniform `0.03%` via header bit `0x2`, which requires `0x1` to be set) and simplified collateral-undifferentiated LGD floors (`25%` wholesale, `5%` mortgage, `50%` QRRE, `30%` other retail).

---

## 50-Digit `mpmath` Precision Audit (Measured Directly on `dist/irb_arm64`)

Using the binary's built-in `IRBM` math-probe mode (`scripts/mpmath_check.py`, 101 dense points per kernel including `p ∈ [10⁻¹², 1 - 10⁻¹²]`, `z ∈ [-8, +8]`, `x_exp ∈ [-709, +10]`, `x_log ∈ [10⁻¹², 100]`, with NaN-safe error reductions and explicit `< 1e-14` assertions on every kernel and CRE31 `R, K, EL, RWA`):

| Shipped Raw ARM64+NEON Kernel | Algorithm | Max Relative Error vs 50-Digit `mpmath` |
| :--- | :--- | ---: |
| `vec_exp(x)` | Cody-Waite range reduction + degree-13 Horner (`fmla.2d`) | **`1.09e-16`** |
| `vec_log(x)` | IEEE-754 bit extraction + degree-19 odd polynomial | **`9.54e-17`** |
| `vec_phi(z)` | 3-region Cody (1969) rational `erfc` with exact `x²` split | **`6.60e-15`** |
| `vec_phi_inv(p)` | Acklam rational + 1 cancellation-free left-tail Halley step | **`2.03e-16`** |
| CRE31 `R` (all 6 classes) | NEON `.2d` SIMD class blending (`cmeq.2d` + `bsl.16b`) + retail fast path | **`9.84e-17`** |
| CRE31 `K` (all 6 classes) | Full Vasicek ASRF + guarded maturity adjustment | **`1.12e-15`** |
| CRE31 `EL` (all 6 classes) | `PD * LGD * EAD` | **`8.44e-17`** |
| CRE31 `RWA` (all 6 classes) | `12.5 * K * EAD` | **`1.07e-15`** |

---

## Binary Hardening & Deterministic Exit Codes

- **Binary Footprint:** `16,752 B` (`16.36 KiB` = `5,088 B` machine code across `1,272` AArch64 insns + `2,256 B` 16-byte splatted `__const` pool; SHA-256 `282684c54ae05646781d7504bcbeabe1f48d01d86ac28374e96520d0d76b9255`).
- **Zero External Symbol Imports:** `nm -u dist/irb_arm64` exits `0` with empty output (the Mach-O contains an `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` for macOS `dyld` compatibility, with zero imported functions); valid ad-hoc `codesign -vvv`; `otool -tvj` verified `276` NEON `.2d` + `71` NEON `.16b` ops, `0` `x18` touches, `0` invalid/UDF instructions, and strict `sp`/`xzr` verification.
- **Register-Tier Allocation:** Disjoint vector register tiers across math subroutines (`v0..v7` `vec_exp`/`vec_log`, `v8..v13` `vec_erfc_pos`, `v14..v15` `vec_phi`, `v16..v21` `vec_phi_inv`, `v22..v31` CRE31 exposure loop & accumulators); per-pair `EAD`, `M`, `S`, and scenario `lgd_add`/`scale_12_5` pass through a 16-byte-aligned stack arg block.
- **Deterministic Exit Codes (tested identically on `irb_arm64`, `irb_c_simd`, `irb_c`):**
  - `0`: Success
  - `1`: Bad CLI arguments (`argc != 3`)
  - `2`: Input file open / `fstat64` / `mmap` error
  - `3`: TOCTOU-free input == output aliasing detected by opening output **without** `O_TRUNC`, calling `fstat64(out_fd)` (fail-closed on error), and comparing `(st_dev, st_ino)` against `in_fd` **before** `ftruncate(out_fd, 0)` (verified on direct path, symlink, and real hardlink in both `IRB1` and `IRBM` modes)
  - `4`: Invalid header, unknown magic/version/flags (including `flag 0x2` without `0x1`), bad/NaN confidence or output floor percentage, overflow, or file size mismatch
  - `5`: Non-finite input (`NaN`, `+Inf`, `-Inf` rejected via exponent mask `0x7FF`)
  - `6`: Domain/range violation (`PD ∉ (0,1)`, `LGD ∉ [0,1]`, `EAD < 0`, `M ∉ [1,5]`, `S < 0`, `SA_RW < 0`, `asset_class > 5`, invalid shocks, wholesale maturity denominator pole `1 - 1.5*b(PD) <= 0`, `pd_eff < DBL_MIN`, `K < 0`, non-finite computed output/aggregate overflow such as `EAD=1e308 * SA_RW=2`, or `IRBM` probe `x_exp > 709` / subnormal `p` or `x_log`)
  - `7`: Output file open / `fstat64` / `ftruncate` / `mmap` error

---

## Quick Start & Local Verification

```bash
# Run all 6 hardened gates (manifest SHA-256 verify, compile, binary audit,
# C baselines, 50-digit mpmath audit, exit-code/aliasing/pole/overflow/HSBC tests, hygiene):
bash scripts/verify.sh

# Re-run interleaved benchmarks and regenerate dark-mode charts:
python3 benchmarks/run_benchmarks.py
python3 scripts/make_charts.py

# Verify immutable primary data manifest (read-only default; fails closed on missing files):
python3 scripts/fetch_data.py --verify
```

---

## Scope, Limitations & Where We Lose

1. **Regulatory Scope & 2026 US Capital Rule Divergence:** This engine implements **BCBS CRE31 (Basel III Final Reforms)** for international, EU (CRR3), and UK (PRA Basel 3.1) banking supervision. Following the **2026-12-10** US Fed/OCC/FDIC final capital rule (effective 2028-01-01), US large banks will no longer use internal IRB models for credit risk; do **not** apply these formulas to post-2028 US regulatory capital reporting.
2. **Pillar 3 Band-Average vs Loan-Level Gap:** Public Pillar 3 CR6 disclosures report exposure-weighted band averages rather than loan-level tapes and omit confidential Post-Model Adjustments (PMAs), collateral haircuts, revenue-threshold A-IRB/F-IRB splits (`CRE30`), and defaulted-asset best-estimate expected loss (`EL_BE`).
3. **Not a Certified Regulatory Reporting System:** `irb-silicon` is an open-source quantitative engineering and systems-performance reference. It does not implement full CRR3/CRE32 credit risk mitigation (CRM) substitution, double-default treatment, specialized lending slotting (`CR10`), purchased receivables dilution risk, or bank-specific downturn LGD calibration.
4. **Where Raw ARM64+NEON Loses to Alternatives:**
   - **Multi-core & GPU scaling:** `dist/irb_arm64` runs single-threaded (`35.21 M evals/s` on Apple M5 Max). A multi-threaded C/Rust/Accelerate implementation across multiple CPU cores or GPU compute units will outperform any single-threaded binary on multi-million-exposure portfolios.
   - **Portability & maintainability:** `dist/irb_arm64` targets macOS Apple Silicon (`arm64` Darwin syscall ABI) exclusively. While it beats single-threaded `clang -O3 -mcpu=native` NEON-C by `1.04×` (`255.63 ms` vs `266.99 ms`) in half the binary size (`16.36 KiB` vs `33.01 KiB`), standard C (`baselines/c/irb_c.c` with `#if defined(__aarch64__)` guard) or Rust is vastly preferable when cross-platform Linux/x86-64 portability, compiler sanitizers, and large-team maintenance matter more than zero-import raw Mach-O minimalism.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (irb-silicon):** **No for general production (`1.044×`, statistical tie vs matched NEON-C / LLVM on Apple M5 Max) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Modest +4.4% edge over matched strict-IEEE-754 NEON-C (`255.63` vs `266.99 ms`) via register-pinned `norm_inv`/`norm_cdf` in `16.36 KiB`; Rust/C + NEON matches ~96% of throughput with multi-core scaling. Virtually all of the speedup over scalar C (`1.71×`) and high-level runtimes (`1.32×` vs NumPy/SciPy) comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,752 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Basel III IRB 9M Exposure-Scenario Stress (35.2M evals/s, M5 Max)`) | **`255.63 ms`** (`1.00×`) | `266.99 ms` (**`1.044×`**) | `437.50 ms` (`1.71×`) | `337.80 ms` (`1.32×` vs NumPy/SciPy) |
| **Binary Footprint & Imports** | **`16,752 B`**, `618` NEON/Q ops (`276` `.2d` + `71` `.16b`), **`0` libc/libm imports** | `33,800 B` (`clang`/LLVM; same backend as `rustc`) | `33,832 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — see [LICENSE](LICENSE).
