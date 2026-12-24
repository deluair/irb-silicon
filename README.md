<p align="center">
  <img src="assets/header.jpg" alt="irb-silicon: Raw Apple Silicon ARM64+NEON BCBS CRE31 IRB Credit Risk Engine" width="100%">
</p>

# irb-silicon

**Zero-dependency raw Apple Silicon ARM64+NEON Mach-O engine for BCBS CRE31 (Basel III Final Reforms) Internal Ratings-Based (IRB / ASRF) credit risk capital requirements.**

A standalone Python-to-ARM64 compiler (`compiler/emit_irb.py`) emits a **16,752-byte** Apple Silicon Mach-O executable (`dist/irb_arm64`) with **zero libc/libm imports** (`nm -u` empty, `rc=0`), **266 genuine NEON `.2d` FP64 SIMD opcodes**, custom IEEE-754 FP64 transcendental and Normal distribution kernels (`< 1e-14` relative error vs 50-digit `mpmath`), and direct Darwin `svc #0x80` syscalls.

> **2026 Regulatory Scope Notice:** On **2026-12-10**, the US Federal Reserve, OCC, and FDIC finalized the US capital rule (effective **2028-01-01**) eliminating internal models (IRB and AMA) for US credit and operational risk. Accordingly, `irb-silicon` implements **BCBS CRE31 (Basel III Final Reforms)** as adopted across **EU (CRR3), UK (PRA Basel 3.1), and Basel Committee jurisdictions**, and reconciles directly against **UK/EU Pillar 3 disclosures** (HSBC Holdings plc 31 December 2025 UK CR6) — **not** future post-2028 US capital rules.

---

## Benchmarks & Primary-Source Reconciliation

<p align="center">
  <img src="assets/irb_benchmark.png" alt="irb-silicon 9M-Eval Stress Sweep Benchmark and HSBC 31 Dec 2025 CR6 Reconciliation" width="100%">
</p>

### 1. Interleaved Performance Benchmarks (Apple M4, Single Core)

All binaries execute the exact same algorithm, binary SoA I/O format (`IRB1` -> `IRBO`), input validation, and hardware timer boundaries (`CNTVCT_EL0` / live `CNTFRQ_EL0`, overflow-safe integer nanosecond conversion), measured as the **median of 7 interleaved rounds** after warmup (source: [`data/benchmark_results.json`](data/benchmark_results.json)):

#### Workload A: 9M-Eval Macro Stress Sweep (`1,000,000` exposures × `9` PD/LGD shock scenarios, summary output)

| Engine | Implementation | Binary Size | Live `CNTFRQ_EL0` | Median Compute (ms) | Throughput (M evals/s) | Speedup (`irb_arm64` vs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`dist/irb_arm64`** | **Raw Python-emitted AArch64+NEON (0 libc/libm)** | **16,752 B** | **24,000,000 Hz** | **291.93 ms** | **30.83 M/s** | **1.00× (baseline)** |
| `baselines/c/irb_c_simd` | Matched NEON-C (`clang -O3 -mcpu=native`) | 33,816 B | 1,000,000,000 Hz | 330.78 ms | 27.21 M/s | **1.13× faster** |
| `python/irb_oracle.py` | Vectorized NumPy + SciPy (`scipy.stats.norm`) | — | `perf_counter_ns` | 413.14 ms | 21.79 M/s | **1.42× faster** |
| `baselines/c/irb_c` | Matched Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 33,832 B | 1,000,000,000 Hz | 507.60 ms | 17.73 M/s | **1.74× faster** |

#### Workload B: 1M-Exposure Full Per-Exposure Output (`1,000,000` exposures × `1` scenario, writing 32 MB `R, K, EL, RWA`)

| Engine | Median Compute (ms) | Throughput (M evals/s) | Speedup (`irb_arm64` vs) | Max Rel Parity vs `irb_arm64` |
| :--- | ---: | ---: | ---: | ---: |
| **`dist/irb_arm64`** | **34.37 ms** | **29.10 M/s** | **1.00×** | — |
| `baselines/c/irb_c_simd` | 39.39 ms | 25.39 M/s | **1.15× faster** | `0.00e+00` (exact) |
| `python/irb_oracle.py` | 55.68 ms | 17.96 M/s | **1.62× faster** | `< 4.3e-15` |
| `baselines/c/irb_c` | 62.44 ms | 16.02 M/s | **1.82× faster** | `3.25e-14` |

> **Apple Silicon Timer Note (`CNTFRQ_EL0`):** On Apple M4 / modern macOS, binaries stamped with macOS 15+ SDK (`clang` outputs) receive ARMv8.6 Enhanced Counter `1,000,000,000 Hz` ticks from `CNTVCT_EL0`, whereas macOS 14 SDK Mach-Os (`dist/irb_arm64`) receive legacy `24,000,000 Hz` ticks. Every binary reads its own live `CNTFRQ_EL0` register and writes it into the `IRBO` header so wall-clock conversion is exact and immune to clock-rate mismatch.

---

### 2. Primary-Source Pillar 3 Reconciliation: HSBC Holdings plc (31 Dec 2025 UK CR6)

Primary data is extracted directly from **HSBC Holdings plc Pillar 3 Disclosures at 31 December 2025** (Table 44: UK CR6, pages 54–62, published 2026-02-25) and cryptographically pinned via SHA-256 in [`data/manifest.json`](data/manifest.json) (`data/raw/hsbc_pillar3_2025.pdf` + `data/hsbc_cr6.csv`, covering both 31 Dec 2025 and comparative 31 Dec 2024 leaf PD bands).

Across **63 performing leaf PD bands** (`0 < PD < 1`, excluding the `100.00% (Default)` band) totaling **$921.2B EAD** across **26.68 million obligors**, `dist/irb_arm64` matches the independent `scipy.stats.norm` CRE31 oracle to **`4.25e-15` max relative RWA error**:

| HSBC UK CR6 Portfolio (31 Dec 2025 Performing) | CRE31 Class | Performing EAD ($B) | HSBC Reported RWA ($B) | `irb-silicon` CRR II `1.06×` ($B) | Diff vs HSBC | `irb-silicon` CRE31 `1.00×` ($B) | Diff vs HSBC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AIRB_Corporate_Other` | Corporate (`0`) | 373.2 | 178.3 | 172.09 | -3.5% | 162.35 | -8.9% |
| `AIRB_Corporate_SME` | Corporate SME (`1`) | 9.4 | 5.7 | 6.94 | +21.8% | 6.55 | +14.9% |
| `AIRB_Institutions` | Large FI `1.25×` AVCM (`2`) | 85.4 | 15.4 | 15.98 | +3.8% | 15.08 | -2.1% |
| `AIRB_Retail_Mortgage_NonSME` | Retail Mortgage (`3`) | 349.5 | 42.0 | 33.00 | -21.4% | 31.13 | -25.9% |
| `AIRB_Retail_QRRE` | Retail QRRE (`4`) | 72.3 | 16.4 | 13.41 | -18.2% | 12.65 | -22.8% |
| `AIRB_Retail_Other_NonSME` | Retail Other (`5`) | 31.4 | 12.1 | 11.40 | -5.8% | 10.76 | -11.1% |
| **Total Performing Book** | **All 6 Classes** | **921.2** | **269.9** | **252.83** | **-6.3%** | **238.52** | **-11.6%** |

**Why band-average CRE31 differs from HSBC's reported CR6 RWAs:**
1. **Jensen's inequality in nonlinear ASRF aggregation:** Pillar 3 CR6 reports exposure-weighted average `PD`, `LGD`, and `M` per PD band; because the Vasicek capital function `K(PD, LGD, M)` is strongly nonlinear, `K(E[PD], E[LGD], E[M]) ≠ E[K(PD, LGD, M)]` relative to HSBC's loan-level sums.
2. **UK CRR II `1.06×` scaling factor:** HSBC's 31 Dec 2025 filing was prepared under UK CRR II (which retains the legacy `1.06×` IRB scalar); BCBS CRE31 Basel III Final Reforms eliminate the `1.06×` scalar (`1.00×`).
3. **Post-Model Adjustments (PMAs) & PRA floors:** Page 53 of HSBC's Pillar 3 explicitly notes *"The risk parameters within this table do not reflect the application of PMAs"*. UK PRA SS11/13 mortgage LGD floors and PMAs account for most of the `-21.4%` mortgage gap, while the UK CRR II Art. 501 SME supporting factor (`0.7619` discount: `$6.94B × 0.7619 = $5.29B`) explains why raw CRE31 is higher than HSBC's reported SME RWA.
4. **Illustrative Basel III `72.5%` Output Floor:** Using unrated benchmark Standardized Approach risk weights (`100%` Corp, `85%` SME, `40%` Inst, `35%` Mortgage, `75%` Retail), `72.5% × $615.45B SA RWA = $446.20B`, illustrating why the Basel III output floor binds sharply on low-LGD A-IRB books whenever external ratings/LTV splits are absent.

---

## BCBS CRE31 Mathematical Specification

Implemented identically across `dist/irb_arm64`, `baselines/c/irb_c_simd.c`, `baselines/c/irb_c.c`, and `python/irb_oracle.py`:

- **Asset Correlation `R(PD)`:**
  - **Corporate (`0`):** $R = 0.12 \cdot f_{50}(PD) + 0.24 \cdot (1 - f_{50}(PD))$, where $f_k(PD) = \frac{1 - e^{-k \cdot PD}}{1 - e^{-k}}$.
  - **Corporate SME (`1`):** $R_{\text{SME}} = R_{\text{corp}} - 0.04 \cdot \left(1 - \frac{\mathrm{clamp}(S, 5, 50) - 5}{45}\right)$ where $S$ is annual sales in EUR millions (CRE31.8).
  - **Large / Unregulated Financial Institution (`2`):** $R_{\text{FI}} = 1.25 \cdot R_{\text{corp}}$ (1.25× AVCM multiplier, CRE31.6).
  - **Retail Residential Mortgage (`3`):** $R = 0.15$ (CRE31.13).
  - **Retail Qualifying Revolving / QRRE (`4`):** $R = 0.04$ (CRE31.14).
  - **Retail Other (`5`):** $R = 0.03 \cdot f_{35}(PD) + 0.16 \cdot (1 - f_{35}(PD))$ (CRE31.15).
- **Maturity Adjustment (wholesale classes `0..2`; `1.0` for retail `3..5`):**
  $$b(PD) = (0.11852 - 0.05478 \cdot \ln(PD))^2, \qquad \mathrm{Mat}(M, PD) = \frac{1 + (M - 2.5)\,b(PD)}{1 - 1.5\,b(PD)}$$
- **Vasicek ASRF Unexpected-Loss Capital Requirement `K`:**
  $$K = \left[LGD \cdot \Phi\!\left(\frac{\Phi^{-1}(PD) + \sqrt{R}\,\Phi^{-1}(\alpha)}{\sqrt{1 - R}}\right) - PD \cdot LGD\right] \cdot \mathrm{Mat}(M, PD), \qquad \alpha = 0.999$$
- **Expected Loss, RWA & Output Floor:**
  $$EL = PD \cdot LGD \cdot EAD, \qquad RWA_{\text{IRB}} = 12.5 \cdot s_{\text{reg}} \cdot K \cdot EAD, \qquad RWA_{\text{floored}} = \max\!\left(\sum RWA_{\text{IRB}},\; 0.725 \sum RWA_{\text{SA}}\right)$$
- **Input Floors (optional header bit `0x1`):** CRE31 final PD floor `0.05%` (`0.10%` QRRE revolver; or legacy `0.03%` via header bit `0x2`) and benchmark A-IRB LGD floors (`25%` wholesale, `5%` mortgage, `50%` QRRE, `30%` other retail).

---

## 50-Digit `mpmath` Precision Audit (Measured Directly on `dist/irb_arm64`)

Using the binary's built-in `IRBM` math-probe mode (`scripts/mpmath_check.py`, 101 dense points per kernel including `p ∈ [10⁻¹², 1 - 10⁻¹²]`, `z ∈ [-8, +8]`, `x_exp ∈ [-708, +10]`, `x_log ∈ [10⁻¹², 100]`):

| Shipped Raw ARM64+NEON Kernel | Algorithm | Max Relative Error vs 50-Digit `mpmath` |
| :--- | :--- | ---: |
| `vec_exp(x)` | Cody-Waite range reduction + degree-13 Horner (`fmla.2d`) | **`1.09e-16`** |
| `vec_log(x)` | IEEE-754 bit extraction + degree-19 odd polynomial | **`9.54e-17`** |
| `vec_phi(z)` | 3-region Cody (1969) rational `erfc` with exact `x²` split | **`6.60e-15`** |
| `vec_phi_inv(p)` | Acklam rational + 1 cancellation-free left-tail Halley step | **`2.03e-16`** |
| CRE31 `R` (all 6 classes) | Branchless NEON `.2d` class dispatch (`cmeq.2d` + `bsl.16b`) | **`9.84e-17`** |
| CRE31 `K` (all 6 classes) | Full Vasicek ASRF + maturity adjustment | **`1.12e-15`** |
| CRE31 `RWA` (all 6 classes) | `12.5 * K * EAD` | **`1.07e-15`** |

---

## Binary Hardening & Deterministic Exit Codes

- **Binary Footprint:** `16,752 B` (`4,960 B` machine code across `1,240` AArch64 insns + `2,208 B` 16-byte splatted `__const` pool; SHA-256 `ac6ecf6faea0ec5d966e2b5f9efd8b38618183b88712d524418865515bee072c`).
- **Zero External Symbol Imports:** `nm -u dist/irb_arm64` exits `0` with empty output; valid ad-hoc `codesign -vvv`; `otool -tvj` verified `266` NEON `.2d` + `124` NEON `.16b` ops, `0` `x18` touches, `0` invalid/UDF instructions, `0` unintended `sp`/`xzr` misuse.
- **Disjoint Register-Tier Allocation (zero vector spills):** `v0..v7` (`vec_exp`/`vec_log`), `v8..v13` (`vec_erfc_pos`), `v14..v15` (`vec_phi`), `v16..v21` (`vec_phi_inv`), `v22..v31` (CRE31 exposure loop & accumulators).
- **Deterministic Exit Codes (tested identically on `irb_arm64`, `irb_c_simd`, `irb_c`):**
  - `0`: Success
  - `1`: Bad CLI arguments (`argc != 3`)
  - `2`: Input file open / `fstat64` / `mmap` error
  - `3`: Input == output aliasing detected via `(st_dev, st_ino)` **before** `O_TRUNC` (direct paths and symlinks leave input intact)
  - `4`: Invalid header, unknown magic/version/flags, bad confidence/floor, overflow, or file size mismatch
  - `5`: Non-finite input (`NaN`, `+Inf`, `-Inf` rejected via exponent mask `0x7FF`)
  - `6`: Domain violation (`PD ∉ (0,1)`, `LGD ∉ [0,1]`, `EAD < 0`, `M ∉ [1,5]`, `S < 0`, `SA_RW < 0`, `asset_class > 5`, invalid shocks)
  - `7`: Output file open / `ftruncate` / `mmap` error

---

## Quick Start & Local Verification

```bash
# Run all 6 hardened gates (manifest SHA-256 verify, compile, binary audit,
# C baselines, 50-digit mpmath audit, exit-code/domain/HSBC tests, hygiene):
bash scripts/verify.sh

# Re-run interleaved benchmarks and regenerate dark-mode charts:
python3 benchmarks/run_benchmarks.py
python3 scripts/make_charts.py

# Verify immutable primary data manifest (read-only default; fails closed):
python3 scripts/fetch_data.py --verify
```

---

## Scope, Limitations & Where We Lose

1. **Regulatory Scope & 2026 US Capital Rule Divergence:** This engine implements **BCBS CRE31 (Basel III Final Reforms)** for international, EU (CRR3), and UK (PRA Basel 3.1) banking supervision. Following the **2026-12-10** US Fed/OCC/FDIC final capital rule (effective 2028-01-01), US large banks will no longer use internal IRB models for credit risk; do **not** apply these formulas to post-2028 US regulatory capital reporting.
2. **Pillar 3 Band-Average vs Loan-Level Gap (Jensen's Inequality):** Public Pillar 3 CR6 disclosures report exposure-weighted band averages rather than loan-level tapes. Because the ASRF capital function is strongly nonlinear in `(PD, LGD, M)`, reconciling against CR6 band averages cannot reproduce a bank's loan-level RWA sum identically, nor does CR6 disclose confidential Post-Model Adjustments (PMAs), collateral haircuts, or defaulted-asset best-estimate expected loss (`EL_BE`).
3. **Not a Certified Regulatory Reporting System:** `irb-silicon` is an open-source quantitative engineering and systems-performance reference. It does not implement full CRR3/CRE32 credit risk mitigation (CRM) substitution, double-default treatment, specialized lending slotting (`CR10`), purchased receivables dilution risk, or bank-specific downturn LGD calibration.
4. **Where Raw ARM64+NEON Loses to Alternatives:**
   - **Multi-core & GPU scaling:** `dist/irb_arm64` runs single-threaded (`30.83 M evals/s` on one M4 P-core). A multi-threaded C/Rust/Accelerate implementation using Grand Central Dispatch across all performance cores easily scales 4–8× higher on 10M+ exposure portfolios.
   - **Portability & maintainability:** `dist/irb_arm64` targets macOS Apple Silicon (`arm64` Darwin syscall ABI) exclusively. While it beats single-core `clang -O3` NEON-C by `1.13×` (`291.9 ms` vs `330.8 ms`) in half the binary size (`16.7 KB` vs `33.8 KB`), standard C (`baselines/c/irb_c.c` with `#if defined(__aarch64__)` guard) or Rust is vastly preferable when cross-platform Linux/x86-64 portability, compiler sanitizers, and large team maintenance matter more than zero-dependency raw Mach-O minimalism.

---

## License

MIT License — see [LICENSE](LICENSE).
