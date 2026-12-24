#!/usr/bin/env python3
"""
Download, extract, and cryptographically verify HSBC Holdings plc Pillar 3
CR6 (IRB credit risk exposures by portfolio and PD range) primary data.

Default mode (`--verify` or no flags): STRICT READ-ONLY verification against
`data/manifest.json`. Fails closed (exit != 0) if the manifest is missing,
empty, malformed, or any raw/derived file hash does not match.

Primary source:
  HSBC Holdings plc Pillar 3 Disclosures at 31 December 2025 (published 2026-02-25)
  https://www.hsbc.com/-/files/hsbc/investors/hsbc-results/2025/annual/pdfs/hsbc-holdings-plc/260225-pillar-3-disclosures-at-31-december-2025.pdf
  (Contains both 31 Dec 2025 and comparative 31 Dec 2024 UK CR6 tables, pages 54-62.)
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_PDF = RAW_DIR / "hsbc_pillar3_2025.pdf"
OUT_CSV = ROOT / "data" / "hsbc_cr6.csv"
MANIFEST = ROOT / "data" / "manifest.json"

SOURCE_URL = (
    "https://www.hsbc.com/-/files/hsbc/investors/hsbc-results/2025/annual/"
    "pdfs/hsbc-holdings-plc/260225-pillar-3-disclosures-at-31-december-2025.pdf"
)

# (1-indexed PDF page, portfolio label, CRE31 asset_class_id, assumed SME sales EURm, illustrative SA risk weight benchmark)
# NOTE: sme_sales_eur_m and sa_rw_benchmark are modeling assumptions stored alongside extracted CR6 fields.
PORTFOLIO_PAGES = [
    (57, "AIRB_Corporate_Other", 0, 50.0, 1.00),
    (56, "AIRB_Corporate_SME", 1, 25.0, 0.85),
    (54, "AIRB_Institutions", 2, 50.0, 0.40),
    (59, "AIRB_Retail_Mortgage_NonSME", 3, 50.0, 0.35),
    (60, "AIRB_Retail_QRRE", 4, 50.0, 0.75),
    (62, "AIRB_Retail_Other_NonSME", 5, 50.0, 0.75),
]

# Required inventory that MUST exist and match in data/manifest.json (fail closed if any omitted)
REQUIRED_MANIFEST_FILES = (
    "data/raw/hsbc_pillar3_2025.pdf",
    "data/hsbc_cr6.csv",
)

# Non-overlapping leaf PD bands in UK/EU CR6 tables (excludes parent rollups:
# 0.00 to <0.15, 0.75 to <2.50, 2.50 to <10.00, 10.00 to <100.00)
LEAF_BANDS = [
    "0.00 to <0.10",
    "0.10 to <0.15",
    "0.15 to <0.25",
    "0.25 to <0.50",
    "0.50 to <0.75",
    "0.75 to <1.75",
    "1.75 to <2.5",
    "2.5 to <5",
    "5 to <10",
    "10 to <20",
    "20 to <30",
    "30.00 to <100.00",
    "100.00 (Default)",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_num(tok: str) -> float:
    tok = tok.strip().replace(",", "")
    if tok in ("—", "-", "–", ""):
        return 0.0
    return float(tok)


def download_pdf() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        SOURCE_URL,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF-"):
        raise RuntimeError("Downloaded payload is not a valid PDF")
    RAW_PDF.write_bytes(data)
    print(f"Downloaded {RAW_PDF} ({len(data):,} bytes)")


def extract_cr6() -> list[dict]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required for --extract") from exc

    if not RAW_PDF.exists():
        raise FileNotFoundError(f"Missing raw PDF: {RAW_PDF}")

    rows: list[dict] = []
    with pdfplumber.open(str(RAW_PDF)) as pdf:
        for page_1idx, portfolio, cls_id, sme_s, sa_rw in PORTFOLIO_PAGES:
            txt = pdf.pages[page_1idx - 1].extract_text(layout=True) or ""
            lines = [l.strip() for l in txt.splitlines() if l.strip()]

            # Each CR6 page has two blocks: first 31 Dec 2025, then 31 Dec 2024
            block_idx = 0
            report_dates = ["2025-12-31", "2024-12-31"]
            for line in lines:
                if line.startswith("31 Dec 2025"):
                    block_idx = 1
                    continue
                if line.startswith("31 Dec 2024"):
                    block_idx = 2
                    continue
                if block_idx >= len(report_dates):
                    continue

                # Strip leading en-dash sub-band marker
                cleaned = re.sub(r"^[–-]\s+", "", line)
                matched_band = None
                rest = None
                for band in LEAF_BANDS:
                    if cleaned.startswith(band + " "):
                        matched_band = band
                        rest = cleaned[len(band):].strip()
                        break
                if matched_band is None:
                    continue

                toks = rest.split()
                if len(toks) < 12:
                    raise RuntimeError(
                        f"Unexpected token count ({len(toks)}) on page {page_1idx}: {line}"
                    )
                on_bs = parse_num(toks[0])
                off_bs = parse_num(toks[1])
                ccf_pct = parse_num(toks[2])
                ead_bn = parse_num(toks[3])
                pd_pct = parse_num(toks[4])
                obligors = round(parse_num(toks[5]))
                lgd_pct = parse_num(toks[6])
                mat_yr = parse_num(toks[7])  # 0.0 ("—") for retail
                rwa_bn = parse_num(toks[8])
                rwa_density_pct = parse_num(toks[9])
                el_bn = parse_num(toks[10])
                prov_bn = parse_num(toks[11])

                is_default = 1 if matched_band == "100.00 (Default)" else 0
                # For wholesale bands where reported maturity is <1y or missing,
                # record both reported_m and CRE31 clamped m in [1, 5]
                eff_m = 2.5 if cls_id >= 3 else (
                    max(1.0, min(5.0, mat_yr)) if mat_yr > 0.0 else 2.5
                )

                rows.append({
                    "report_date": report_dates[block_idx],
                    "pdf_page": page_1idx,
                    "portfolio": portfolio,
                    "asset_class": cls_id,
                    "pd_band": matched_band,
                    "is_default": is_default,
                    "on_bs_bn": on_bs,
                    "off_bs_bn": off_bs,
                    "ccf_pct": ccf_pct,
                    "ead_bn": ead_bn,
                    "pd_pct": pd_pct,
                    "obligors": obligors,
                    "lgd_pct": lgd_pct,
                    "maturity_reported_yr": mat_yr,
                    "maturity_cre31_yr": eff_m,
                    "sme_sales_eur_m": sme_s,
                    "sa_rw_benchmark": sa_rw,
                    "reported_rwa_bn": rwa_bn,
                    "reported_rwa_density_pct": rwa_density_pct,
                    "reported_el_bn": el_bn,
                    "reported_provisions_bn": prov_bn,
                })

    if not rows:
        raise RuntimeError("Parsed zero rows from HSBC Pillar 3 PDF")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"Extracted {len(rows)} leaf PD-band rows -> {OUT_CSV}")
    return rows


def write_manifest() -> None:
    files = {}
    for rel in REQUIRED_MANIFEST_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Cannot pin missing file: {p}")
        files[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    manifest = {
        "schema_version": 1,
        "source": {
            "issuer": "HSBC Holdings plc",
            "document": "Pillar 3 Disclosures at 31 December 2025 (Table 44: UK CR6)",
            "published_date": "2026-02-25",
            "url": SOURCE_URL,
            "regulatory_basis": (
                "UK PRA Rulebook / CRR II (1.06x IRB scaling factor active at 31 Dec 2025; "
                "reconciled against BCBS CRE31 Basel III Final Reforms 1.00x and CRR II 1.06x)"
            ),
        },
        "files": files,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote immutable manifest -> {MANIFEST}")


def verify_manifest() -> int:
    if not MANIFEST.exists():
        print(f"FAIL: missing manifest {MANIFEST}", file=sys.stderr)
        return 1
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"FAIL: invalid JSON in {MANIFEST}: {exc}", file=sys.stderr)
        return 1

    files = data.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest 'files' mapping is empty or invalid", file=sys.stderr)
        return 1

    missing_req = [rel for rel in REQUIRED_MANIFEST_FILES if rel not in files]
    if missing_req:
        print(
            f"FAIL: manifest is missing required pinned file(s): {', '.join(missing_req)}",
            file=sys.stderr,
        )
        return 1

    for rel, meta in files.items():
        if not isinstance(meta, dict):
            print(f"FAIL: invalid metadata object for {rel}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        actual_hash = sha256_file(p)
        actual_size = p.stat().st_size
        expected_hash = meta.get("sha256")
        expected_size = meta.get("bytes")
        if actual_hash != expected_hash or actual_size != expected_size:
            print(
                f"FAIL: mismatch on {rel}: got sha256={actual_hash} ({actual_size}B), "
                f"expected sha256={expected_hash} ({expected_size}B)",
                file=sys.stderr,
            )
            return 1
        print(f"VERIFIED: {rel} ({actual_size:,} B, sha256={actual_hash[:16]}...)")

    print(f"PASS: all {len(files)} required manifest files verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="HSBC Pillar 3 CR6 data manager")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only SHA-256 verification against data/manifest.json (default)",
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download HSBC 2025 Pillar 3 PDF and extract CR6 CSV (verifies existing manifest unless --update-manifest is set)",
    )
    mode.add_argument(
        "--extract",
        action="store_true",
        help="Extract CR6 CSV from existing raw PDF (verifies existing manifest unless --update-manifest is set)",
    )
    ap.add_argument(
        "--update-manifest",
        action="store_true",
        help="Explicitly rewrite data/manifest.json hashes (only allowed with --download or --extract)",
    )
    args = ap.parse_args()

    if args.update_manifest and not (args.download or args.extract):
        ap.error("--update-manifest requires --download or --extract (cannot combine with --verify)")

    if args.download:
        download_pdf()
        extract_cr6()
        if args.update_manifest:
            write_manifest()
        return verify_manifest()
    if args.extract:
        extract_cr6()
        if args.update_manifest:
            write_manifest()
        return verify_manifest()
    return verify_manifest()


if __name__ == "__main__":
    sys.exit(main())
