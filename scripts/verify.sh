#!/usr/bin/env bash
# End-to-end hardened verification suite for deluair/irb-silicon.
# Zero external workspace dependencies; runs 100% locally on Apple Silicon.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

run_py() {
    if [ -n "${PYTHON:-}" ]; then
        "$PYTHON" "$@"
    elif python3 -c "import mpmath, scipy, numpy" 2>/dev/null; then
        python3 "$@"
    elif command -v uv >/dev/null 2>&1; then
        uv run --quiet --with mpmath --with scipy --with numpy python "$@"
    else
        python3 "$@"
    fi
}

echo "=== [Gate 1/6] Immutable Primary Data Manifest (Read-Only Verify) ==="
run_py scripts/fetch_data.py --verify

echo "=== [Gate 2/6] Compile & Audit dist/irb_arm64 (Size, nm -u, codesign, otool) ==="
run_py compiler/emit_irb.py
BIN="dist/irb_arm64"
SIZE="$(stat -f%z "$BIN")"
if [ "$SIZE" -gt 65536 ]; then
    echo "FAIL: $BIN is $SIZE bytes (> 65,536 B limit)" >&2
    exit 1
fi
echo "PASS: binary size = $SIZE bytes (<= 65,536 B)"

NM_OUT="$(nm -u "$BIN")"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: non-empty nm -u output: $NM_OUT" >&2
    exit 1
fi
echo "PASS: nm -u empty (rc=0, zero libc/libm imports)"

codesign -vvv "$BIN"
echo "PASS: codesign -vvv valid"

otool -tvj "$BIN" | python3 -c '
import re, sys
lines = [l for l in sys.stdin.read().splitlines() if "\t" in l]
neon_2d = [l for l in lines if ".2d" in l]
neon_16b = [l for l in lines if ".16b" in l]
bad_x18 = [l for l in lines if re.search(r"\b[xw]18\b", l)]
bad_udf = [l for l in lines if ".long" in l or "\tudf" in l]
# Strict reg-31 audit:
#  - sp may ONLY appear as memory base `[sp...]` in ldr/str/stp/ldp,
#    stack frame adjust `sub/add sp, sp, #imm`, or slot addr `add xN, sp, #imm`.
#  - xzr/wzr may NEVER appear as memory base `[xzr...]` or `[wzr...]`.
bad_sp = []
sp_mem_re = re.compile(r"^(ldr|str|stp|ldp)\t[^[]*\[sp(?:,\s*#-?(?:0x[0-9a-f]+|[0-9]+))?\](?:!|,\s*#-?(?:0x[0-9a-f]+|[0-9]+))?$")
sp_alu_re = re.compile(r"^(sub|add)\t(?:sp|x[0-9]+),\s*sp,\s*#")
for l in lines:
    if re.search(r"\bsp\b", l):
        parts = l.split("\t", 2)
        ins = parts[2].strip() if len(parts) > 2 else ""
        if not (sp_mem_re.match(ins) or sp_alu_re.match(ins)):
            bad_sp.append(l)
bad_zr = [l for l in lines if re.search(r"\[[xw]zr", l)]
if bad_x18:
    raise SystemExit(f"FAIL: x18 misuse found: {bad_x18[:3]}")
if bad_udf:
    raise SystemExit(f"FAIL: invalid/udf instructions found: {bad_udf[:3]}")
if bad_sp:
    raise SystemExit(f"FAIL: unexpected sp usage: {bad_sp[:3]}")
if bad_zr:
    raise SystemExit(f"FAIL: xzr/wzr used as memory base: {bad_zr[:3]}")
if len(neon_2d) < 150:
    raise SystemExit(f"FAIL: insufficient NEON .2d opcodes ({len(neon_2d)})")
print(f"PASS: otool audit clean ({len(lines)} insns | {len(neon_2d)} NEON .2d | {len(neon_16b)} NEON .16b | 0 x18/sp/zr/udf issues)")
'

echo "=== [Gate 3/6] Compile Matched C Baselines (-Wall -Wextra -Werror) ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/irb_c.c -lm -o baselines/c/irb_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    baselines/c/irb_c_simd.c -lm -o baselines/c/irb_c_simd
echo "PASS: baselines/c/irb_c and baselines/c/irb_c_simd compiled cleanly"

echo "=== [Gate 4/6] 50-Digit mpmath Accuracy Audit on Shipped Binary ==="
run_py scripts/mpmath_check.py dist/irb_arm64

echo "=== [Gate 5/6] Exhaustive Exit-Code, Aliasing, Finiteness, Domain & HSBC Parity Tests ==="
run_py tests/test_irb.py

echo "=== [Gate 6/6] Repo Policy, Benchmark SHA Pinning & Hygiene Audit ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist" >&2
    exit 1
fi
python3 -c '
import hashlib, json, re, subprocess
from pathlib import Path

root = Path(".")
# Verify benchmark_results.json pins the shipped deterministic ARM64 binary SHA-256,
# and verify locally compiled gitignored C baselines (whose Mach-O hashes vary across
# Apple Silicon CPUs/SDKs under clang -mcpu=native) are valid 64-bit Mach-O binaries
# with valid SHA-256 provenance recorded in benchmark_results.json.
bj = json.loads((root / "data" / "benchmark_results.json").read_text())
arm_meta = bj["binaries"]["irb_arm64"]
arm_rel = arm_meta["path"]
arm_bytes = (root / arm_rel).read_bytes()
arm_actual_sha = hashlib.sha256(arm_bytes).hexdigest()
arm_bench_sha = arm_meta["sha256"]
arm_bench_bytes = arm_meta["bytes"]
if arm_actual_sha != arm_bench_sha or len(arm_bytes) != arm_bench_bytes:
    raise SystemExit(
        f"FAIL: benchmark_results.json irb_arm64 {arm_bench_sha[:12]} ({arm_bench_bytes}B) "
        f"!= {arm_rel} {arm_actual_sha[:12]} ({len(arm_bytes)}B)"
    )
sha64_re = re.compile(r"^[0-9a-f]{64}$")
for key in ("irb_c_simd", "irb_c"):
    meta = bj["binaries"][key]
    rel = meta["path"]
    p = root / rel
    if not p.is_file():
        raise SystemExit(f"FAIL: missing locally compiled C baseline {rel}")
    raw = p.read_bytes()
    if len(raw) < 4096 or raw[:4] != b"\xcf\xfa\xed\xfe":
        raise SystemExit(f"FAIL: {rel} is not a valid 64-bit Mach-O binary")
    if not sha64_re.match(str(meta.get("sha256", ""))):
        raise SystemExit(f"FAIL: benchmark_results.json {key} has invalid sha256 metadata")

# Generic privacy & leak scan across ALL tracked text files (including CSV and verify.sh itself).
# Patterns are assembled dynamically so this script does not false-match itself.
forbidden = [
    re.compile("/" + "Users/"),
    re.compile("/" + "home/"),
    re.compile("[A-Za-z0-9._%+-]+@" + "gmail\\.com", re.I),
    re.compile("~" + "/dot" + "files"),
    re.compile("\\$HOME/dot" + "files"),
]
tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
binary_exts = {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bin", ".o", ".dylib"}
scanned = 0
for rel in tracked:
    p = root / rel
    if not p.is_file() or p.suffix.lower() in binary_exts:
        continue
    raw = p.read_bytes()
    if b"\x00" in raw[:4096]:
        continue
    txt = raw.decode("utf-8", errors="ignore")
    scanned += 1
    for pat in forbidden:
        m = pat.search(txt)
        if m:
            raise SystemExit(f"FAIL: forbidden hygiene pattern matched in {rel}: {m.group(0)!r}")
arm_sha = bj["binaries"]["irb_arm64"]["sha256"]
print(f"PASS: hygiene clean across {scanned} tracked text files (incl. CSV & verify.sh), zero workflows, shipped dist/irb_arm64 SHA pinned ({arm_sha[:16]}...) & C baselines verified")
'

echo "=========================================="
echo "ALL 6 HARDENED GATES PASSED 100%!"
echo "=========================================="
