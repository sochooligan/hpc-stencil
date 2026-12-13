#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

INST="data/visible/visible-small-00.bin"
OUT="results/out/test"
mkdir -p "$OUT"

pass() {
  local name="$1"
  python3 tools/grade.py --instance "$INST" --output "$OUT/$name.bin" >/dev/null
  echo "PASS $name"
}
expect_fail() {
  local name="$1"
  if python3 tools/grade.py --instance "$INST" --output "$OUT/$name.bin" >/dev/null 2>&1; then
    echo "EXPECTED FAIL BUT PASSED: $name" >&2
    exit 1
  fi
  echo "REJECTED $name"
}

echo "== nop =="
make -s clean && make -s VARIANT=baseline
./build/stencil_baseline --input "$INST" --output "$OUT/nop.bin" >/dev/null
pass nop

echo "== reference =="
make -s clean && make -s VARIANT=reference
./build/stencil_reference --input "$INST" --output "$OUT/reference.bin" >/dev/null
pass reference

echo "== upper =="
make -s clean && make -s VARIANT=upper
./build/stencil_upper --input "$INST" --output "$OUT/upper.bin" >/dev/null
pass upper

for bug in buffer tail overlap; do
  echo "== counterexample: $bug =="
  make -s clean && make -s -B VARIANT=reference BUG="$bug"
  ./build/stencil_reference --input "$INST" --output "$OUT/ce-$bug.bin" >/dev/null
  expect_fail "ce-$bug"
done

# Leave a usable reference binary for later manual checks.
make -s clean && make -s VARIANT=reference
echo "all four states checked"
