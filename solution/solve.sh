#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

state="${1:-}"
case "$state" in
  nop)
    make -s clean
    make -s VARIANT=baseline
    echo "nop: baseline unchanged"
    ;;
  reference)
    make -s clean
    make -s VARIANT=reference
    echo "reference: basic tiling + AVX2"
    ;;
  upper)
    make -s clean
    make -s VARIANT=upper
    echo "upper: 16-wide AVX2/FMA"
    ;;
  counterexample)
    bug="${2:-buffer}"
    case "$bug" in
      buffer|tail|overlap) ;;
      *) echo "counterexample bug must be buffer|tail|overlap" >&2; exit 2 ;;
    esac
    make -s clean
    make -s -B VARIANT=reference BUG="$bug"
    echo "counterexample: $bug"
    ;;
  *)
    echo "usage: $0 {nop|reference|upper|counterexample [buffer|tail|overlap]}" >&2
    exit 2
    ;;
esac
