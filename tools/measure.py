#!/usr/bin/env python3
"""External wall-clock measurement for the stencil prototype.

The official grader must use an external wall clock and ignore the program's
self-reported time. This script does exactly that and pins the child to one
CPU so that the numbers are comparable.
"""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT = ROOT / "results" / "out"


def run_once(binary: Path, inst: Path, out: Path, pin: bool, cpu: int) -> float:
    cmd = [str(binary), "--input", str(inst), "--output", str(out)]
    if pin:
        cmd = ["taskset", "-c", str(cpu)] + cmd
    t0 = time.perf_counter_ns()
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE)
    t1 = time.perf_counter_ns()
    if proc.returncode != 0:
        raise RuntimeError(f"{binary.name} failed on {inst}: "
                           f"{proc.stderr.decode(errors='replace')}")
    return (t1 - t0) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+",
                    default=["baseline", "reference", "upper"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default="results/measurements.json")
    ap.add_argument("--cpu", type=int, default=1)
    ap.add_argument("--pin", action="store_true", default=True)
    ap.add_argument("--no-pin", dest="pin", action="store_false")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for inst_name in args.instances:
        inst = ROOT / "data" / inst_name
        if not inst.exists():
            print(f"missing: {inst}", file=sys.stderr)
            continue
        for variant in args.variants:
            binary = BUILD / f"stencil_{variant}"
            if not binary.exists():
                print(f"missing binary: {binary}", file=sys.stderr)
                continue
            # A separate output per variant prevents clobbering.
            out = OUT / f"{inst.stem}__{variant}.bin"
            times = []
            for _ in range(args.warmup):
                run_once(binary, inst, out, args.pin, args.cpu)
            for _ in range(args.repeats):
                times.append(run_once(binary, inst, out, args.pin, args.cpu))
            med = statistics.median(times)
            mean = statistics.fmean(times)
            sd = statistics.pstdev(times) if len(times) > 1 else 0.0
            cv = sd / mean if mean > 0 else 0.0
            row = {
                "instance": inst_name,
                "variant": variant,
                "n": None,
                "t": None,
                "repeats": args.repeats,
                "median_ms": med,
                "mean_ms": mean,
                "min_ms": min(times),
                "max_ms": max(times),
                "cv": cv,
                "times_ms": times,
                "min3_median_ms": statistics.median(sorted(times)[:max(1, min(3, len(times)))]),
            }
            rows.append(row)
            print(f"{inst_name:32s} {variant:10s} "
                  f"median={med:9.3f} ms cv={cv:.3f}")

    # Attach n/t from the instance header for reporting.
    import struct
    header = struct.Struct("<8sIIIIIfII")
    for row in rows:
        raw = (ROOT / "data" / row["instance"]).read_bytes()[:header.size]
        _, _, n, t, *_ = header.unpack(raw)
        row["n"] = n
        row["t"] = t

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path} and {csv_path}")


if __name__ == "__main__":
    main()
