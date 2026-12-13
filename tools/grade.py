#!/usr/bin/env python3
"""Correctness checker for the stencil prototype.

The reference is an independent float64 implementation. The candidate output is
float32. Two limits are enforced: maximum pointwise relative error and global
relative L2 error. Tolerance grows with sqrt(T), with an absolute floor for
small T.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<8sIIIIIfII")
MAGIC = b"HSTENCIL"


def read_instance(path: Path):
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError("short header")
    magic, version, n, t, bc, power_type, alpha, r0, r1 = HEADER.unpack_from(raw)
    if magic != MAGIC or version != 1:
        raise ValueError("bad magic/version")
    cells = n * n
    expect = HEADER.size + cells * 4 * 2
    if len(raw) != expect:
        raise ValueError(f"bad length: {len(raw)} != {expect}")
    off = HEADER.size
    init = np.frombuffer(raw, dtype="<f4", count=cells, offset=off).reshape(n, n)
    power = np.frombuffer(raw, dtype="<f4", count=cells,
                          offset=off + cells * 4).reshape(n, n)
    return {
        "n": n, "t": t, "bc": bc, "power_type": power_type,
        "alpha": alpha, "init": init.astype(np.float64),
        "power": power.astype(np.float64),
    }


def reference(inst) -> np.ndarray:
    n, t, bc = inst["n"], inst["t"], inst["bc"]
    alpha, power = inst["alpha"], inst["power"]
    cur = inst["init"].copy()
    nxt = np.empty_like(cur)
    for _ in range(t):
        if bc == 2:
            nxt = (cur + alpha * (np.roll(cur, 1, 0) + np.roll(cur, -1, 0)
                                  + np.roll(cur, 1, 1) + np.roll(cur, -1, 1)
                                  - 4.0 * cur) + power)
        else:
            nxt[:, :] = cur
            nxt[1:-1, 1:-1] = (
                cur[1:-1, 1:-1]
                + alpha * (cur[:-2, 1:-1] + cur[2:, 1:-1]
                           + cur[1:-1, :-2] + cur[1:-1, 2:]
                           - 4.0 * cur[1:-1, 1:-1])
                + power[1:-1, 1:-1]
            )
            if bc == 0:
                # Dirichlet: edges keep the current value (nxt already copied).
                pass
            else:
                # Neumann: edges copy the adjacent updated interior.
                nxt[0, 1:-1] = nxt[1, 1:-1]
                nxt[-1, 1:-1] = nxt[-2, 1:-1]
                nxt[1:-1, 0] = nxt[1:-1, 1]
                nxt[1:-1, -1] = nxt[1:-1, -2]
                nxt[0, 0] = nxt[1, 1]
                nxt[0, -1] = nxt[1, -2]
                nxt[-1, 0] = nxt[-2, 1]
                nxt[-1, -1] = nxt[-2, -2]
        cur, nxt = nxt, cur
    return cur


def metrics(candidate: np.ndarray, ref: np.ndarray):
    diff = np.abs(candidate - ref)
    point = float(np.max(diff / (np.abs(ref) + 1e-8)))
    l2 = float(np.linalg.norm(diff) /
               (np.linalg.norm(ref) + 1e-12))
    return point, l2


def tolerance(t: int, c_point: float, c_l2: float, floor: float):
    scale = math.sqrt(max(t, 1))
    return max(floor, c_point * scale), max(floor, c_l2 * scale)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--c-point", type=float, default=2e-6)
    ap.add_argument("--c-l2", type=float, default=1e-6)
    ap.add_argument("--floor", type=float, default=1e-5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    inst = read_instance(Path(args.instance))
    raw = Path(args.output).read_bytes()
    cells = inst["n"] ** 2
    if len(raw) != cells * 4:
        print(json.dumps({"pass": False, "reason": "bad output length"}))
        raise SystemExit(1)
    cand = np.frombuffer(raw, dtype="<f4").reshape(inst["n"], inst["n"])
    cand = cand.astype(np.float64)
    ref = reference(inst)
    point, l2 = metrics(cand, ref)
    tol_p, tol_l2 = tolerance(inst["t"], args.c_point, args.c_l2, args.floor)
    ok = point <= tol_p and l2 <= tol_l2
    result = {
        "pass": bool(ok),
        "n": inst["n"], "t": inst["t"], "bc": inst["bc"],
        "point_rel": point, "l2_rel": l2,
        "tol_point": tol_p, "tol_l2": tol_l2,
    }
    if args.json:
        print(json.dumps(result))
    else:
        print(f"{'PASS' if ok else 'FAIL'} n={inst['n']} t={inst['t']} "
              f"bc={inst['bc']} point={point:.3e}/{tol_p:.3e} "
              f"l2={l2:.3e}/{tol_l2:.3e}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
