#!/usr/bin/env python3
"""Generate deterministic .bin instances for the stencil prototype.

The generator is intentionally kept out of the Agent image: only the produced
visible .bin files are visible to the candidate. Train/eval generation belongs
to the verifier side.
"""
import argparse
import csv
import hashlib
import hmac
import json
import os
import struct
from pathlib import Path

import numpy as np

MAGIC = b"HSTENCIL"
HEADER = struct.Struct("<8sIIIIIfII")

TIERS = {
    "small": (260, 160),
    "medium": (340, 210),
    "large": (420, 260),
}
EVAL_TIERS = {
    "small": (325, 200),    # +25% N and T versus visible/train
    "medium": (425, 263),   # +25% N and T
    "large": (525, 325),    # +25% N and T
}
COUNTS = {
    "visible": {"small": 7, "medium": 7, "large": 6},
    "train": {"small": 10, "medium": 10, "large": 10},
    "eval": {"small": 10, "medium": 10, "large": 10},
}


def derive_seed(secret: str, split: str, tier: str, index: int) -> int:
    msg = f"{split}:{tier}:{index}".encode()
    digest = hmac.new(secret.encode(), msg, hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def make_power(n: int, kind: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx = (n - 1) * 0.5
    if kind == 0:
        p = np.full((n, n), 0.0015, dtype=np.float32)
    elif kind == 1:
        p = 0.02 * np.exp(-((xx - cx) ** 2 + (yy - cx) ** 2) /
                          (2.0 * (0.08 * n) ** 2)).astype(np.float32)
    elif kind == 2:
        p = np.zeros((n, n), dtype=np.float32)
        for fx, fy in ((0.25, 0.25), (0.75, 0.30), (0.40, 0.80)):
            p += 0.018 * np.exp(-((xx - fx * n) ** 2 + (yy - fy * n) ** 2) /
                                (2.0 * (0.045 * n) ** 2)).astype(np.float32)
    else:
        p = (0.004 * rng.standard_normal((n, n))).astype(np.float32)
    return p.astype(np.float32)


def make_instance(secret: str, split: str, tier: str, index: int,
                  bc: int, power_type: int) -> tuple[bytes, dict]:
    n, t = (EVAL_TIERS if split == "eval" else TIERS)[tier]
    seed = derive_seed(secret, split, tier, index)
    rng = np.random.default_rng(seed)

    # Smooth-ish initial field in [0, 1]. Edges are part of the initial state;
    # the boundary stage decides whether they stay fixed, copy inward, or wrap.
    base = rng.random((n, n), dtype=np.float32) * 0.5 + 0.25
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    base += 0.15 * np.sin(2.0 * np.pi * xx / max(n - 1, 1)) * \
        np.cos(2.0 * np.pi * yy / max(n - 1, 1))
    init = base.astype(np.float32)

    if bc == 0:
        init[0, :] = 1.0
        init[-1, :] = 0.5
        init[:, 0] = 0.75
        init[:, -1] = 0.25

    power = make_power(n, power_type, rng)
    header = HEADER.pack(MAGIC, 1, n, t, bc, power_type, 0.15, 0, 0)
    payload = header + init.tobytes(order="C") + power.tobytes(order="C")
    meta = {
        "split": split,
        "tier": tier,
        "index": index,
        "n": n,
        "t": t,
        "bc": bc,
        "power_type": power_type,
        "alpha": 0.15,
        "seed": seed,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return payload, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--secret", default=os.environ.get(
        "STENCIL_SECRET", "local-prototype-secret"))
    ap.add_argument("--splits", nargs="*", default=["visible", "train", "eval"])
    args = ap.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split in args.splits:
        for tier in ("small", "medium", "large"):
            for index in range(COUNTS[split][tier]):
                bc = (index + (0 if split != "eval" else 1)) % 3
                power_type = (index + (1 if tier == "medium" else 0)) % 4
                payload, meta = make_instance(args.secret, split, tier, index,
                                              bc, power_type)
                rel = Path(split) / f"{split}-{tier}-{index:02d}.bin"
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                meta["path"] = str(rel)
                manifest.append(meta)
                print(f"wrote {rel} n={meta['n']} t={meta['t']} "
                      f"bc={bc} power={power_type} sha={meta['sha256'][:12]}")

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    with (root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # Pairwise uniqueness check, including instances that differ only in T.
    hashes = [m["sha256"] for m in manifest]
    assert len(hashes) == len(set(hashes)), "duplicate instance payloads"
    print(f"{len(manifest)} instances, {len(set(hashes))} unique SHA-256")


if __name__ == "__main__":
    main()
