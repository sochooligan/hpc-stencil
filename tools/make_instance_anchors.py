#!/usr/bin/env python3
"""Build instance-level train anchors for the endpoint calibration check.

This is a calibration diagnostic: with R_i and U_i equal to the measured
reference/upper speedups of the same train instance, the mapping endpoints are
exactly 0.6 and 1.0. It does not replace the tier-level anchors used for eval.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = json.loads((ROOT / "results" / "train30_final.json").read_text())
    by = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["variant"]] = r
    tier_anchors = json.loads((ROOT / "tests" / "anchors.json").read_text())
    instances = {}
    for name, d in sorted(by.items()):
        base = d["baseline"]
        b = base["median_ms"]
        instances[Path(name).stem] = {
            "tier": "small" if "-small-" in name else
                    "medium" if "-medium-" in name else "large",
            "n": base["n"],
            "t": base["t"],
            "S_ref": round(b / d["reference"]["median_ms"], 6),
            "S_upper": round(b / d["upper"]["median_ms"], 6),
        }
    out = {
        "schema_version": "1.0",
        "artifact_status": "local-prototype-endpoint-check",
        "anchor_granularity": "instance",
        "calibration_split": "train",
        "validation_split": "eval",
        "frozen": False,
        "frozen_at": None,
        "tiers": tier_anchors["tiers"],
        "instance_anchors": instances,
    }
    path = ROOT / "tests" / "anchors_instance.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path} ({len(instances)} instances)")


if __name__ == "__main__":
    main()
