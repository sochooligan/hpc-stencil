#!/usr/bin/env python3
"""Build a local, non-frozen anchors.json from measurement JSON.

Official anchors must be produced on the frozen verifier host. This script is
deliberately explicit about being a local prototype artifact.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "results" / "train30_final.json"
EVAL = ROOT / "results" / "eval30_final.json"
OUT = ROOT / "tests" / "anchors.json"

TIERS = ("small", "medium", "large")


def group(path):
    rows = json.loads(path.read_text())
    by = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["variant"]] = r
    return by


def main():
    train = group(TRAIN)
    ev = group(EVAL)
    tiers = []
    for tier in TIERS:
        instances = []
        srefs = []
        sups = []
        for name, d in sorted(train.items()):
            if f"-{tier}-" not in name:
                continue
            b = d["baseline"]
            r = d["reference"]
            u = d["upper"]
            sref = b["median_ms"] / r["median_ms"]
            sup = b["median_ms"] / u["median_ms"]
            srefs.append(sref)
            sups.append(sup)
            instances.append({
                "id": Path(name).stem,
                "n": b["n"], "t": b["t"],
                "S_nop": 1.0,
                "S_ref": round(sref, 4),
                "S_upper": round(sup, 4),
                "repeats": b["repeats"],
                "baseline_median_ms": round(b["median_ms"], 3),
                "reference_median_ms": round(r["median_ms"], 3),
                "upper_median_ms": round(u["median_ms"], 3),
                "baseline_cv": round(b["cv"], 4),
                "reference_cv": round(r["cv"], 4),
                "upper_cv": round(u["cv"], 4),
            })
        sref = statistics.median(srefs)
        sup = statistics.median(sups)
        ev_sref = []
        ev_sup = []
        for name, d in sorted(ev.items()):
            if f"-{tier}-" not in name:
                continue
            b = d["baseline"]
            ev_sref.append(b["median_ms"] / d["reference"]["median_ms"])
            ev_sup.append(b["median_ms"] / d["upper"]["median_ms"])
        tiers.append({
            "id": tier,
            "S_nop": 1.0,
            "S_ref": round(sref, 4),
            "S_upper": round(sup, 4),
            "instances": instances,
            "eval_revalidation": {
                "S_ref": round(statistics.median(ev_sref), 4),
                "S_upper": round(statistics.median(ev_sup), 4),
                "S_ref_deviation_pct": round(
                    abs(statistics.median(ev_sref) - sref) / sref * 100, 2),
                "S_upper_deviation_pct": round(
                    abs(statistics.median(ev_sup) - sup) / sup * 100, 2),
            },
        })

    anchors = {
        "schema_version": "1.0",
        "artifact_status": "local-prototype-not-frozen",
        "calibration_split": "train",
        "validation_split": "eval",
        "anchor_granularity": "tier",
        "frozen": False,
        "frozen_at": None,
        "host": {
            "cpu": "Intel Core i5-4278U @ 2.60GHz (Haswell)",
            "microarch": "haswell",
            "march": "x86-64 baseline; AVX2/FMA via function target attribute",
            "cores": 2,
            "threads": 4,
            "affinity": "taskset -c 1",
        },
        "compiler": {
            "name": "g++",
            "version": "16.2.1 20261029 (Red Hat 16.2.1-3)",
            "flags": ["-O2", "-std=c++17", "-Iinclude"],
            "runtime_target": "avx2,fma",
        },
        "tiers": tiers,
        "public_solution_risk": {
            "exists": True,
            "description": "同负载存在公开发布候选解；本题不引用其代码/数据/成绩，题面与数据已差异化",
            "residual_risk": "公开模型解可能记忆命中；通过自研输入/四阶段约束/分档锚点/边界组合降低",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(anchors, indent=2) + "\n")
    print(f"wrote {OUT}")
    for t in tiers:
        print(t["id"], "S_ref", t["S_ref"], "S_upper", t["S_upper"],
              "eval_ref", t["eval_revalidation"]["S_ref"],
              "eval_upper", t["eval_revalidation"]["S_upper"])


if __name__ == "__main__":
    main()
