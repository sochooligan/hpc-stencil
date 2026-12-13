#!/usr/bin/env python3
"""Score the prototype with the frozen three-anchor log mapping."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def score(s, r, u):
    if not (r > 1.0 and u > r):
        raise ValueError("invalid anchors")
    if not math.isfinite(s) or s <= 1.0:
        return 0.0
    if s <= r:
        return 0.6 * math.log(s) / math.log(r)
    if s <= u:
        return 0.6 + 0.4 * math.log(s / r) / math.log(u / r)
    return 1.0


def main():
    anchors = json.loads((ROOT / "tests" / "anchors.json").read_text())
    tiers = {t["id"]: t for t in anchors["tiers"]}
    for split, path in (("train", ROOT / "results" / "train30_final.json"),
                        ("eval", ROOT / "results" / "eval30_final.json")):
        rows = json.loads(path.read_text())
        by = {}
        for row in rows:
            by.setdefault(row["instance"], {})[row["variant"]] = row
        print(f"\n{split}")
        all_scores = {}
        for tier, t in tiers.items():
            ref_scores = []
            up_scores = []
            for name, d in sorted(by.items()):
                if f"-{tier}-" not in name:
                    continue
                b = d["baseline"]["median_ms"]
                ref_scores.append(score(b / d["reference"]["median_ms"],
                                        t["S_ref"], t["S_upper"]))
                up_scores.append(score(b / d["upper"]["median_ms"],
                                       t["S_ref"], t["S_upper"]))
            all_scores.setdefault("reference", []).extend(ref_scores)
            all_scores.setdefault("upper", []).extend(up_scores)
            print(f"  {tier:6s} S_ref={t['S_ref']:.3f} "
                  f"S_upper={t['S_upper']:.3f} "
                  f"reference={statistics.fmean(ref_scores):.3f} "
                  f"upper={statistics.fmean(up_scores):.3f}")
        print(f"  overall reference={statistics.fmean(all_scores['reference']):.3f} "
              f"upper={statistics.fmean(all_scores['upper']):.3f}")


if __name__ == "__main__":
    main()
