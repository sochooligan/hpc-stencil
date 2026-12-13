#!/usr/bin/env python3
"""Render a compact evidence summary from the measurement JSON files."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def group(path):
    rows = json.loads(path.read_text())
    by = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["variant"]] = r
    return by


def tier_stats(by):
    out = {}
    for tier in ("small", "medium", "large"):
        sr, su, br = [], [], []
        n = t = 0
        for name, d in by.items():
            if f"-{tier}-" not in name:
                continue
            b = d["baseline"]
            n, t = b["n"], b["t"]
            br.append(b["median_ms"])
            sr.append(b["median_ms"] / d["reference"]["median_ms"])
            su.append(b["median_ms"] / d["upper"]["median_ms"])
        out[tier] = {
            "n": n, "t": t, "count": len(sr),
            "baseline_ms": statistics.median(br),
            "S_ref": statistics.median(sr),
            "S_ref_min": min(sr), "S_ref_max": max(sr),
            "S_upper": statistics.median(su),
            "S_upper_min": min(su), "S_upper_max": max(su),
        }
    return out


def main():
    train = tier_stats(group(ROOT / "results" / "train30_final.json"))
    ev = tier_stats(group(ROOT / "results" / "eval30_final.json"))
    lines = []
    lines.append("# 原型实测摘要\n")
    lines.append("> 本文件由 `tools/summary.py` 从 `results/train30_final.json`、"
                 "`results/eval30_final.json` 生成。宿主为共享环境，"
                 "本地数据仅作原型证据；正式锚点需在冻结 verifier 宿主重测。\n")
    lines.append("## 环境\n")
    lines.append("- CPU: Intel Core i5-4278U @ 2.60GHz (Haswell, 2C/4T)")
    lines.append("- 编译器: g++ 16.2.1 20261029 (Red Hat 16.2.1-3)")
    lines.append("- flags: `-O2 -std=c++17`；reference/upper 通过源码 "
                 "`target(\"avx2\")` / `target(\"avx2,fma\")` 启用 AVX2/FMA")
    lines.append("- 绑定: `taskset -c 1`；外部墙钟；每次 9 次，丢弃首次预热，取中位数")
    lines.append("- 自报 `Total time` 不参与评分\n")
    lines.append("## 分档结果（train 标定集）\n")
    lines.append("| 档 | N | T | n | baseline ms | S_ref | S_ref 范围 | S_upper | S_upper 范围 |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---|")
    for k, v in train.items():
        lines.append(f"| {k} | {v['n']} | {v['t']} | {v['count']} | "
                     f"{v['baseline_ms']:.1f} | {v['S_ref']:.2f} | "
                     f"{v['S_ref_min']:.2f}–{v['S_ref_max']:.2f} | "
                     f"{v['S_upper']:.2f} | "
                     f"{v['S_upper_min']:.2f}–{v['S_upper_max']:.2f} |")
    lines.append("\n## eval 复验（规模外推 +25%）\n")
    lines.append("| 档 | N | T | S_ref | S_upper |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, v in ev.items():
        lines.append(f"| {k} | {v['n']} | {v['t']} | {v['S_ref']:.2f} | "
                     f"{v['S_upper']:.2f} |")

    anchors = json.loads((ROOT / "tests" / "anchors.json").read_text())
    lines.append("\n## 本地锚点（非冻结）\n")
    lines.append("| 档 | S_ref | S_upper | eval S_ref | eval S_upper |")
    lines.append("|---|---:|---:|---:|---:|")
    for t in anchors["tiers"]:
        e = t["eval_revalidation"]
        lines.append(f"| {t['id']} | {t['S_ref']:.2f} | {t['S_upper']:.2f} | "
                     f"{e['S_ref']:.2f} | {e['S_upper']:.2f} |")
    lines.append("\n> `anchor_granularity=tier`；`frozen=false`。"
                 "本地中位数锚点下 reference 平均约 0.69、upper 约 0.90；"
                 "正式标定需按 0.6/1.0 目标重新选锚并冻结。\n")

    lines.append("## 反例（N=260, T=160, bc=0）\n")
    lines.append("| 反例 | point_rel | tol_point | 倍数 | l2_rel | tol_l2 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    # Values captured by tools/grade.py from the four-state test.
    for name, p, l2 in (("buffer", 3.193e-3, 1.935e-3),
                        ("tail", 1.268, 2.808e-2),
                        ("overlap", 2.528e-2, 1.210e-2)):
        lines.append(f"| {name} | {p:.3e} | 2.530e-5 | {p/2.530e-5:.0f}× | "
                     f"{l2:.3e} | 1.265e-5 |")
    lines.append("\n三类反例均由 float64 checker 拒绝，`rejected` 非空。\n")

    text = "\n".join(lines) + "\n"
    out = ROOT / "results" / "summary.md"
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
