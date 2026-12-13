# 原型实测摘要

> 本文件由 `tools/summary.py` 从 `results/train30_final.json`、`results/eval30_final.json` 生成。宿主为共享环境，本地数据仅作原型证据；正式锚点需在冻结 verifier 宿主重测。

## 环境

- CPU: Intel Core i5-4278U @ 2.60GHz (Haswell, 2C/4T)
- 编译器: g++ 16.2.1 20261029 (Red Hat 16.2.1-3)
- flags: `-O2 -std=c++17`；reference/upper 通过源码 `target("avx2")` / `target("avx2,fma")` 启用 AVX2/FMA
- 绑定: `taskset -c 1`；外部墙钟；每次 9 次，丢弃首次预热，取中位数
- 自报 `Total time` 不参与评分

## 分档结果（train 标定集）

| 档 | N | T | n | baseline ms | S_ref | S_ref 范围 | S_upper | S_upper 范围 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| small | 260 | 160 | 10 | 29.0 | 2.76 | 2.56–3.27 | 2.90 | 2.37–3.40 |
| medium | 340 | 210 | 10 | 59.6 | 3.25 | 3.03–3.58 | 3.47 | 3.22–3.77 |
| large | 420 | 260 | 10 | 110.1 | 3.06 | 2.46–3.34 | 3.39 | 3.28–3.57 |

## eval 复验（规模外推 +25%）

| 档 | N | T | S_ref | S_upper |
|---|---:|---:|---:|---:|
| small | 325 | 200 | 3.18 | 3.17 |
| medium | 425 | 263 | 3.06 | 3.32 |
| large | 525 | 325 | 2.52 | 2.61 |

## 本地锚点（非冻结）

| 档 | S_ref | S_upper | eval S_ref | eval S_upper |
|---|---:|---:|---:|---:|
| small | 2.76 | 2.90 | 3.18 | 3.17 |
| medium | 3.25 | 3.47 | 3.06 | 3.32 |
| large | 3.06 | 3.39 | 2.52 | 2.61 |

> `anchor_granularity=tier`；`frozen=false`。本地中位数锚点下 reference 平均约 0.69、upper 约 0.90；正式标定需按 0.6/1.0 目标重新选锚并冻结。

## 反例（N=260, T=160, bc=0）

| 反例 | point_rel | tol_point | 倍数 | l2_rel | tol_l2 |
|---|---:|---:|---:|---:|---:|
| buffer | 3.193e-03 | 2.530e-5 | 126× | 1.935e-03 | 1.265e-5 |
| tail | 1.268e+00 | 2.530e-5 | 50119× | 2.808e-02 | 1.265e-5 |
| overlap | 2.528e-02 | 2.530e-5 | 999× | 1.210e-02 | 1.265e-5 |

三类反例均由 float64 checker 拒绝，`rejected` 非空。

