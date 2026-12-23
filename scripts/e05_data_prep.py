#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E05 · 1.5 数据准备（数据清洗、正则化、降维）

"数据准备"在课程里是 15 分钟的一段，但它是这门课里唯一一件**做错了后面全白干**的事。
这一节把脏数据造出来，然后看四种管线在同一个模型上差多少：

  管线 1 裸喂：缺失填 0、量纲不动、异常值不处理
  管线 2 + 标准化（z-score）
  管线 3 + 中位数插补 + 分位裁剪（清洗）
  管线 4 + PCA 降维（在 90% 累计解释方差处截断）

三个能被数字裁决的论断：
  A. 一列量纲是 1e6 的时候，不标准化等于让模型只看这一列 —— accuracy 会掉到"多数类"水平。
  B. 清洗（插补 + 裁剪）比标准化更值钱还是更不值钱？—— 用数字说话，不猜。
  C. PCA 的 k 不是拍出来的：90% 能量需要几个主成分，就要几个；而且降到 k 之后
     精度几乎不掉，才叫"降维没损失"。

用法：
    python3 scripts/e05_data_prep.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.nn import MLP, Adam, ce_loss, minibatch
from dlkit.metrics import accuracy, macro_f1
from dlkit.gates import Gates


def synth_tabular(n, rng, miss_rate=0.05, outlier_rate=0.02):
    """8 个有效特征 + 1 个 1e6 量纲列 + 1 个重尾列 + 1 个纯噪声列。"""
    X = rng.normal(size=(n, 8))
    logit = (1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3]
             + 0.5 * np.sin(2 * X[:, 4]) + 0.4 * X[:, 5] - 0.3 * X[:, 6] ** 2)
    y = (logit + rng.normal(0, 0.6, n) > 0).astype(int)
    amount_cents = np.exp(rng.normal(11, 1.3, n))          # 金额（分），量级 1e5
    heavy = rng.standard_t(2.5, n) * 10                    # 重尾
    noise = rng.normal(size=n)
    X = np.column_stack([X, amount_cents, heavy, noise])
    # 注入缺失
    miss = rng.random(X.shape) < miss_rate
    Xm = X.copy()
    Xm[miss] = np.nan
    # 注入异常值（真实系统里常见：单位错、录入错）
    out = rng.random(X.shape) < outlier_rate / 2
    Xm[out] = Xm[out] * 1000
    return Xm, y, miss


def impute_median(X):
    med = np.nanmedian(X, axis=0)
    Xi = X.copy()
    idx = np.where(np.isnan(Xi))
    Xi[idx] = np.take(med, idx[1])
    return Xi


def clip_quantile(X, lo=0.01, hi=0.99):
    a, b = np.quantile(X, lo, axis=0), np.quantile(X, hi, axis=0)
    return np.clip(X, a, b)


def standardize(X):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd


def pca_fit(X, keep=0.90):
    """返回 (Z, components, explained_ratio_cumsum, k)"""
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2
    ratio = var / var.sum()
    cum = np.cumsum(ratio)
    k = int(np.searchsorted(cum, keep) + 1)
    Z = Xc @ Vt[:k].T
    return Z, Vt[:k], cum, k


def train(X, y, rng, hidden=32, epochs=150, lr=0.01, bs=64, scale=True):
    Xn = standardize(X) if scale else X
    m = MLP([Xn.shape[1], hidden, 2], rng)
    opt = Adam(m.params(), lr=lr)
    for _ in range(epochs):
        for b in minibatch(len(y), bs, rng):
            opt.zero_grad()
            _, g = ce_loss(m.forward(Xn[b]), y[b])
            m.backward(g)
            opt.step()
    return accuracy(y, m.forward(Xn).argmax(1)), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=900)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E05 数据准备")

    X, y, miss = synth_tabular(args.n, rng)
    n, d = X.shape
    print("=" * 70)
    print(f"数据 {n} 行 × {d} 列；缺失率 {miss.mean():.2%}；"
          f"正类占比 {y.mean():.2%}（多数类基线 {max(y.mean(), 1 - y.mean()):.4f}）")
    print(f"第 9 列量级：{np.nanmedian(X[:, 8]):.3e}（这是'金额（分）'，不 scale 就是它说了算）")
    print(f"缺失行数 {int(miss.any(axis=1).sum())}；全删的话丢 "
          f"{miss.any(axis=1).mean():.1%} 的样本")

    maj = max(y.mean(), 1 - y.mean())

    # 管线 1：裸喂（缺失填 0、不 scale、不裁剪）
    X1 = np.nan_to_num(X, nan=0.0)
    acc1, _ = train(X1, y, rng, scale=False)

    # 管线 2：只标准化（缺失仍填 0）
    acc2, _ = train(X1, y, rng, scale=True)

    # 管线 3：插补 + 裁剪 + 标准化
    X3 = clip_quantile(impute_median(X))
    acc3, _ = train(X3, y, rng, scale=True)

    # 管线 4：管线 3 + PCA(90%)
    X4s = standardize(X3)
    Z, comps, cum, k = pca_fit(X4s, 0.90)
    Zs = standardize(Z)
    acc4, _ = train(Zs, y, rng, scale=True)

    print("-" * 70)
    print(f"管线 1 裸喂            acc {acc1:.4f}   （多数类基线 {maj:.4f}）")
    print(f"管线 2 +标准化          acc {acc2:.4f}")
    print(f"管线 3 +插补&裁剪&标准化   acc {acc3:.4f}")
    print(f"管线 4 +PCA(k={k})       acc {acc4:.4f}   保留 {cum[k - 1]:.4f} 的方差")

    print("-" * 70)
    print("PCA 累计解释方差（降到几维不是拍脑袋）：")
    for kk in (1, 2, 4, 6, 8, d):
        print(f"  前 {kk:>2} 维 → {cum[min(kk, d) - 1]:.4f}")

    print("-" * 70)
    print("为什么裸喂会废（看梯度量级）：")
    sd_raw = X1.std(0)
    print(f"  各列标准差 min {sd_raw.min():.3e} / max {sd_raw.max():.3e} / 比值 "
          f"{sd_raw.max() / max(sd_raw.min(), 1e-12):.3e}")
    print("  同一个 lr 下，量纲大的列一步走完，量纲小的列几乎不动 —— 这不是模型的问题。")

    print("-" * 70)
    g.le("裸喂几乎等于多数类（≤基线+0.05）", acc1, maj + 0.05)
    # 这条判据故意写成"必须低于 0.90"：因为"缺失填 0 + 标准化"确实救不了。
    # 如果哪天它变绿了，说明数据里没有真缺失——那这个 lab 就没有教学意义了。
    g.le("只标准化救不了『缺失填 0』（≤0.90）", acc2, 0.90)
    g.ge("清洗（插补+裁剪）后 ≥0.92", acc3, 0.92)
    g.ge("清洗相对只标准化的提升 ≥0.08", acc3 - acc2, 0.08, fmt="{:+.4f}")
    g.le("PCA 90% 能量所需维度 ≤ 11（且 < 原维度）", k, 11)
    g.add("PCA 确实降了维", k < d, f"k={k} < d={d}")
    g.ge("PCA 后精度损失不超过 0.03", acc4 - acc3, -0.03, fmt="{:+.4f}")
    g.exit()


if __name__ == "__main__":
    main()
