#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E02 · 1.2 神经网络的架构和类型

这一节列了一堆架构名词（前馈 / CNN / RNN / 自编码器……）。名词本身没用，
有用的是**架构决定了它能表达什么形状的函数**——而这件事可以被两个玩具任务裁决：

  XOR：线性模型永远 50%。加一层就能学会。这是"为什么要非线性"的最小证据。
  同心圆：需要"距离"这个概念。一个宽的浅网络能学，窄而深的更好学（同样参数预算下）。

顺带把"参数量怎么算"钉死：`(din×dout + dout)` 逐层相加，和模型自报的 n_params 对上。
面试里说"我这个模型 114 个参数"是要能现场算出来的。

用法：
    python3 scripts/e02_architectures.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.nn import MLP, Adam, ce_loss, minibatch
from dlkit.metrics import accuracy
from dlkit.gates import Gates


def xor_data(n, rng, noise=0.12):
    base = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    idx = rng.integers(0, 4, n)
    X = base[idx] + rng.normal(0, noise, (n, 2))
    return X, y[idx]


def circles_data(n, rng, noise=0.18):
    """内圈 r≈1 标签 0，外圈 r≈2 标签 1。线性分不开，因为两圈绕在一起。"""
    y = rng.integers(0, 2, n)
    r = np.where(y == 1, 2.0, 1.0) + rng.normal(0, noise, n)
    th = rng.random(n) * 2 * np.pi
    X = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
    return X, y


def train(dims, X, y, rng, epochs=200, lr=0.03, bs=64, act="relu"):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    m = MLP(dims, rng, act=act)
    opt = Adam(m.params(), lr=lr)
    for _ in range(epochs):
        for b in minibatch(len(y), bs, rng):
            opt.zero_grad()
            _, g = ce_loss(m.forward(Xn[b]), y[b])
            m.backward(g)
            opt.step()
    return m, accuracy(y, m.forward(Xn).argmax(1))


def n_params_manual(dims):
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=800)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E02 架构决定表达力")

    print("=" * 70)
    print("输入形状决定架构类型（这张表是 1.2 的全部内容）")
    rows = [
        ("表格 / 特征向量", "(N, D)", "(D,)", "前馈 MLP", "E01 / E03 / E05"),
        ("图像", "(N, H, W, C)", "(H×W×C,)", "CNN（权值共享 + 局部连接）", "E06 / E08"),
        ("序列 / 文本 / 音频", "(N, T, D)", "(D,) 每步 + 状态", "RNN / LSTM / Transformer", "E07 / E09 / E10"),
        ("生成", "(N, z)", "(z,)", "自编码器 / GAN / 扩散", "E08（风格迁移）"),
    ]
    for name, a, b, c, d in rows:
        print(f"  {name:<14} {a:<14} 每步 {b:<12} {c:<30} 见 {d}")

    print("-" * 70)
    print("实验 1：XOR —— 线性模型的天花板")
    Xx, yx = xor_data(args.n, rng)
    lin_acc = train([2, 2], Xx, yx, rng)[1]
    h1_acc = train([2, 8, 2], Xx, yx, rng)[1]
    print(f"  线性 [2→2]      acc {lin_acc:.4f}   （理论天花板 0.5，因为 XOR 线性不可分）")
    print(f"  单隐层 [2→8→2]  acc {h1_acc:.4f}")

    print("-" * 70)
    print("实验 2：同心圆 —— 宽 vs 深，参数预算大致相同")
    Xc, yc = circles_data(args.n, rng)
    wide = [2, 64, 2]
    deep = [2, 16, 16, 2]
    acc_wide = train(wide, Xc, yc, rng, epochs=300)[1]
    acc_deep = train(deep, Xc, yc, rng, epochs=300)[1]
    print(f"  宽 [2→64→2]   {n_params_manual(wide):>5} 参数  acc {acc_wide:.4f}")
    print(f"  深 [2→16→16→2] {n_params_manual(deep):>4} 参数  acc {acc_deep:.4f}")

    print("-" * 70)
    print("参数量必须能手算（面试常问）")
    for dims in ([2, 2], [2, 8, 2], [2, 64, 2], [2, 16, 16, 2]):
        m = MLP(dims, rng)
        print(f"  {str(dims):<16} 手算 {n_params_manual(dims):>5}  模型自报 {m.n_params:>5}  "
              f"{'一致' if m.n_params == n_params_manual(dims) else '不一致!'}")

    print("-" * 70)
    g.le("线性在 XOR 上不超过 0.60", lin_acc, 0.60)
    g.ge("单隐层在 XOR 上至少 0.95", h1_acc, 0.95)
    g.ge("宽网络在同心圆上至少 0.90", acc_wide, 0.90)
    g.ge("深网络在同心圆上至少 0.90", acc_deep, 0.90)
    ok = all(MLP(d, rng).n_params == n_params_manual(d) for d in ([2, 2], [2, 16, 16, 2]))
    g.add("参数量手算与模型一致", ok, "逐层 din×dout+dout")
    g.exit()


if __name__ == "__main__":
    main()
