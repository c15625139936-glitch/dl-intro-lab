#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E08 · 1.8 生成新的艺术作品（风格迁移）

课程这一节用预训练的 VGG19 + Gram 矩阵做风格迁移。这里复现**同一套损失函数**，
但不下载 80MB 权重：用一个固定随机权重的 3 层卷积当"眼睛"。

  内容损失：‖F(输出) − F(内容)‖²          —— 留住"画的是什么"
  风格损失：Σ‖Gram(输出) − Gram(风格)‖²   —— 留住"笔触的统计结构"
  总损失  ：α·内容 + β·风格

三个能被数字裁决的论断：
  A. Gram 矩阵确实是"风格"的可计算代理：优化后风格的 Gram 距离显著下降。
  B. α/β 是一个真实的权衡：α 越大，输出越像原图（PSNR 更高），但风格迁移越弱。
  C. 随机卷积核也能定义纹理 —— 所以"必须用 VGG"是工程便利，不是理论必需。

用法：
    python3 scripts/e08_style_transfer.py
    python3 scripts/e08_style_transfer.py --size 28 --iters 60
产出：
    out/e08_lambda_*.ppm   （P6 格式，Mac 的预览可以直接打开）
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.conv import FixedFeats, gram
from dlkit.gates import Gates

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


def content_image(n, rng):
    """几何图形：圆 + 方块 + 渐变背景。结构清晰，便于观察"内容有没有被保住"。"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    img = np.zeros((n, n, 3))
    img[..., 0] = 0.15 + 0.5 * x
    img[..., 1] = 0.15 + 0.4 * y
    img[..., 2] = 0.30
    r = ((x - 0.35) ** 2 + (y - 0.38) ** 2) < 0.06
    img[r] = [0.95, 0.90, 0.55]
    sq = (np.abs(x - 0.70) < 0.14) & (np.abs(y - 0.68) < 0.14)
    img[sq] = [0.55, 0.80, 0.95]
    return np.clip(img, 0, 1)


def style_image(n, rng):
    """强纹理：斜条纹 + 棋盘斑块。Gram 矩阵对这种周期结构非常敏感。"""
    y, x = np.mgrid[0:n, 0:n]
    s = 0.5 + 0.5 * np.sin((x + y) * 1.1)
    c = ((x // 4 + y // 4) % 2).astype(float)
    img = np.stack([0.7 * s + 0.3 * c, 0.3 * s, 0.8 * c], axis=-1)
    return np.clip(img + 0.03 * rng.normal(size=img.shape), 0, 1)


def features(ff, img):
    acts, caches = ff.forward(img[None])
    return acts, caches


def style_loss_and_grad(ff, out, style, w_style=1.0):
    a_out, c_out = features(ff, out)
    a_sty, _ = features(ff, style)
    loss = 0.0
    dacts = [None] * len(a_out)
    for k in range(len(a_out)):
        Fo = a_out[k].reshape(-1, a_out[k].shape[-1])
        Fs = a_sty[k].reshape(-1, a_sty[k].shape[-1])
        Go, Gs = gram(Fo), gram(Fs)
        C = Go.shape[0]
        N = Fo.shape[0]
        # 归一化只除 C²（通道数），不除 N²。
        # 原论文除 4C²N² 是为了让多层的量级可比；但对优化图像来说那会让梯度落到 1e-8，
        # 学习率就得跟着放大到 1e4，反而更容易炸。这里保持 O(1) 量级，学习率才可解释。
        loss += w_style * float(((Go - Gs) ** 2).sum()) / (C * C)
        dG = 2.0 * (Go - Gs) / (C * C) * w_style
        dF = Fo @ (dG + dG.T) / N   # G=FᵀF/N → dL/dF = F(dG+dGᵀ)/N
        dacts[k] = dF.reshape(a_out[k].shape)
    dx = ff.backward(dacts, c_out, out[None].shape)
    return loss, dx[0]


def content_loss_and_grad(ff, out, content, layer=1, w=1.0):
    a_out, c_out = features(ff, out)
    a_con, _ = features(ff, content)
    Fo, Fc = a_out[layer], a_con[layer]
    loss = w * float(((Fo - Fc) ** 2).mean())
    dacts = [None] * len(a_out)
    dacts[layer] = 2.0 * (Fo - Fc) / Fo.size * w
    dx = ff.backward(dacts, c_out, out[None].shape)
    return loss, dx[0]


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def style_distance(ff, img, style):
    a, _ = features(ff, img)
    s, _ = features(ff, style)
    tot = 0.0
    for k in range(len(a)):
        Fa = a[k].reshape(-1, a[k].shape[-1])
        Fs = s[k].reshape(-1, s[k].shape[-1])
        tot += float(((gram(Fa) - gram(Fs)) ** 2).sum())
    return tot


def optimize(ff, content, style, alpha, beta, iters, lr=0.02):
    out = content.copy()
    m = np.zeros_like(out)
    v = np.zeros_like(out)
    hist = []
    for t in range(1, iters + 1):
        lc, gc = content_loss_and_grad(ff, out, content, layer=1, w=alpha)
        ls, gs = style_loss_and_grad(ff, out, style, w_style=beta)
        g = gc + gs
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1 - 0.9 ** t)
        vh = v / (1 - 0.999 ** t)
        out = np.clip(out - lr * mh / (np.sqrt(vh) + 1e-8), 0, 1)
        hist.append(lc + ls)
    return out, hist


def write_ppm(path, img):
    """P6 PPM：标准库就能写，Mac 预览 / 浏览器都能直接打开。"""
    h, w, _ = img.shape
    data = (np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes()
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--size", type=int, default=24)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E08 风格迁移")
    os.makedirs(OUT, exist_ok=True)

    ff = FixedFeats(seed=args.seed)
    content = content_image(args.size, rng)
    style = style_image(args.size, rng)
    d_style_before = style_distance(ff, content, style)
    print("=" * 70)
    print(f"内容图 / 风格图 {args.size}×{args.size}×3；特征提取器：3 层随机卷积（不训练）")
    print(f"起始风格距离（内容图 vs 风格图）{d_style_before:.2f}")

    # 先做一次数值梯度检查：风格损失对**图像像素**的梯度必须是对的，
    # 否则你会得到一张"看起来变了但其实是噪声"的图。
    eps = 1e-5
    probe = content.copy()
    l0, g0 = style_loss_and_grad(ff, probe, style)
    idx = (5, 7, 1)
    probe[idx] += eps
    lp, _ = style_loss_and_grad(ff, probe, style)
    probe[idx] -= 2 * eps
    lm, _ = style_loss_and_grad(ff, probe, style)
    probe[idx] += eps
    num = (lp - lm) / (2 * eps)
    rel = abs(num - g0[idx]) / max(1e-9, abs(num) + abs(g0[idx]))
    print(f"风格损失对像素的梯度检查：数值 {num:+.6f} vs 反向 {g0[idx]:+.6f}，相对误差 {rel:.2e}")

    results = []
    for lam in (0.1, 1.0, 10.0):
        out, hist = optimize(ff, content, style, alpha=lam, beta=1.0, iters=args.iters)
        d_after = style_distance(ff, out, style)
        p = psnr(out, content)
        drop = 1 - d_after / d_style_before
        results.append((lam, hist[0], hist[-1], d_after, drop, p))
        write_ppm(os.path.join(OUT, f"e08_lambda_{lam}.ppm"), out)
        print(f"  α={lam:<5} 总损失 {hist[0]:.4f} → {hist[-1]:.4f}   "
              f"风格距离 {d_after:.2f}（降 {drop:.2%}）   内容 PSNR {p:.2f} dB")

    d_same = style_distance(ff, style, style)
    print("-" * 70)
    print(f"自距离（风格图 vs 自己）{d_same:.2f} —— 这是风格距离的下界，不可能低于它")
    print("α 越大 → PSNR 越高（越像原图），风格距离降得越少。这就是权衡本身。")

    lam = [r[0] for r in results]
    drop = [r[4] for r in results]
    ps = [r[5] for r in results]
    print("-" * 70)
    g.ge("α=1 时风格距离下降 ≥ 50%", drop[1], 0.50)
    g.add("PSNR 随 α 单调不降", all(ps[i] <= ps[i + 1] + 0.05 for i in range(len(ps) - 1)),
          " ≤ ".join(f"{p:.2f}" for p in ps))
    g.add("风格迁移强度随 α 单调不增", all(drop[i] >= drop[i + 1] - 0.02 for i in range(len(drop) - 1)),
          " ≥ ".join(f"{d:.2%}" for d in drop))
    g.add("风格损失的像素梯度通过检查", rel < 1e-3, f"相对误差 {rel:.1e}")
    g.add("三张图已写出", all(os.path.exists(os.path.join(OUT, f"e08_lambda_{l}.ppm")) for l in lam),
          os.path.join(OUT, "e08_lambda_1.0.ppm"))
    g.exit()


if __name__ == "__main__":
    main()
