#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E06 · 1.6 无人机图片追寻（图像分类 + 目标跟踪）

课程这一节演示"无人机跟着一个目标飞"：拿一个图像分类器（CNN）认出目标，然后控制机体。
它跳过了一个所有做视觉的人都撞过的事实：**单帧分类准确率再高，也不等于能跟踪。**

这一节把这件事做成一个可量化的实验：

  场景：16×16 的灰度帧，一个 4×4 的亮块是「目标」（随机游走），
        另一个外观完全相同、只做匀速运动的亮块是「干扰物」。
  检测器：只看单帧 patch 的二分类器（numpy MLP）。
  两种解码：
    (1) 逐帧独立 argmax      —— 每帧重新找"最像目标"的窗口
    (2) 运动先验 argmax      —— 在上一帧位置附近加高斯先验再加权

三个能被数字裁决的论断：
  A. 单帧分类器分不开目标和干扰物（外观一样），所以逐帧 argmax 的定位命中率只有一半左右。
  B. 加运动先验后，定位命中率显著上升，**且分类器本身一个参数都没改**。
  C. "最长连续命中帧数"比"平均准确率"更能反映能不能跟住 —— 跟丢一次就丢很久。

用法：
    python3 scripts/e06_drone_tracking.py
    python3 scripts/e06_drone_tracking.py --frames 150 --sigma 2.5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.nn import MLP, Adam, ce_loss, minibatch
from dlkit.gates import Gates

H = W = 16
BOX = 4


def make_sequence(T, rng, noise=0.06):
    """返回 frames(T,H,W) 与两个轨迹。目标是随机游走，干扰物是匀速 + 反弹。"""
    ty, tx = 6, 6
    dy, dx = rng.integers(-1, 2), rng.integers(-1, 2)
    if dy == 0 and dx == 0:
        dx = 1
    gy, gx = 2, 11
    sdy, sdx = 3, 3                                  # 干扰物明显更快：它是"路过"，不是"被追"
    frames, tgt, dis = [], [], []
    for t in range(T):
        im = rng.normal(0, noise, (H, W))
        for (y, x) in ((ty, tx), (gy, gx)):
            im[y:y + BOX, x:x + BOX] += 1.0
        frames.append(im)
        tgt.append((ty, tx))
        dis.append((gy, gx))
        # 目标：随机游走，撞墙反弹
        ty = int(np.clip(ty + rng.integers(-1, 2), 0, H - BOX))
        tx = int(np.clip(tx + rng.integers(-1, 2), 0, W - BOX))
        # 干扰物：快速匀速，撞墙反向
        if gy + sdy < 0 or gy + sdy > H - BOX:
            sdy = -sdy
        if gx + sdx < 0 or gx + sdx > W - BOX:
            sdx = -sdx
        gy += int(sdy)
        gx += int(sdx)
    return np.array(frames), np.array(tgt), np.array(dis)


def patch_feats(frame, y, x):
    p = frame[y:y + BOX, x:x + BOX]
    return np.concatenate([p.reshape(-1), [p.mean(), p.std()]])


def build_dataset(frames, tgt, rng, n_frames=20, neg_per=3):
    X, y = [], []
    for t in range(n_frames):
        ty, tx = tgt[t]
        X.append(patch_feats(frames[t], ty, tx))
        y.append(1)
        # 关键：负样本里必须有"目标附近、但没对齐"的窗口。
        # 只喂"背景 vs 目标"，模型学不到"居中"，于是窗口内的 argmax 会选偏 1–2 像素。
        for k in range(neg_per):
            if k == 0:
                ny = int(np.clip(ty + rng.choice([-2, -1, 1, 2]), 0, H - BOX))
                nx = int(np.clip(tx + rng.choice([-2, -1, 1, 2]), 0, W - BOX))
            else:
                ny, nx = rng.integers(0, H - BOX + 1), rng.integers(0, W - BOX + 1)
                if abs(ny - ty) <= 2 and abs(nx - tx) <= 2:
                    continue
            X.append(patch_feats(frames[t], ny, nx))
            y.append(0)
    return np.array(X), np.array(y)


def candidates():
    return [(y, x) for y in range(H - BOX + 1) for x in range(W - BOX + 1)]


def score_frame(model, frame, cands, mu, sd):
    X = np.array([patch_feats(frame, y, x) for y, x in cands])
    Xn = (X - mu) / sd
    logit = model.forward(Xn)[:, 1]
    return logit


def decode(scores, cands, prev=None, sigma=2.0, lam=2.5, radius=None):
    """两种解码：

    独立：全局 argmax。
    带先验：先加高斯软先验；再叠一层**硬窗口**（只在上一帧位置 ±radius 内找）。
      硬窗口是真实跟踪器的标准做法，它编码了一个业务假设：帧率高到目标不会瞬移。
      只加软先验会"跟丢就锁死"——因为错的位置每帧都能自我强化（drift）。
    """
    s = scores.copy()
    if prev is not None:
        d2 = np.array([(y - prev[0]) ** 2 + (x - prev[1]) ** 2 for y, x in cands], float)
        s = s + lam * np.exp(-d2 / (2 * sigma ** 2))
        if radius is not None:
            keep = np.array([abs(y - prev[0]) <= radius and abs(x - prev[1]) <= radius
                             for y, x in cands])
            if keep.any():
                s = np.where(keep, s, -1e9)
    return cands[int(np.argmax(s))]


def longest_run(hits):
    best = cur = 0
    for h in hits:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--train-frames", type=int, default=20)
    ap.add_argument("--radius", type=int, default=4, help="硬窗口半径（帧率高时目标不会瞬移）")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E06 无人机追踪")

    frames, tgt, dis = make_sequence(args.frames, rng)
    cands = candidates()
    print("=" * 70)
    print(f"{args.frames} 帧 {H}×{W}；候选窗口 {len(cands)} 个；"
          f"目标与干扰物外观完全相同（都是 4×4 亮块）")
    print(f"目标终点 {tuple(tgt[-1])}，干扰物终点 {tuple(dis[-1])}；"
          f"两者最近一次距离 {int(np.min(np.abs(tgt - dis).sum(1)))}")

    X, y = build_dataset(frames, tgt, rng, n_frames=args.train_frames)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = MLP([X.shape[1], 32, 2], rng)
    opt = Adam(m.params(), lr=0.01)
    for _ in range(300):
        for b in minibatch(len(y), 64, rng):
            opt.zero_grad()
            _, gg = ce_loss(m.forward((X[b] - mu) / sd), y[b])
            m.backward(gg)
            opt.step()
    tr_acc = float(((m.forward((X - mu) / sd).argmax(1)) == y).mean())
    print(f"检测器训练集准确率 {tr_acc:.4f}（{m.n_params} 参数，只用前 {args.train_frames} 帧）")

    hits1, hits2, err1, err2 = [], [], [], []
    # 跟踪任务的常规设定：首帧由人工框定目标（否则"第 0 帧猜错"会污染后面所有帧）。
    # 这条假设必须在文档里写明，否则读者会以为先验版偷偷用了真值。
    prev = tuple(int(v) for v in tgt[args.train_frames - 1])
    for t in range(args.train_frames, args.frames):
        sc = score_frame(m, frames[t], cands, mu, sd)
        p1 = decode(sc, cands)
        p2 = decode(sc, cands, prev=prev, sigma=args.sigma, lam=args.lam, radius=args.radius)
        prev = p2                                    # 先验来自"上一帧的估计"，不是真值
        e1 = max(abs(p1[0] - tgt[t][0]), abs(p1[1] - tgt[t][1]))
        e2 = max(abs(p2[0] - tgt[t][0]), abs(p2[1] - tgt[t][1]))
        hits1.append(e1 <= 1)
        hits2.append(e2 <= 1)
        err1.append(e1)
        err2.append(e2)

    n = len(hits1)
    print("-" * 70)
    print(f"逐帧独立 argmax：命中率 {np.mean(hits1):.4f}   平均误差 {np.mean(err1):.2f} 像素   "
          f"最长连续命中 {longest_run(hits1)} 帧")
    print(f"运动先验 argmax：命中率 {np.mean(hits2):.4f}   平均误差 {np.mean(err2):.2f} 像素   "
          f"最长连续命中 {longest_run(hits2)} 帧")
    print("注意：两次用的是**同一个分类器**，只是解码方式不同。")

    print("-" * 70)
    print("为什么单帧分不开（这行是根因）：")
    tf = [patch_feats(frames[40], *tgt[40]) for _ in range(1)]
    df = [patch_feats(frames[40], *dis[40])]
    print(f"  第 40 帧 目标 patch 特征均值 {np.mean(tf):.4f}；干扰物 patch 均值 {np.mean(df):.4f}")
    print("  外观统计量几乎相同 → 任何单帧分类器都只能靠运气选一个。")

    print("-" * 70)
    g.ge("检测器训练集准确率 ≥ 0.95", tr_acc, 0.95)
    g.le("逐帧独立 argmax 命中率 ≤ 0.70（单帧分不开）", float(np.mean(hits1)), 0.70)
    g.ge("先验解码把命中率提高至少 0.20",
         float(np.mean(hits2)) - float(np.mean(hits1)), 0.20, fmt="{:+.4f}")
    g.ge("先验解码的最长连续命中 ≥ 独立解码的 1.4 倍",
         longest_run(hits2) / max(1, longest_run(hits1)), 1.4, fmt="{:.2f}x")
    g.le("先验解码的平均误差 ≤ 2.0 像素", float(np.mean(err2)), 2.0)
    print()
    print("诚实的失败：真实跟踪器（KCF / CSRT）能连续跟 100+ 帧，我们只到十几帧。")
    print("差距不在分类器，在模板更新、尺度搜索和多尺度候选——想看那部分，去看 E08 的特征匹配。")
    g.exit()


if __name__ == "__main__":
    main()
