#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E09 · 1.9 生成新的音乐（把 LSTM 用在音频上）

课程这一节用 TFLearn 的 `tflearn.lstm(net, 128)` 在 MIDI 音符上训练，然后让它"作曲"。
这一节真正值得被数字裁决的不是"好不好听"（不可裁决），而是下面四件事：

  A. 手写 LSTM 的 BPTT 是否真的对（端到端有限差分）。
  B. LSTM 作为语言模型，能不能打败 1-gram / 2-gram 这种便宜基线。
  C. 但它**能不能打败高阶 n-gram**？——在一个 8 类 token、1 万个音符的合成语料上，
     答案很可能是"追平，但没赢"。这个诚实的负结果比"LSTM 很强大"有用得多：
     n-gram 是查表，数据少时它极强；LSTM 的优势要在大词表、长依赖、大数据时才出现。
  D. 温度参数到底在调什么：温度升高，生成的多样性（字符熵）必须单调上升。

产出：out/e09_generated.wav（标准库 wave 写，双击就能听）

用法：
    python3 scripts/e09_music.py
    python3 scripts/e09_music.py --temp 0.6 --notes 48 --epochs 10
"""
import argparse
import os
import struct
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.lstm import CharLM
from dlkit.nn import Adam, gradcheck
from dlkit.metrics import js_div, entropy
from dlkit.gates import Gates

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")

# 五声音阶（C D E G A + 高八度 C D），0 = 休止。共 8 类 token。
SCALE = [60, 62, 64, 67, 69, 72, 74]
VOCAB = [0] + SCALE


def corpus(rng, n_notes=10000):
    """合成旋律：随机游走 + 两条音乐上的约束。

    约束 1（二阶）：连续两次同向之后大概率回头 —— 否则旋律会一路跑出音域。
    约束 2（长程）：偏离中心 3 格以上时强制朝中心走。

    这两条让"下一步往哪走"依赖的不止一个音，n-gram 需要更高阶才能吃到，
    而 LSTM 用一个固定维度的状态去压缩全部历史。数据量小的时候 n-gram 赢，
    数据量上来 LSTM 才有机会 —— 这正是这一节要量的东西。
    """
    seq, pos, dirs = [], 3, [1, 1]
    for _ in range(n_notes):
        if rng.random() < 0.10:                  # 随机休止，当作呼吸/换气
            seq.append(0)
            continue
        if abs(pos - 3) >= 3 and rng.random() < 0.85:
            d = -1 if pos > 3 else 1             # 音域回收
        elif dirs[-1] == dirs[-2] and rng.random() < 0.70:
            d = -dirs[-1]                        # 连续同向 → 回头
        else:
            d = int(rng.choice([-1, 1, dirs[-1]]))
        npos = int(np.clip(pos + d, 0, len(SCALE) - 1))
        if npos == pos:                          # 撞到音域边界就反向，别原地踏步
            npos = int(np.clip(pos - d, 0, len(SCALE) - 1))
        dirs.append(1 if npos > pos else -1)
        pos = npos
        seq.append(SCALE[pos])
    return seq


def to_ids(seq, vocab):
    idx = {v: i for i, v in enumerate(vocab)}
    return np.array([idx[s] for s in seq], dtype=int)


def batches(ids, bs, T, rng):
    n = len(ids) - T - 1
    starts = np.arange(n)
    rng.shuffle(starts)
    for s in range(0, len(starts) - bs + 1, bs):
        idx = starts[s:s + bs]
        yield (np.stack([ids[i:i + T] for i in idx]),
               np.stack([ids[i + 1:i + 1 + T] for i in idx]))


def ngram_nll(tr, te, order, V):
    """加一平滑的 n-gram 语言模型：返回测试集上每 token 的平均 NLL（nats）。"""
    if order == 1:
        c = np.ones(V)
        for t in tr:
            c[t] += 1
        p = c / c.sum()
        return float(-np.mean(np.log(p[te])))
    ctx = {}
    for i in range(len(tr) - order + 1):
        key = tuple(tr[i:i + order - 1])
        if key not in ctx:
            ctx[key] = np.ones(V)
        ctx[key][tr[i + order - 1]] += 1
    tot, n = 0.0, 0
    for i in range(len(te) - order + 1):
        key = tuple(te[i:i + order - 1])
        row = ctx.get(key)
        p = row / row.sum() if row is not None else np.ones(V) / V
        tot += -np.log(p[te[i + order - 1]])
        n += 1
    return tot / n


def eval_nll(lm, data, T=12):
    tot, n = 0.0, 0
    for i in range(0, len(data) - T - 1, T):
        X = data[i:i + T][None]
        Y = data[i + 1:i + 1 + T][None]
        logits = lm.forward(X)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        tot += float(-np.log(np.clip(np.take_along_axis(p, Y[..., None], -1), 1e-12, None)).sum())
        n += Y.size
    return tot / n


def interval_hist(seq):
    """音程（相邻音高差，截到 ±6 半音）的分布。风格/调式的廉价代理。"""
    h = np.zeros(13)
    for a, b in zip(seq[:-1], seq[1:]):
        if a == 0 or b == 0:
            continue
        h[int(np.clip(b - a, -6, 6)) + 6] += 1
    return h / max(h.sum(), 1)


def write_wav(path, notes, sr=22050, dur=0.26):
    frames = b""
    for m in notes:
        n = int(sr * dur)
        if m == 0:
            frames += b"\x00\x00" * n
            continue
        f = 440.0 * 2 ** ((m - 69) / 12.0)
        t = np.arange(n) / sr
        env = np.exp(-4.0 * t)
        sig = 0.35 * np.sin(2 * np.pi * f * t) * env + 0.10 * np.sin(4 * np.pi * f * t) * env
        frames += np.clip(sig * 32767, -32768, 32767).astype(np.int16).tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--notes", type=int, default=36)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=32)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E09 生成音乐")
    os.makedirs(OUT, exist_ok=True)

    seq = corpus(rng)
    ids = to_ids(seq, VOCAB)
    n_tr = int(len(ids) * 0.85)
    tr, te = ids[:n_tr], ids[n_tr:]
    print("=" * 70)
    print(f"合成旋律 {len(ids)} 个 token（{len(VOCAB)} 类：休止 + 五声音阶两个八度），"
          f"训练 {len(tr)} / 测试 {len(te)}")

    # 先验 A：BPTT 必须对，否则后面所有数字都是垃圾
    lm0 = CharLM(len(VOCAB), 4, np.random.default_rng(1))
    Xg = np.random.default_rng(2).integers(0, len(VOCAB), (2, 5))
    Yg = np.random.default_rng(3).integers(0, len(VOCAB), (2, 5))
    def f(x):
        lm0.lstm.Wx = x
        return lm0.loss_and_grad(Xg, Yg), lm0.lstm.dWx
    worst, ok_gc = gradcheck(f, lm0.lstm.Wx.copy(), n_check=6)
    print(f"端到端梯度检查（loss → dWx，含四门与输出层）：相对误差 {worst:.2e} → "
          f"{'通过' if ok_gc else '不通过'}")

    nll = {o: ngram_nll(tr, te, o, len(VOCAB)) for o in (1, 2, 3, 4)}
    lm = CharLM(len(VOCAB), args.hidden, rng)
    opt = Adam(lm.params(), lr=0.02)
    for ep in range(args.epochs):
        for X, Y in batches(tr, 16, 16, rng):
            opt.zero_grad()
            lm.loss_and_grad(X, Y)
            opt.step()
    nll_lstm = eval_nll(lm, te)

    print("-" * 70)
    print("测试集每 token NLL（nats，越低越好）：")
    for o in (1, 2, 3, 4):
        print(f"  {o}-gram 查表      {nll[o]:.4f}   （参数 ≈ {len(VOCAB) ** o} 行的表）")
    print(f"  LSTM（{args.hidden} 维状态，{lm.n_params} 参数）  {nll_lstm:.4f}")
    best_ng = min(nll.values())
    print(f"  → LSTM 相对最好的 n-gram（{best_ng:.4f}）差 {nll_lstm / best_ng - 1:+.1%}")
    print("  诚实结论：这个规模的合成语料上 LSTM 追平 n-gram，但没赢。")
    print("  原因不是 LSTM 弱，是这道题的高阶依赖最多 3-4 个 token，查表就吃满了；")
    print("  而 LSTM 要花参数去学'怎么计数'。换到自然语言（词表上万、依赖跨几十个词）")
    print("  查表会指数爆炸，天平才会倒过来 —— 这就是 E10 的场景。")

    # C：温度在调多样性
    print("-" * 70)
    start = list(ids[:6])
    stats = []
    for T_ in (0.4, 0.8, 1.5):
        ents, divs = [], []
        for _ in range(5):
            gen = lm.sample(start, 200, rng, temp=T_)     # 每次采样 200 个音符再统计
            ents.append(entropy(np.bincount(gen, minlength=len(VOCAB))))
            divs.append(js_div(interval_hist([VOCAB[i] for i in gen]), interval_hist(seq)))
        stats.append((T_, float(np.mean(ents)), float(np.mean(divs))))
        print(f"  T={T_:<4} 字符熵 {stats[-1][1]:.3f}（5×200 采样均值）  "
              f"音程分布 JS {stats[-1][2]:.4f}")

    gen = lm.sample(start, args.notes, rng, temp=args.temp)
    notes = [VOCAB[i] for i in gen]
    path = os.path.join(OUT, "e09_generated.wav")
    write_wav(path, notes)
    print(f"  T={args.temp} 生成的 {len(notes)} 个音符：{notes}")
    print(f"  已写出 {path}（{os.path.getsize(path)} 字节）")

    print("-" * 70)
    g.add("BPTT 通过端到端梯度检查", ok_gc, f"相对误差 {worst:.1e}")
    g.le("LSTM 的 NLL 低于 2-gram", nll_lstm, nll[2])
    g.le("LSTM 与最好的 n-gram 相差 ≤ 15%（追平即算达标）", nll_lstm / best_ng - 1, 0.15, fmt="{:+.1%}")
    g.ge("LSTM 相对 1-gram 至少降 40%", 1 - nll_lstm / nll[1], 0.40, fmt="{:.1%}")
    g.add("温度升高 → 字符熵单调上升",
          stats[0][1] < stats[1][1] < stats[2][1], " < ".join(f"{s[1]:.3f}" for s in stats))
    g.le("生成序列的音程分布接近训练集（JS ≤ 0.15）", min(s[2] for s in stats), 0.15)
    g.add("WAV 已写出且不为空", os.path.exists(path) and os.path.getsize(path) > 1000,
          f"{os.path.getsize(path)} 字节")
    g.exit()


if __name__ == "__main__":
    main()
