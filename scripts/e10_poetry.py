#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E10 · 1.10 写诗（把 LSTM 用在自然语言处理）

课程这一节用 LSTM 生成文本，演示完就结束了，没人问"它到底学到了什么"。
这一节就是要问，并且要能量出来：

  A. 它在**背**还是在**写**？—— 用"训练集 5-gram 重合率"直接量。重合率高说明在背。
  B. 它学到了格律里的哪一条？—— 五言四句、偶句押韵。押韵是**跨 10 个字符**的依赖，
     2-gram 完全看不见。所以：LSTM 的押韵率应当显著高于 2-gram 的押韵率。
  C. 温度在调什么？—— 低温度：重合率高、熵低（背诵模式）；高温度：熵高、开始出律。

语料是**合成**的格律诗（不是真古诗）：4 个韵部 × 12 字、60 个通用字，按"五言四句、
偶句押韵"的规则拼出来。这样既没有版权/记忆误差问题，又保留了"押韵需要跨句记忆"
这个真正的结构难点 —— 这才是 LSTM 相比 n-gram 唯一不可替代的地方。

用法：
    python3 scripts/e10_poetry.py
    python3 scripts/e10_poetry.py --poems 800 --epochs 15 --n-gen 24
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.lstm import CharLM
from dlkit.nn import Adam, gradcheck
from dlkit.metrics import entropy
from dlkit.gates import Gates

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
SEP = "|"

# 4 个韵部，每部 12 字（同韵母）。押韵 = 同一部里的两个字。
RHYME = {
    "寒": "山川关寒看难还间边天年前",
    "清": "明清情星声生城灯冰亭影行",
    "秋": "流愁秋舟楼头游休留幽后收",
    "高": "高潮老好少早草到道报抱保",
}
RHYME_CHARS = [c for s in RHYME.values() for c in s]
FILL = [c for c in
        "水风月花鸟云人心情雪梦思归客酒琴书窗塔暖深静飞落林泉石松竹梅兰雁夜江春"
        if c not in RHYME_CHARS]

# 20 个双字词，按 4 个主题分组。五言 = 词 + 词 + 末字，正好 2+2+1。
# 为什么要造"词"而不让 5 个字各自独立随机：如果每个位置都从 60 个字里独立抽，
# 一共有 60^5 ≈ 7.8 亿种句子，模型**只能死记**，生成时一遇到没见过的上下文就崩
# （第一版就是这样：训练 NLL 1.78、押韵率 20%）。词把组合空间压到可学习的量级，
# 模型才可能学到"末字受韵部约束"这个真正的长程结构。
WORDS = [
    "清风", "明月", "孤舟", "远山", "寒江",      # 主题 0
    "飞雪", "落叶", "归雁", "疏钟", "野渡",      # 主题 1
    "松风", "竹影", "苍苔", "白露", "晚霞",      # 主题 2
    "寒灯", "客梦", "秋水", "夜雨", "流云",      # 主题 3
]
VOCAB = [SEP] + FILL + RHYME_CHARS + WORDS
CHAR2RHYME = {c: k for k, s in RHYME.items() for c in s}


def poem(rng):
    """一首五言四句：词 + 词 + 末字，第 2、4 句末字同韵。"""
    rk = list(RHYME)[rng.integers(len(RHYME))]
    theme = int(rng.integers(4))
    words = WORDS[theme * 5:theme * 5 + 5]
    toks = []
    for i in range(4):
        toks.append(words[rng.integers(5)])
        toks.append(words[rng.integers(5)])
        if i in (1, 3):
            toks.append(RHYME[rk][rng.integers(12)])
        else:
            toks.append(FILL[rng.integers(len(FILL))])
        toks.append(SEP)
    return toks


def to_ids(tokens):
    idx = {c: i for i, c in enumerate(VOCAB)}
    return np.array([idx[t] for t in tokens], dtype=int)


def poem_batches(arr, bs, rng):
    """按**整首诗**切批：一行 = 一首 16 token 的诗。

    为什么不能用随机起点：模型要知道"这个末字是第 2 句还是第 4 句的末字"，
    而这个信息来自"窗口内已经出现过几个分隔符"。随机起点的窗口里，| 的个数
    与真实句序没有对应关系 —— 模型只能学到"末字有 4/16 概率是韵字"，
    押韵率就退化成随机（第一版 5%，正是如此）。
    """
    order = rng.permutation(len(arr))
    for i in range(0, len(order) - bs + 1, bs):
        idx = order[i:i + bs]
        yield arr[idx, :-1], arr[idx, 1:]


def batches(ids, bs, T, rng):
    n = len(ids) - T - 1
    starts = np.arange(n)
    rng.shuffle(starts)
    for s in range(0, len(starts) - bs + 1, bs):
        idx = starts[s:s + bs]
        yield (np.stack([ids[i:i + T] for i in idx]),
               np.stack([ids[i + 1:i + 1 + T] for i in idx]))


def rhyme_ok(tokens):
    """4 句诗：第 2、4 句末字是否同韵部。"""
    lines, cur = [], []
    for t in tokens:
        if t == SEP:
            if cur:
                lines.append(cur)
            cur = []
        else:
            cur.append(t)
    if len(lines) < 2:
        return False
    if len(lines) < 4:
        return False
    # 押韵规则是"偶句押韵"：第 2 句与第 4 句（下标 -3 与 -1）
    a, b = lines[-3][-1][-1], lines[-1][-1][-1]      # token 可能是双字词，取末字
    return CHAR2RHYME.get(a) is not None and CHAR2RHYME.get(a) == CHAR2RHYME.get(b)


def ngrams(tokens, n=5):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def overlap(tokens, train_set, n=5):
    g = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not g:
        return 0.0
    return sum(1 for x in g if x in train_set) / len(g)


class BigramSampler:
    """2-gram 基线：只按"上一个字"的条件分布采样。它天然看不见押韵。"""

    def __init__(self, ids, V):
        self.V = V
        self.rows = {}
        for a, b in zip(ids[:-1], ids[1:]):
            row = self.rows.setdefault(int(a), np.ones(V))
            row[int(b)] += 1
        self.uni = np.ones(V)
        for b in ids:
            self.uni[b] += 1
        self.uni /= self.uni.sum()

    def sample(self, start, n, rng, temp=1.0):
        ids = list(start)
        out = []
        for _ in range(n):
            p = self.rows.get(int(ids[-1]), self.uni)
            z = np.log(p / p.sum()) / max(temp, 1e-6)
            q = np.exp(z - z.max())
            q /= q.sum()
            nxt = int(rng.choice(len(q), p=q))
            out.append(nxt)
            ids.append(nxt)
        return out


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--poems", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-gen", type=int, default=16)      # 一首诗 = 16 个 token
    ap.add_argument("--n-eval", type=int, default=40)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E10 写诗")
    os.makedirs(OUT, exist_ok=True)

    L = 16                                    # 每首 4 句 × 4 token（词+词+末字+分隔符）
    rows_tok = [poem(rng) for _ in range(args.poems)]
    arr = np.stack([to_ids(t) for t in rows_tok])
    n_tr = int(len(arr) * 0.9)
    tr_arr, te_arr = arr[:n_tr], arr[n_tr:]
    ids = arr.reshape(-1)
    tr = tr_arr.reshape(-1)
    train5 = ngrams([VOCAB[i] for i in tr], 5)
    print("=" * 70)
    print(f"合成五言四句 {args.poems} 首，{len(ids)} 个 token，词表 {len(VOCAB)} 类"
          f"（分隔符 + {len(FILL)} 通用字 + 48 韵字 + 20 双字词）")
    print(f"一首诗 = {L} 个 token（4 句 ×（词+词+末字+分隔符））")
    print(f"押韵的随机基线 = 1/4 = 0.25（选对韵部）")

    lm0 = CharLM(len(VOCAB), 4, np.random.default_rng(1))
    Xg = np.random.default_rng(2).integers(0, len(VOCAB), (2, 5))
    Yg = np.random.default_rng(3).integers(0, len(VOCAB), (2, 5))
    def f(x):
        lm0.lstm.Wx = x
        return lm0.loss_and_grad(Xg, Yg), lm0.lstm.dWx
    worst, ok_gc = gradcheck(f, lm0.lstm.Wx.copy(), n_check=6)
    print(f"端到端梯度检查（loss → dWx）：相对误差 {worst:.2e} → {'通过' if ok_gc else '不通过'}")

    import time
    t0 = time.time()
    lm = CharLM(len(VOCAB), args.hidden, rng)
    opt = Adam(lm.params(), lr=0.02)
    last = 0.0
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        for X, Y in poem_batches(tr_arr, 32, rng):
            opt.zero_grad()
            tot += lm.loss_and_grad(X, Y)
            opt.step()
            nb += 1
        last = tot / max(nb, 1)
        if (ep + 1) % 4 == 0:
            print(f"  epoch {ep + 1:>2}/{args.epochs}  训练 NLL {last:.4f}  "
                  f"困惑度 {np.exp(last):.2f}  ({time.time() - t0:.0f}s)")

    # ---- A/B：温度扫描：重合率 / 熵 / 押韵率 ----
    print("-" * 70)
    print(f"温度扫描（每档生成 {args.n_eval} 首，都从同一个开头起）")
    start = to_ids([WORDS[0]])
    rows = []
    for T_ in (0.3, 1.0, 1.8):
        ov, rh, en, samples = [], [], [], []
        for _ in range(args.n_eval):
            gen = lm.sample(start, args.n_gen - 1, rng, temp=T_, window=args.n_gen)
            t = [VOCAB[start[0]]] + [VOCAB[i] for i in gen]
            samples.append(t)
            ov.append(overlap(t, train5))
            rh.append(rhyme_ok(t))
            en.append(entropy(np.bincount(gen, minlength=len(VOCAB))))
        rows.append((T_, float(np.mean(ov)), float(np.mean(rh)), float(np.mean(en))))
        print(f"  T={T_:<4} 5-gram 重合率 {rows[-1][1]:.1%}   押韵率 {rows[-1][2]:.0%}   "
              f"字符熵 {rows[-1][3]:.3f}")
        if T_ == 1.0:
            print(f"    样例：{decode([start[0]] + gen)}")

    # ---- B 的对照组：2-gram 采样 ----
    big = BigramSampler(tr, len(VOCAB))
    rh_b, ov_b = [], []
    for _ in range(args.n_eval):
        gen = big.sample(start, args.n_gen - 1, rng, temp=1.0)
        t = [VOCAB[start[0]]] + [VOCAB[i] for i in gen]
        rh_b.append(rhyme_ok(t))
        ov_b.append(overlap(t, train5))
    print(f"  对照 2-gram  5-gram 重合率 {np.mean(ov_b):.1%}   押韵率 {np.mean(rh_b):.0%}")
    print(f"    样例：{decode([start[0]] + big.sample(start, args.n_gen - 1, rng, temp=1.0))}")
    print("  为什么押韵是分水岭：押韵要记住**上一句末字属于哪个韵部**，那是 10 个字符以前的事。")
    print("  2-gram 的条件变量只有 1 个字，它在原理上就不可能押韵；LSTM 的 cell state 可以。")

    # ---- 存一份成诗 ----
    gen = lm.sample(start, args.n_gen - 1, rng, temp=0.5, window=args.n_gen)
    text = decode([start[0]] + gen).replace(SEP, "\n")
    path = os.path.join(OUT, "e10_poem.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("T=0.5 生成（合成语料，不是古诗）：\n" + text + "\n")
    print("-" * 70)
    print(f"T=0.5 的成诗（已存 {path}）：")
    for line in text.split("\n"):
        print("    " + line)

    print("-" * 70)
    rh_lstm = rows[1][2]
    g.add("BPTT 通过端到端梯度检查", ok_gc, f"相对误差 {worst:.1e}")
    g.le("训练 NLL 收敛到 3.0 以下", last, 3.0, fmt="{:.3f}")
    g.ge("LSTM 在 T=1.0 时押韵率 ≥ 55%", rh_lstm, 0.55, fmt="{:.0%}")
    g.le("2-gram 的押韵率 ≤ 40%（它看不见跨句韵部）", float(np.mean(rh_b)), 0.40, fmt="{:.0%}")
    g.ge("LSTM 押韵率比 2-gram 至少高 20 个百分点", rh_lstm - float(np.mean(rh_b)), 0.20, fmt="{:+.0%}")
    g.ge("T=0.3 时 5-gram 重合率 ≥ 40%（低温度=在背）", rows[0][1], 0.40, fmt="{:.1%}")
    g.add("温度升高 → 字符熵单调上升",
          rows[0][3] < rows[1][3] < rows[2][3], " < ".join(f"{r[3]:.2f}" for r in rows))
    g.add("温度升高 → 5-gram 重合率单调下降（从背到编）",
          rows[0][1] > rows[1][1] > rows[2][1], " > ".join(f"{r[1]:.1%}" for r in rows))
    g.add("成诗已写出", os.path.exists(path) and os.path.getsize(path) > 10, path)
    g.exit()


if __name__ == "__main__":
    main()
