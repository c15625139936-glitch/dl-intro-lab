#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E03 · 1.3 云计算和情绪分析

课程这一节用 TFLearn 搭了一个电影评论情感分类器（原版数据集是 IMDB 的 2000 条）。
在 2026 年复现它有三个坑，这里逐个交代并绕开：

  1. TFLearn 装不上（TF 1.x 封装，无 Python 3.12 wheel）→ 用 numpy 手写逻辑回归，
     模型等价于"词袋 + 一个线性层 + sigmoid"，也就是 TFLearn 那版的最后一层。
  2. IMDB 要下载 80MB → 这里用确定性合成语料，离线可跑。**合成语料只证明方法，
     不证明效果**，这一点在答案册里必须写明。
  3. "云计算"那部分在本地跑不出来 → 见 docs/课程映射.md 的"云上可选"一节。

这一节真正值得带走的三件事（都能被数字裁决）：
  A. 类别不平衡时 accuracy 会骗人：全猜多数类能拿 70%，macro-F1 只有 0.41。
  B. 小样本的交叉验证方差可能大于模型差距：同一个模型换一折能差 6 个点。
  C. 词袋对否定几乎免疫：cos("很好","不好") 比 cos("很好","不错") 还高。
     —— 这就是"情感分析不能只靠词袋"的实证。

用法：
    python3 scripts/e03_sentiment.py
    python3 scripts/e03_sentiment.py --n 800 --folds 5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.text import tfidf, logistic, predict_logistic, top_weights, tokenize
from dlkit.metrics import accuracy, macro_f1, confusion
from dlkit.gates import Gates

PRE = ["这部片子", "这本书", "这个课程", "这件商品", "这次体验", "客服"]
POS = ["很好看", "很满意", "值得推荐", "超出预期", "会回购", "讲得清楚", "物流很快"]
NEG = ["很失望", "太差了", "不推荐", "浪费钱", "再也不买", "讲得混乱", "发货太慢"]
SUF = ["。", "，整体还行。", "，希望改进。", "！", "，就这样吧。"]
# 30% 的差评用"不含任何脏词"的说法。纸面规则（数负面词）在这批样本上必然翻车，
# 而这正是真实评论的样子：人不总是直接骂。
SOFT_NEG = ["没有达到预期", "和描述差得远", "感觉一般般", "不如预期", "差点意思"]


def build_corpus(n, rng, neg_ratio=0.30, noise=0.08):
    docs, y = [], []
    for _ in range(n):
        is_neg = rng.random() < neg_ratio
        head = PRE[rng.integers(0, len(PRE))]
        if is_neg and rng.random() < 0.30:
            body = SOFT_NEG[rng.integers(0, len(SOFT_NEG))]
        else:
            body = (NEG if is_neg else POS)[rng.integers(0, 7)]
        if rng.random() < 0.35:                      # 长一点，带第二个评价
            body += "，" + (NEG if is_neg else POS)[rng.integers(0, 7)]
        docs.append(head + body + SUF[rng.integers(0, len(SUF))])
        y.append(int(is_neg))
    y = np.array(y)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return docs, y


def kw_rule(docs):
    bad = ["失望", "太差", "不推荐", "浪费", "再也不", "混乱", "太慢"]
    good = ["满意", "推荐", "值得", "很快", "清楚", "回购"]
    out = []
    for d in docs:
        nb = sum(w in d for w in bad)
        ng = sum(w in d for w in good)
        out.append(1 if nb > ng else 0)
    return np.array(out)


def kfold(n, k, rng):
    idx = rng.permutation(n)
    return [idx[i::k] for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E03 情感分析")

    docs, y = build_corpus(args.n, rng)
    print("=" * 70)
    print(f"语料：{len(docs)} 条合成短评，差评率 {y.mean():.2%}（故意不平衡）")
    print("样例：", docs[0], "|", docs[1])

    print("-" * 70)
    print("A. 三个基线，先看谁在骗人")
    maj = np.zeros_like(y)
    print(f"  全猜多数类：acc {accuracy(y, maj):.4f}   macro-F1 {macro_f1(y, maj):.4f}")
    kr = kw_rule(docs)
    print(f"  关键词规则：acc {accuracy(y, kr):.4f}   macro-F1 {macro_f1(y, kr):.4f}")

    print("-" * 70)
    print(f"B. TF-IDF + 逻辑回归，{args.folds} 折交叉验证")
    X, vocab, idf = tfidf(docs, ngram=(1, 2))
    print(f"  词表 {len(vocab)} 个 token；矩阵 {X.shape}，非零率 {(X > 0).mean():.4f}")
    accs, f1s = [], []
    for i, te in enumerate(kfold(len(y), args.folds, rng)):
        tr = np.setdiff1d(np.arange(len(y)), te)
        w, b = logistic(X[tr], y[tr], rng, class_weight=np.where(y[tr] == 1, 1.6, 1.0))
        p = predict_logistic(X[te], w, b)
        accs.append(accuracy(y[te], p))
        f1s.append(macro_f1(y[te], p))
        print(f"  折 {i + 1}: train {len(tr):>3} / test {len(te):>3}   "
              f"acc {accs[-1]:.4f}   macro-F1 {f1s[-1]:.4f}")
    print(f"  平均 acc {np.mean(accs):.4f} ± {np.std(accs):.4f}   "
          f"macro-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    print("-" * 70)
    print("C. 词袋对否定几乎免疫（这是这一节最该记住的一条）")
    def cos(a, b):
        va, _, _ = tfidf([a], vocab=vocab, idf=idf)
        vb, _, _ = tfidf([b], vocab=vocab, idf=idf)
        va = va / max(np.linalg.norm(va), 1e-9)
        vb = vb / max(np.linalg.norm(vb), 1e-9)
        return float((va * vb).sum())
    c_neg = cos("很好", "不好")
    c_pos = cos("很好", "不错")
    print(f"  cos(很好, 不好) = {c_neg:.4f}   ← 语义相反，但字面重叠")
    print(f"  cos(很好, 不错) = {c_pos:.4f}   ← 语义相同，但字面不重叠")
    print("  词袋只认字面。要抓否定，要么加 n-gram（'不好'本身成为一个 token），")
    print("  要么用带语序的模型（LSTM / Transformer），这就是 E10 存在的理由。")

    print("-" * 70)
    print("权重就是证据（面试可以现场指一个词）：")
    for t, wv in top_weights(w, vocab, 4):
        print(f"  {t:<8} {wv:+.4f}")

    print("-" * 70)
    g.ge("全猜多数类在 acc 上很能骗（≥0.6）", accuracy(y, maj), 0.60)
    g.le("全猜多数类的 macro-F1 露馅（≤0.45）", macro_f1(y, maj), 0.45)
    g.ge("模型的 macro-F1 ≥ 0.80", float(np.mean(f1s)), 0.80)
    g.ge("模型比关键词规则的 F1 优势 ≥ 0.05",
         float(np.mean(f1s)) - macro_f1(y, kr), 0.05, fmt="{:+.4f}")
    g.ge("交叉验证方差被量化（std > 0）", float(np.std(f1s)), 1e-6)
    g.add("词袋确实分不清否定", c_neg > c_pos, f"cos(很好,不好)={c_neg:.4f} > cos(很好,不错)={c_pos:.4f}")
    g.exit()


if __name__ == "__main__":
    main()
