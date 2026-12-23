#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E01 · 1.1 机器学习的类型，以及在何时使用机器学习

课程这一节回答了"什么时候该用 ML"。这是整门课最被低估的一节 —— 因为绝大多数人学完
深度学习之后，会拿神经网络去打一个规则三行就能写对的问题。

所以这里不讲概念，只做一次对照实验：

  任务 A「订单是否需要人工审核」：规则明确（金额 > 1000 或 风险分 > 0.7）。
      —— 规则准确率应该是满分；ML 只能逼近它，而且会错几个。
  任务 B「这条评论是不是投诉」：规则写在纸上是"有抱怨词就算投诉"，但"不退款我就投诉你们"
      这种句子规则会翻车。 —— 规则准确率明显掉，ML 才能补上。

结论的形状是：**ML 的适用条件是"规则写不出来"，不是"规则写起来麻烦"。**

用法：
    python3 scripts/e01_when_ml.py
    python3 scripts/e01_when_ml.py --seed 7 --n 600
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.nn import MLP, Adam, ce_loss, minibatch
from dlkit.metrics import accuracy, macro_f1, confusion
from dlkit.gates import Gates


# ---------------- 任务 A：规则清晰的表数据 ----------------

def task_a(n, rng):
    """标签由规则产生：amount>1000 或 risk>0.7 -> 1。特征里另有两个纯噪声列。"""
    amount = rng.gamma(2.0, 500.0, n)          # 右偏，贴近真实金额
    risk = rng.random(n)
    noise1 = rng.normal(size=n)
    noise2 = rng.integers(0, 5, n).astype(float)
    y = ((amount > 1000) | (risk > 0.7)).astype(int)
    X = np.stack([np.log1p(amount), risk, noise1, noise2], axis=1)
    return X, y, amount, risk


def rule_a(amount, risk):
    return ((amount > 1000) | (risk > 0.7)).astype(int)


# ---------------- 任务 B：规则写不出来的文本 ----------------

POS_CTX = ["不退款我就", "再不处理我", "第三次了还", "你们客服一直", "必须给我"]
NEG_CTX = ["谢谢你们", "已经解决了", "客服很耐心", "物流很快", "下次还来"]
NEG_CORE = ["投诉", "差评", "退钱", "生气", "垃圾", "失望"]
POS_CORE = ["满意", "好用", "推荐", "及时", "喜欢", "靠谱"]


def task_b(n, rng):
    """真正决定标签的是"上下文 + 极性词"的组合，而不是关键词出现。

    投诉句：负面词 + 投诉语气；其中 30% 混进"满意"（反讽："满意个鬼"）。
    非投诉句：正面词 + 好评语气；其中 30% 混进"投诉"（"我不投诉，只是提个建议"）。
    于是"出现负面词就算投诉"这条规则，必然有约 30% 的误报 —— 它丢掉了上下文。
    """
    docs, y = [], []
    for _ in range(n):
        is_complaint = rng.random() < 0.5
        if is_complaint:
            ctx = POS_CTX[rng.integers(0, len(POS_CTX))]
            pool = NEG_CORE
            extra = "满意" if rng.random() < 0.30 else None
        else:
            ctx = NEG_CTX[rng.integers(0, len(NEG_CTX))]
            pool = POS_CORE
            extra = "投诉" if rng.random() < 0.30 else None
        words = [pool[rng.integers(0, len(pool))] for _ in range(int(rng.integers(1, 3)))]
        if extra:
            words.append(extra)
        rng.shuffle(words)
        # 8% 的样本带上无关寒暄：真实语料里总有噪声，模型不该因为噪声拿到 100%
        tail = "嗯啊亲在吗" if rng.random() < 0.08 else ""
        docs.append(ctx + "".join(words) + tail)
        y.append(int(is_complaint))
    y = np.array(y)
    # 5% 的标注是错的（真实标注团队的一致率也不是 100%）。
    # 这条噪声决定了任何模型的天花板：最好也就是 95% 左右。
    flip = rng.random(n) < 0.05
    y[flip] = 1 - y[flip]
    return docs, y


def rule_b(docs):
    """纸上规则：出现负面关键词就是投诉。注意它把上下文完全丢掉了。"""
    bad = set(NEG_CORE)
    out = []
    for d in docs:
        # 去掉"不投诉"这种否定，规则没有那么聪明
        out.append(1 if any(w in d for w in bad) else 0)
    return np.array(out)


def embed_b(docs, rng):
    """把文本变成向量：字 1-gram + 2-gram 的哈希词袋（固定维度，免词表）。"""
    D = 256
    X = np.zeros((len(docs), D))
    for i, d in enumerate(docs):
        for L in (1, 2):
            for j in range(len(d) - L + 1):
                g = d[j:j + L]
                h = (hash(g) % 1000003) % D
                X[i, h] += 1.0
        X[i] /= max(1.0, np.linalg.norm(X[i]))
    return X


def train_mlp(X, y, rng, hidden=16, epochs=120, lr=0.02, bs=32):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    m = MLP([X.shape[1], hidden, 2], rng)
    opt = Adam(m.params(), lr=lr, wd=1e-4)
    for ep in range(epochs):
        for b in minibatch(len(y), bs, rng):
            opt.zero_grad()
            loss, g = ce_loss(m.forward(Xn[b]), y[b])
            m.backward(g)
            opt.step()
    return m, Xn, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=600, help="每个任务的样本数")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E01 何时该用 ML")

    print("=" * 70)
    print("任务 A：订单是否需要人工审核（规则：金额>1000 或 风险>0.7）")
    Xa, ya, amount, risk = task_a(args.n, rng)
    rule_pred = rule_a(amount, risk)
    acc_rule = accuracy(ya, rule_pred)
    m, Xn, mu, sd = train_mlp(Xa, ya, rng)
    ml_pred = m.forward(Xn).argmax(1)
    acc_ml = accuracy(ya, ml_pred)
    print(f"  规则准确率 {acc_rule:.4f}    MLP 准确率 {acc_ml:.4f}   "
          f"（MLP 参数量 {m.n_params}）")

    print("-" * 70)
    print("任务 B：这条评论是不是投诉（规则：出现负面关键词就算投诉）")
    docs, yb = task_b(args.n, rng)
    pr = rule_b(docs)
    Xb = embed_b(docs, rng)
    mb, Xbn, mu2, sd2 = train_mlp(Xb, yb, rng, hidden=24, epochs=160)
    pb = mb.forward(Xbn).argmax(1)
    print(f"  规则：acc {accuracy(yb, pr):.4f}  macro-F1 {macro_f1(yb, pr):.4f}")
    print(f"  MLP ：acc {accuracy(yb, pb):.4f}  macro-F1 {macro_f1(yb, pb):.4f}")
    print("  规则混淆矩阵（行=真，列=预测）：")
    print("   ", confusion(yb, pr).tolist())

    print("-" * 70)
    g.ge("A 规则在明规则任务上满分", acc_rule, 0.999)
    g.le("A MLP 不可能超过规则", acc_ml, acc_rule + 1e-9)
    g.ge("B MLP 的 macro-F1 优势", macro_f1(yb, pb) - macro_f1(yb, pr), 0.08,
         fmt="{:+.4f}")
    g.le("B MLP 被标注噪声压住（天花板≈0.95）", accuracy(yb, pb), 0.98)
    g.le("B 规则会把多少非投诉判成投诉",
         float(((pr == 1) & (yb == 0)).sum()) / max(1, int((yb == 0).sum())), 0.45)

    print("-" * 70)
    print("判据表：")
    print("  规则能写清 + 数据干净     -> 用规则，别用 ML（A：规则 1.0000，ML 更低）")
    print("  规则写不清 + 有标注       -> 用 ML（B：MLP 靠上下文，规则只看关键词）")
    print("  规则写不清 + 无标注       -> 先做标注 / 弱监督，不是先换模型")
    print("  规则能写清 + 但量太大     -> 用规则做特征，不是让模型重学规则")
    g.exit()


if __name__ == "__main__":
    main()
