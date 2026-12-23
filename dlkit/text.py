# -*- coding: utf-8 -*-
"""dlkit.text —— 中文/英文混排的分词与 TF-IDF（只用 numpy）

课程的 1.3（情感分析）原版用 TFLearn 的 `tflearn.data_utils` 做词袋。这里手写，
因为"词袋到底丢掉了什么"是这个 lab 的核心问题之一（否定词被丢掉，情绪就反了）。
"""
import re
import numpy as np

# 中文按字切（不引入 jieba：0 依赖），英文/数字按词切
_CJK = re.compile(r"[\u4e00-\u9fff]")
_TOK = re.compile(r"[a-zA-Z']+|\d+")


def tokenize(s):
    toks = []
    for ch in s:
        if _CJK.match(ch):
            toks.append(ch)
        else:
            toks.extend(_TOK.findall(ch.lower()))
    return toks


def grams(s, ngram=(1,)):
    """token 序列 -> 1..n gram 列表（用 '|' 连接，避免和字面冲突）。"""
    ts = tokenize(s)
    out = []
    for n in ngram:
        for i in range(len(ts) - n + 1):
            out.append("|".join(ts[i:i + n]) if n > 1 else ts[i])
    return out


def build_vocab(docs, min_df=1, max_vocab=None, ngram=(1,)):
    df = {}
    for d in docs:
        for t in set(grams(d, ngram)):
            df[t] = df.get(t, 0) + 1
    items = [(t, c) for t, c in df.items() if c >= min_df]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if max_vocab:
        items = items[:max_vocab]
    vocab = {t: i for i, (t, _) in enumerate(items)}
    return vocab


def tfidf(docs, vocab=None, idf=None, ngram=(1,)):
    """返回 (X, vocab, idf)。X: (N,V) L2 归一化后的 TF-IDF。

    ngram=(1,2) 时同时用 unigram 和 bigram —— 加 bigram 才能把"不好"当成一个整体，
    这也是 E03 论断 C 的解法（词袋抓不住否定，n-gram 只抓得住"固定的否定短语"）。
    """
    toks = [grams(d, ngram) for d in docs]
    if vocab is None:
        vocab = build_vocab(docs, ngram=ngram)
    N, V = len(docs), len(vocab)
    X = np.zeros((N, V))
    for i, ts in enumerate(toks):
        for t in ts:
            j = vocab.get(t)
            if j is not None:
                X[i, j] += 1.0
    if idf is None:
        df = (X > 0).sum(axis=0)
        idf = np.log((1 + N) / (1 + df)) + 1.0
    X = X * idf
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.clip(nrm, 1e-12, None)
    return X, vocab, idf


def logistic(X, y, rng, lr=0.5, epochs=400, l2=1e-3, class_weight=None):
    """L2 正则的逻辑回归，全批量梯度下降。够小够稳，方便讲"权重=证据"。"""
    N, V = X.shape
    w = np.zeros(V)
    b = 0.0
    y = np.asarray(y, float)
    cw = np.ones(N) if class_weight is None else np.asarray(class_weight, float)
    for _ in range(epochs):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        g = (p - y) * cw / N
        w -= lr * (X.T @ g + l2 * w)
        b -= lr * g.sum()
    return w, b


def predict_logistic(X, w, b):
    return (X @ w + b > 0).astype(int)


def top_weights(w, vocab, k=8):
    inv = {i: t for t, i in vocab.items()}
    order = np.argsort(w)
    return [(inv[j], float(w[j])) for j in list(order[:k]) + list(order[-k:][::-1])]
