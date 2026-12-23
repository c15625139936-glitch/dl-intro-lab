# -*- coding: utf-8 -*-
"""dlkit.metrics —— 只放"会被误用"的指标。

accuracy 是这门课最危险的指标：它在不平衡数据上会把"全猜多数类"包装成 80% 的表现。
所以每个 lab 都同时打印 accuracy 和 macro-F1，并且都跟一个"什么都不学"的基线比。
"""
import numpy as np


def accuracy(y, pred):
    return float((np.asarray(y) == np.asarray(pred)).mean())


def confusion(y, pred, k=None):
    y, pred = np.asarray(y), np.asarray(pred)
    k = k or int(max(y.max(), pred.max())) + 1
    m = np.zeros((k, k), dtype=int)
    for a, b in zip(y, pred):
        m[a, b] += 1
    return m


def macro_f1(y, pred, k=None):
    m = confusion(y, pred, k)
    k = m.shape[0]
    f1s = []
    for c in range(k):
        tp = m[c, c]
        fp = m[:, c].sum() - tp
        fn = m[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(((a - b) ** 2).mean()))


def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).mean())


def recall_at_k(score, seen, k):
    """score: (U,I) 打分矩阵；seen: 每行该被推出来的 item 集合（list of set）"""
    topk = np.argsort(-score, axis=1)[:, :k]
    hit = [len(set(topk[u].tolist()) & seen[u]) > 0 for u in range(score.shape[0])]
    return float(np.mean(hit))


def ndcg_at_k(score, seen, k):
    topk = np.argsort(-score, axis=1)[:, :k]
    vals = []
    for u in range(score.shape[0]):
        dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(topk[u]) if it in seen[u])
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(seen[u]), k)))
        vals.append(dcg / ideal if ideal else 0.0)
    return float(np.mean(vals))


def js_div(p, q, eps=1e-12):
    p = np.asarray(p, float) + eps
    q = np.asarray(q, float) + eps
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def entropy(p, eps=1e-12):
    p = np.asarray(p, float) + eps
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


def perplexity(nll):
    return float(np.exp(nll))


def r2(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot else 0.0
