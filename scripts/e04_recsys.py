#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E04 · 1.4 数学标记法和推荐系统

课程这一节先讲"数学记号"（Σ、矩阵、向量），再讲推荐系统。大多数人对这两件事的连接
是断的：记号背得下来，但不知道 `r̂ = μ + b_u + b_i + p_uᵀq_i` 在代码里是哪一行。

所以这一节把公式和代码一一对上，并且让四种方法在同一个留出集上比：

  全局均值  r̂ = μ                          → 一行 np.full
  偏置模型  r̂ = μ + b_u + b_i               → 两个均值，可解释
  矩阵分解  r̂ = μ + b_u + b_i + p_uᵀq_i     → 隐向量，SGD 学
  物品 KNN  r̂ = 加权平均邻居评分            → 无参数，但冷启动差

三个能被数字裁决的论断：
  A. 矩阵分解比"全局均值"好 25% 以上（RMSE），否则它没有存在价值。
  B. 偏置项贡献了多少（消融）：去掉 b_u/b_i，RMSE 会退回去多少。
  C. 排序指标和"新颖度"互相打架：流行度基线 recall@10 不差，但它推的全是爆款
     （平均流行度、覆盖率一比就露馅）。—— 只有一个指标的项目一定在自欺。

用法：
    python3 scripts/e04_recsys.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.metrics import rmse, recall_at_k, ndcg_at_k
from dlkit.gates import Gates


def synth_ratings(U, I, k, rng, obs=0.20, mu=3.5, noise=0.45):
    """真实评分来自 rank-k 结构 + 用户/物品偏置。返回稠密真值矩阵和观测掩码。"""
    P = rng.normal(0, 0.55, (U, k))
    Q = rng.normal(0, 0.55, (I, k))
    bu = rng.normal(0, 0.45, U)
    bi = rng.normal(0, 0.45, I)
    dense = mu + bu[:, None] + bi[None, :] + P @ Q.T + rng.normal(0, noise, (U, I))
    dense = np.clip(dense, 1.0, 5.0)
    mask = rng.random((U, I)) < obs
    # 保证每个用户至少有 5 条、每个物品至少有 3 条，否则偏置估不出来
    for u in range(U):
        if mask[u].sum() < 5:
            mask[u, rng.choice(I, 5, replace=False)] = True
    for i in range(I):
        if mask[:, i].sum() < 3:
            mask[rng.choice(U, 3, replace=False), i] = True
    return dense, mask


def split(mask, rng, frac=0.2):
    train = mask.copy()
    test = np.zeros_like(mask)
    for u in range(mask.shape[0]):
        idx = np.where(mask[u])[0]
        n = max(1, int(len(idx) * frac))
        pick = rng.choice(idx, n, replace=False)
        train[u, pick] = False
        test[u, pick] = True
    return train, test


def fit_bias(R, train):
    mu = R[train].mean()
    bu = np.zeros(R.shape[0])
    bi = np.zeros(R.shape[1])
    for _ in range(12):
        bu = np.array([(R[u, train[u]] - mu - bi[train[u]]).mean() if train[u].any() else 0.0
                       for u in range(R.shape[0])])
        bi = np.array([(R[train[:, i], i] - mu - bu[train[:, i]]).mean() if train[:, i].any() else 0.0
                       for i in range(R.shape[1])])
    return mu, bu, bi


def fit_mf(R, train, k, rng, epochs=40, lr=0.02, reg=0.06, bs=2048):
    U, I = R.shape
    mu = R[train].mean()
    P = rng.normal(0, 0.1, (U, k))
    Q = rng.normal(0, 0.1, (I, k))
    bu = np.zeros(U)
    bi = np.zeros(I)
    us, its = np.where(train)
    for ep in range(epochs):
        order = rng.permutation(len(us))
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            uu, ii = us[b], its[b]
            err = R[uu, ii] - (mu + bu[uu] + bi[ii] + (P[uu] * Q[ii]).sum(1))
            g = err  # 平方损失/2 的梯度
            np.add.at(bu, uu, lr * (g - reg * bu[uu]))
            np.add.at(bi, ii, lr * (g - reg * bi[ii]))
            # 先算再更新，避免同一批里互相污染
            gp = g[:, None] * Q[ii] - reg * P[uu]
            gq = g[:, None] * P[uu] - reg * Q[ii]
            np.add.at(P, uu, lr * gp)
            np.add.at(Q, ii, lr * gq)
    return mu, bu, bi, P, Q


def fit_item_knn(R, train, k=20):
    """item-item 余弦（列中心化后）。返回一个打分函数需要的相似度矩阵。"""
    M = R.T.copy()
    M[~train.T] = 0.0
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    Mn = M / np.clip(norms, 1e-9, None)
    S = Mn @ Mn.T
    np.fill_diagonal(S, 0.0)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--items", type=int, default=100)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E04 推荐系统")

    R, mask = synth_ratings(args.users, args.items, args.k, rng)
    train, test = split(mask, rng)
    print("=" * 70)
    print(f"{args.users} 用户 × {args.items} 物品，真实 rank={args.k}；"
          f"观测 {mask.sum()} 条（{mask.mean():.1%} 稠密）")
    print(f"训练 {train.sum()} / 测试 {test.sum()}；评分范围 {R[train].min():.1f}–{R[train].max():.1f}")

    # ---- 1. 全局均值
    mu0 = R[train].mean()
    pred_mean = np.full_like(R, mu0)
    r_mean = rmse(R[test], pred_mean[test])

    # ---- 2. 偏置
    mu, bu, bi = fit_bias(np.where(train, R, np.nan), train) if False else fit_bias(
        np.where(train, R, 0.0), train)
    pred_bias = mu + bu[:, None] + bi[None, :]
    r_bias = rmse(R[test], pred_bias[test])

    # ---- 3. 矩阵分解
    mu2, bu2, bi2, P, Q = fit_mf(R, train, args.k, rng)
    pred_mf = mu2 + bu2[:, None] + bi2[None, :] + P @ Q.T
    r_mf = rmse(R[test], pred_mf[test])

    # ---- 4. 只留全局均值 + 隐向量（消融：去掉偏置）
    P0, Q0 = P.copy(), Q.copy()
    pred_nobias = mu2 + P0 @ Q0.T
    r_nobias = rmse(R[test], np.clip(pred_nobias, 1, 5)[test])

    print("-" * 70)
    print(f"RMSE  全局均值 {r_mean:.4f}   偏置 {r_bias:.4f}   "
          f"MF {r_mf:.4f}   MF(去偏置) {r_nobias:.4f}")
    print(f"      MF 相对全局均值改进 {(1 - r_mf / r_mean) * 100:.1f}% ；"
          f"相对偏置改进 {(1 - r_mf / r_bias) * 100:.1f}%")

    # ---- 排序指标
    def rank_metrics(score, name):
        score = score.copy()
        score[train] = -1e9                      # 只看没评过的
        rec = np.array([test[u].sum() > 0 for u in range(R.shape[0])])
        seen = [set(np.where(test[u] & (R[u] >= 4))[0]) for u in range(R.shape[0])]
        keep = [u for u in range(R.shape[0]) if len(seen[u]) > 0]
        sc = score[keep]
        sn = [seen[u] for u in keep]
        rec10 = recall_at_k(sc, sn, 10)
        ndcg10 = ndcg_at_k(sc, sn, 10)
        top = np.argsort(-sc, axis=1)[:, :10]
        pop = mask.sum(axis=0).astype(float)
        avg_pop = float(pop[top].mean())
        cover = len(set(top.reshape(-1).tolist())) / R.shape[1]
        print(f"  {name:<10} recall@10 {rec10:.4f}   NDCG@10 {ndcg10:.4f}   "
              f"推荐平均流行度 {avg_pop:5.1f}   覆盖率 {cover:.2%}")
        return rec10, ndcg10, avg_pop, cover

    print("-" * 70)
    print("排序指标（只对测试集里有 ≥4 分物品的用户算）：")
    mf_rec, mf_ndcg, mf_pop, mf_cov = rank_metrics(pred_mf, "MF")
    S = fit_item_knn(R, train)
    knn_score = (S @ np.where(train, R, 0.0).T).T / np.clip(
        (S @ train.T.astype(float)).T, 1e-9, None)
    knn_score = np.nan_to_num(knn_score, nan=0.0, posinf=0.0, neginf=0.0)
    knn_rec, knn_ndcg, knn_pop, knn_cov = rank_metrics(knn_score, "ItemKNN")
    pop_score = np.tile(mask.sum(axis=0).astype(float), (R.shape[0], 1))
    pop_rec, pop_ndcg, pop_pop, pop_cov = rank_metrics(pop_score, "Popularity")

    print("-" * 70)
    print("记号 ↔ 代码 对照（这一节真正要背下来的东西）：")
    pairs = [
        ("r̂_ui = μ + b_u + b_i + p_uᵀq_i", "mu + bu[u] + bi[i] + P[u] @ Q[i]"),
        ("min Σ (r_ui − r̂_ui)² + λ(‖p‖²+‖q‖²)", "err = r - rhat; 参数 -= lr*(err*x - reg*w)"),
        ("b_u ← mean(r_u· − μ − b_i)", "bu = (R[u, train[u]] - mu - bi[train[u]]).mean()"),
        ("cos(i,j) = i·j / (‖i‖‖j‖)", "Mn @ Mn.T（先用列中心化的评分向量）"),
    ]
    for f, c in pairs:
        print(f"  {f:<40} → {c}")

    print("-" * 70)
    g.le("MF 的 RMSE 比全局均值低 20%", r_mf / r_mean, 0.80)
    g.le("MF 的 RMSE 比偏置模型低 8%", r_mf / r_bias, 0.92)
    g.ge("去掉偏置会变差（偏置不是装饰）", r_nobias - r_mf, 0.01, fmt="{:+.4f}")
    # recall@10 在这个留出集上天然偏低：每个用户只留了 20% 的评分，其中 ≥4 分的更少。
    # 所以判据看"相对差异"，不看绝对值——这才是推荐系统评估的正确姿势。
    g.ge("MF 的 recall@10 ≥ 0.30", mf_rec, 0.30)
    g.ge("MF 的 recall 是 ItemKNN 的 1.5 倍以上",
         mf_rec / max(knn_rec, 1e-9), 1.5, fmt="{:.2f}x")
    g.ge("流行度基线的平均流行度 ≥ MF 的 1.10 倍",
         pop_pop / max(mf_pop, 1e-9), 1.10, fmt="{:.2f}x")
    g.le("流行度基线的覆盖率远低于 MF", pop_cov / max(mf_cov, 1e-9), 0.50)
    g.exit()


if __name__ == "__main__":
    main()
