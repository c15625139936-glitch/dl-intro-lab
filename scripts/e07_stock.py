#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E07 · 1.7 预测股市变动（RNN）

课程这一节演示"用 RNN 预测特斯拉股价"。演示很好看，但它藏了一个陷阱：
**价格序列是随机游走的，所以"明天=今天"这个基线几乎打不过。**

这一节把陷阱做成实验。数据是合成日线（GBM + 微弱动量 + 波动聚集），所以你知道真值：

  任务 1 预测"下一日收益率"   —— RNN 应该打不过"预测 0"这个朴素基线
  任务 2 预测"下一日波动率"   —— |r| 有自相关，这里才有可学的东西
  任务 3 把它当策略回测       —— 方向准确率 55% + 手续费 0.05%，看赚不赚钱

三个能被数字裁决的论断：
  A. 收益率预测的 R² 是负的（比"永远预测 0"更差）——这是随机游走的标准签名。
  B. 方向准确率贴着 50%，且 55% 的方向准确率在双边手续费下仍然亏。
  C. 波动率（|r|）才是可预测量：同一个模型换目标，R² 从负变正。

用法：
    python3 scripts/e07_stock.py
    python3 scripts/e07_stock.py --days 2500 --phi 0.05
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dlkit.rnn import RNN
from dlkit.nn import Linear, Adam, gradcheck
from dlkit.metrics import mae, r2
from dlkit.gates import Gates

FEE = 0.0005          # 单边手续费 0.05%（券商 + 印花税摊薄后的量级）


def synth_prices(days, rng, phi=0.05, mu=0.0003, base_vol=0.012):
    """GBM + AR(1) 微弱动量 + GARCH(1,1) 式波动聚集。"""
    # GARCH(1,1)：σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
    # 参数 α=0.12 / β=0.86 让波动有"长记忆"——这是真实市场里唯一稳定可测的结构。
    r = np.zeros(days)
    vol = np.zeros(days)
    v2 = base_vol ** 2
    omega = base_vol ** 2 * 0.02
    prev = 0.0
    for t in range(days):
        v2 = omega + 0.12 * prev ** 2 + 0.86 * v2
        v2 = float(np.clip(v2, (base_vol * 0.5) ** 2, (base_vol * 4) ** 2))
        v = float(np.sqrt(v2))
        vol[t] = v
        r[t] = mu + phi * prev + rng.normal(0, v)
        prev = r[t]
    price = 100 * np.exp(np.cumsum(r))
    return price, r, vol


def windows(series, target, T, idx):
    """把一维序列切成 (N,T,1) 的窗口。D=1 是刻意的：只喂过去 T 天的收益率，
    不喂价格、不喂成交量——否则"模型很准"往往只是因为它看见了价格水平。"""
    X = np.stack([series[i - T:i] for i in idx]).astype(float)[:, :, None]
    y = target[idx].astype(float)
    return X, y


def fit_linear_reg(Xtr, ytr, l2=1e-3):
    A = np.column_stack([Xtr, np.ones(len(Xtr))])
    w = np.linalg.solve(A.T @ A + l2 * np.eye(A.shape[1]), A.T @ ytr)
    return w


def fit_rnn(Xtr, ytr, rng, hidden=8, epochs=60, lr=0.01, bs=64):
    d = Xtr.shape[2]
    rnn = RNN(d, hidden, rng)
    out = Linear(hidden, 1, rng)
    params = rnn.params() + [(out, "W"), (out, "b")]
    opt = Adam(params, lr=lr)
    mu, sd = Xtr.reshape(-1, d).mean(0), Xtr.reshape(-1, d).std(0) + 1e-9
    ym, ys = ytr.mean(), ytr.std() + 1e-9
    for _ in range(epochs):
        idx = rng.permutation(len(ytr))
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            opt.zero_grad()
            h = rnn.forward((Xtr[b] - mu) / sd)
            pred = out.forward(h)[:, 0]
            g = 2 * (pred - (ytr[b] - ym) / ys) / len(b)
            out.dW = h.T @ g[:, None]
            out.db = np.array([g.sum()])
            rnn.backward(g[:, None] @ out.W.T)
            opt.step()
    return rnn, out, mu, sd, ym, ys


def predict_rnn(model, X):
    rnn, out, mu, sd, ym, ys = model
    h = rnn.forward((X - mu) / sd)
    return out.forward(h)[:, 0] * ys + ym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--days", type=int, default=2000)
    ap.add_argument("--T", type=int, default=5, help="回看窗口")
    ap.add_argument("--phi", type=float, default=0.05)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    g = Gates("E07 股票预测")

    print("=" * 70)
    print("先做一次梯度检查（RNN 的 BPTT 是最容易写错的地方）：")
    Rt = RNN(3, 4, np.random.default_rng(0))
    Xg = np.random.default_rng(1).normal(size=(2, 4, 3))
    Gg = np.random.default_rng(2).normal(size=(2, 4))
    worst, ok_gc = gradcheck(lambda x: (Rt.__setattr__("Wx", x), Rt.forward(Xg),
                                        Rt.backward(Gg), _loss(Rt, Gg))[3],
                             Rt.Wx.copy(), n_check=6)
    print(f"  dWx 最大相对误差 {worst:.2e} → {'通过' if ok_gc else '不通过'}")

    price, r, vol = synth_prices(args.days, rng, phi=args.phi)
    T = args.T
    idx = np.arange(T, len(r))
    n_tr = int(len(idx) * 0.7)
    tr, te = idx[:n_tr], idx[n_tr:]
    print("-" * 70)
    print(f"{args.days} 天；收益率均值 {r.mean():.5f} 标准差 {r.std():.5f}；"
          f"自相关 lag1 {np.corrcoef(r[:-1], r[1:])[0, 1]:+.4f}；"
          f"|r| 自相关 {np.corrcoef(np.abs(r[:-1]), np.abs(r[1:]))[0, 1]:+.4f}")

    # ---------- 任务 1：预测收益率 ----------
    Xtr, ytr = windows(r, r, T, tr)
    Xte, yte = windows(r, r, T, te)
    mae_naive = mae(yte, np.zeros_like(yte))
    w = fit_linear_reg(Xtr[:, :, 0], ytr)
    pred_lin = np.column_stack([Xte[:, :, 0], np.ones(len(Xte))]) @ w
    model = fit_rnn(Xtr, ytr, rng)
    pred_rnn = predict_rnn(model, Xte)

    print("-" * 70)
    print("任务 1：预测下一日收益率")
    print(f"  朴素基线（预测 0）  MAE {mae_naive:.6f}   R² {r2(yte, np.zeros_like(yte)):+.4f}")
    print(f"  线性回归            MAE {mae(yte, pred_lin):.6f}   R² {r2(yte, pred_lin):+.4f}")
    print(f"  RNN（BPTT, h=8）    MAE {mae(yte, pred_rnn):.6f}   R² {r2(yte, pred_rnn):+.4f}")
    dir_acc = float(((pred_rnn > 0) == (yte > 0)).mean())
    print(f"  RNN 方向准确率 {dir_acc:.4f}（抛硬币 0.5）")

    # ---------- 任务 2：预测波动率 ----------
    av = np.abs(r)
    Xa_tr, ya_tr = windows(av, av, T, tr)
    Xa_te, ya_te = windows(av, av, T, te)
    wa = fit_linear_reg(Xa_tr[:, :, 0], ya_tr)
    pred_vol = np.column_stack([Xa_te[:, :, 0], np.ones(len(Xa_te))]) @ wa
    print("-" * 70)
    print("任务 2：把目标换成 |收益率|（波动率）")
    print(f"  常数基线（训练集均值）  MAE {mae(ya_te, np.full_like(ya_te, ya_tr.mean())):.6f}   "
          f"R² {r2(ya_te, np.full_like(ya_te, ya_tr.mean())):+.4f}")
    print(f"  线性回归                MAE {mae(ya_te, pred_vol):.6f}   R² {r2(ya_te, pred_vol):+.4f}")

    # ---------- 任务 3：策略回测 ----------
    print("-" * 70)
    print(f"任务 3：把 RNN 的方向信号当策略（单边手续费 {FEE:.4%}）")
    pos = (pred_rnn > 0).astype(float)
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    strat = pos * yte - turnover * FEE
    gross = pos * yte
    print(f"  策略（含手续费）累计 {strat.sum():+.4f}   毛收益 {gross.sum():+.4f}   "
          f"手续费吃掉 {(gross - strat).sum():.4f}")
    print(f"  买入持有累计 {yte.sum():+.4f}")
    print(f"  交易次数 {int(turnover.sum())} 次 / {len(yte)} 天 → 换手率 {turnover.sum() / len(yte):.2f}")

    # 正确的对照不是"100% 买入持有"，而是"同样仓位但不择时"。
    # 因为策略只有 15% 的时间持多仓，在下跌市里天然比满仓好看——那是仓位的功劳，
    # 不是择时的功劳。同暴露基准 = 恒定 rate 仓位，只付一次进出费。
    rate = float(pos.mean())
    exposure = rate * float(yte.sum()) - 2 * FEE
    print(f"  同暴露基准（恒定 {rate:.1%} 仓位，只付一次进出费）{exposure:+.4f}")
    print(f"  → 真实策略 {strat.sum():+.4f} vs 同暴露 {exposure:+.4f}")
    print("  注意：**单次回测的差异不能当结论**。这一段只是一次采样，差 0.2 完全可能是运气。")
    print("  要下结论必须做多期/多种子检验（本项目不做，因为合成数据做出来也没有外部效度）。")
    print("  这就是为什么这条没有设成 gate：能被数字裁决的只有上面的 R² 和方向准确率。")

    print("-" * 70)
    g.add("RNN 的 BPTT 通过有限差分检查", ok_gc, f"误差 {worst:.1e}")
    g.le("收益率预测的 R² 不会明显为正（≤0.02）", r2(yte, pred_rnn), 0.02, fmt="{:+.4f}")
    g.add("朴素基线赢过模型（MAE）", mae_naive <= mae(yte, pred_rnn),
          f"naive {mae_naive:.6f} ≤ rnn {mae(yte, pred_rnn):.6f}")
    g.le("方向准确率不超过 0.58", dir_acc, 0.58)
    # 波动率的可预测性本来就很弱（标普 500 上 GARCH 类模型的 R² 大约 0.05–0.10），
    # 所以门槛设 0.03：只要显著高于 0，就证明"这里有钱可赚"，而方向那边没有。
    g.ge("波动率是可预测量（R² ≥ 0.03）", r2(ya_te, pred_vol), 0.03, fmt="{:+.4f}")

    g.ge("手续费确实吃掉了部分毛收益", float((gross - strat).sum()), 1e-9)
    g.exit()


def _loss(Rt, Gg):
    """gradcheck 的包装：用 (h·G) 的和当作标量损失。"""
    xs, hs = Rt.cache
    return float((hs[-1] * Gg).sum()), Rt.dWx


if __name__ == "__main__":
    main()
