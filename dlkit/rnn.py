# -*- coding: utf-8 -*-
"""dlkit.rnn —— 最朴素的 Elman RNN（tanh），带完整 BPTT

课程 1.7（预测股市）的模型就是一个 RNN。这里不用 LSTM，因为这一节要证明的不是
"LSTM 更强"，而是"**序列模型也变不出不存在的信息**"——用最朴素的 RNN 最能说明：
如果连它都学不到，换 LSTM 也不会突然学会。
"""
import numpy as np


class RNN:
    def __init__(self, din, hidden, rng):
        k = 1.0 / np.sqrt(hidden)
        self.H = hidden
        self.Wx = rng.normal(0, k, (din, hidden))
        self.Wh = rng.normal(0, k, (hidden, hidden))
        self.b = np.zeros(hidden)
        self.n_params = din * hidden + hidden * hidden + hidden

    def forward(self, X):
        """X: (B,T,D) -> h_last: (B,H)"""
        B, T, D = X.shape
        h = np.zeros((B, self.H))
        hs = []
        xs = []
        for t in range(T):
            x = X[:, t, :]
            h = np.tanh(x @ self.Wx + h @ self.Wh + self.b)
            hs.append(h)
            xs.append(x)
        self.cache = (xs, hs)
        return h

    def backward(self, dh):
        xs, hs = self.cache
        T = len(xs)
        B = dh.shape[0]
        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dX = np.zeros((B, T, self.Wx.shape[0]))
        dh_next = np.zeros_like(dh)
        for t in range(T - 1, -1, -1):
            h = hs[t]
            dh_t = dh if t == T - 1 else dh_next
            da = dh_t * (1.0 - h ** 2)
            dWx += xs[t].T @ da
            h_prev = hs[t - 1] if t > 0 else np.zeros_like(h)
            dWh += h_prev.T @ da
            db += da.sum(axis=0)
            dX[:, t, :] = da @ self.Wx.T
            dh_next = da @ self.Wh.T
        self.dWx, self.dWh, self.db = dWx, dWh, db
        return dX

    def params(self):
        return [(self, "Wx"), (self, "Wh"), (self, "b")]
