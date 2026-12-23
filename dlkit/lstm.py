# -*- coding: utf-8 -*-
"""dlkit.lstm —— 手写 LSTM（含完整 BPTT）

课程的 1.9（生成音乐）和 1.10（写诗）都是"把 LSTM 用在序列上"。原版用 TFLearn 一行
`tflearn.lstm(net, n_units)` 就完事，于是没人知道门里发生了什么。这里把四个门写出来，
并用有限差分验证反向传播（e09/e10 训练前都会先跑一次 gradcheck）。
"""
import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class LSTM:
    def __init__(self, din, hidden, rng):
        H = hidden
        k = 1.0 / np.sqrt(H)
        self.H = H
        self.Wx = rng.normal(0, k, (din, 4 * H))
        self.Wh = rng.normal(0, k, (H, 4 * H))
        self.b = np.zeros(4 * H)
        self.n_params = din * 4 * H + H * 4 * H + 4 * H

    def forward(self, X):
        """X: (B,T,D) -> (B,T,H)，缓存每步的门与状态。"""
        B, T, D = X.shape
        H = self.H
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        outs = np.empty((B, T, H))
        cache = []
        for t in range(T):
            x = X[:, t, :]
            a = x @ self.Wx + h @ self.Wh + self.b
            i = sig(a[:, :H])
            f = sig(a[:, H:2 * H])
            o = sig(a[:, 2 * H:3 * H])
            g = np.tanh(a[:, 3 * H:])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            outs[:, t, :] = h
            cache.append((x, h_prev, c_prev, i, f, o, g, c, tc))
        self.cache = cache
        return outs

    def backward(self, dout):
        """dout: (B,T,H) -> dX: (B,T,D)，梯度累加到 dWx/dWh/db。"""
        B, T, H = dout.shape
        D = self.Wx.shape[0]
        dX = np.zeros((B, T, D))
        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dh_next = np.zeros((B, H))
        dc_next = np.zeros((B, H))
        for t in range(T - 1, -1, -1):
            x, h_prev, c_prev, i, f, o, g, c, tc = self.cache[t]
            dh = dout[:, t, :] + dh_next
            do = dh * tc
            dc = dc_next + dh * o * (1.0 - tc ** 2)
            di, dg, df = dc * g, dc * i, dc * c_prev
            dc_next = dc * f
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            dWx += x.T @ da
            dWh += h_prev.T @ da
            db += da.sum(axis=0)
            dh_next = da @ self.Wh.T
            dX[:, t, :] = da @ self.Wx.T
        self.dWx, self.dWh, self.db = dWx, dWh, db
        return dX

    def params(self):
        return [(self, "Wx"), (self, "Wh"), (self, "b")]


class CharLM:
    """LSTM + 输出层，字符级语言模型。t 位置的输出预测 t+1 个字。"""

    def __init__(self, vocab, hidden, rng, tie=False):
        from .nn import Linear
        self.V = vocab
        self.lstm = LSTM(vocab, hidden, rng)
        self.out = Linear(hidden, vocab, rng)
        self.n_params = self.lstm.n_params + self.out.n_params

    def forward(self, ids):
        """ids: (B,T) 整型 -> logits (B,T,V)"""
        B, T = ids.shape
        X = np.eye(self.V)[ids]                      # one-hot，V 小的时候最省事
        H = self.lstm.forward(X)
        self.Hflat = H.reshape(B * T, -1)
        logits = self.out.forward(self.Hflat)
        return logits.reshape(B, T, self.V)

    def loss_and_grad(self, ids, targets, mask=None):
        """targets: (B,T)；mask: (B,T) 参与 loss 的位置权重"""
        from .nn import softmax
        B, T = ids.shape
        V = self.V
        logits = self.forward(ids)
        p = softmax(logits.reshape(-1, V))
        idx = targets.reshape(-1)
        n = idx.size
        if mask is None:
            w = np.ones(n)
        else:
            w = mask.reshape(-1).astype(float)
        loss = float((-np.log(np.clip(p[np.arange(n), idx], 1e-12, None)) * w).sum() / max(w.sum(), 1e-9))
        g = p.copy()
        g[np.arange(n), idx] -= 1.0
        g *= (w / max(w.sum(), 1e-9))[:, None]
        dH = self.out.backward(g).reshape(B, T, -1)
        self.lstm.backward(dH)
        self.dW, self.db = self.out.dW, self.out.db
        return loss

    def params(self):
        return self.lstm.params() + [(self.out, "W"), (self.out, "b")]

    def sample(self, start, n, rng, temp=1.0, top_k=None, window=8):
        """从 start（list[int]）续写 n 个字符，温度 / top-k 采样。

        window：每次前向只回看最近 window 个 token 并从零状态起算。
        默认 8 够写音符；写诗要跨句押韵（相隔 10 个字），得放大到 24。
        """
        from .nn import softmax
        ids = list(start)
        H = None
        out = []
        for step in range(n):
            ctx = np.array([ids[-window:]])          # 回看 window 个 token
            logits = self.forward(ctx)[0, -1, :]
            z = logits / max(temp, 1e-6)
            if top_k:
                kth = np.partition(z, -top_k)[-top_k]
                z = np.where(z < kth, -1e9, z)
            p = softmax(z[None, :])[0]
            nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
            ids.append(nxt)
        return out
