# -*- coding: utf-8 -*-
"""dlkit.nn —— 手写的最小神经网络零件（只用 numpy）

为什么不用 PyTorch / TensorFlow：
  1. 这门课（Siraj《Intro to Deep Learning》）原版用的是 TFLearn —— TensorFlow 1.x 的
     高层封装，2020 年后不再维护，Python 3.12 上装不上（连 tf1 的 wheel 都没有）。
  2. 用框架你会得到"能跑"，但得不到"为什么"。这里每个算子都有 forward/backward，
     而且带有限差分梯度检查（--gradcheck），错一个下标就会红。

约定：所有层都有 forward(x) -> y 和 backward(g) -> dx，并把权重梯度存在 self.dW/self.db。
batch 维度永远在第 0 维。
"""
import numpy as np


def softmax(z):
    """数值稳定版 softmax（减 max 再取指数，见 E01 论断 C）。"""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Linear:
    def __init__(self, din, dout, rng, scale=None):
        s = scale if scale is not None else np.sqrt(2.0 / din)
        self.W = rng.normal(0.0, s, (din, dout))
        self.b = np.zeros(dout)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.n_params = din * dout + dout

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(axis=0)
        return g @ self.W.T


class ReLU:
    n_params = 0

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask


class Tanh:
    n_params = 0

    def forward(self, x):
        self.y = np.tanh(x)
        return self.y

    def backward(self, g):
        return g * (1.0 - self.y ** 2)


class Sigmoid:
    n_params = 0

    def forward(self, x):
        self.y = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return self.y

    def backward(self, g):
        return g * self.y * (1.0 - self.y)


def ce_loss(logits, y):
    """softmax 交叉熵 + 对 logits 的梯度。y 是整型标签。"""
    p = softmax(logits)
    n = len(y)
    loss = -np.log(np.clip(p[np.arange(n), y], 1e-12, None)).mean()
    g = p.copy()
    g[np.arange(n), y] -= 1.0
    return loss, g / n


def mse_loss(pred, target):
    d = pred - target
    return float((d ** 2).mean()), 2.0 * d / d.size


class MLP:
    """Linear -> act -> ... -> Linear，最后一层出 logits。"""

    def __init__(self, dims, rng, act="relu"):
        self.layers = []
        A = ReLU if act == "relu" else Tanh
        for i in range(len(dims) - 1):
            self.layers.append(Linear(dims[i], dims[i + 1], rng))
            if i < len(dims) - 2:
                self.layers.append(A())
        self.n_params = sum(getattr(l, "n_params", 0) for l in self.layers)

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)
        return g

    def params(self):
        return [(l, "W") for l in self.layers if hasattr(l, "W")] + \
               [(l, "b") for l in self.layers if hasattr(l, "b")]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        # 注意 key 必须带上 k：同一个 layer 的 W 和 b 共享 id(p)，只用 id 会串味
        self.m = {(id(p), k): np.zeros_like(getattr(p, k)) for p, k in params}
        self.v = {(id(p), k): np.zeros_like(getattr(p, k)) for p, k in params}
        self.t = 0

    def zero_grad(self):
        for p, k in self.params:
            setattr(p, "d" + k, np.zeros_like(getattr(p, k)))

    def step(self):
        self.t += 1
        for p, k in self.params:
            g = getattr(p, "d" + k)
            if self.wd:
                g = g + self.wd * getattr(p, k)
            m, v = self.m[(id(p), k)], self.v[(id(p), k)]
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            setattr(p, k, getattr(p, k) - self.lr * mh / (np.sqrt(vh) + self.eps))


def minibatch(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def gradcheck(f, x, eps=1e-6, tol=1e-4, n_check=8, rng=None):
    """有限差分梯度检查：返回 (最大相对误差, 通过?)

    f(x) 必须返回 (loss, grad)。只抽若干元素检查，够快也够狠。
    """
    rng = rng or np.random.default_rng(0)
    loss, g = f(x)
    flat = x.reshape(-1)
    gflat = np.asarray(g).reshape(-1)
    idx = rng.choice(flat.size, size=min(n_check, flat.size), replace=False)
    worst = 0.0
    for j in idx:
        old = flat[j]
        flat[j] = old + eps
        lp, _ = f(x)
        flat[j] = old - eps
        lm, _ = f(x)
        flat[j] = old
        num = (lp - lm) / (2 * eps)
        ana = gflat[j]
        denom = max(1e-8, abs(num) + abs(ana))
        worst = max(worst, abs(num - ana) / denom)
    return worst, worst < tol
