# -*- coding: utf-8 -*-
"""dlkit.conv —— 最小卷积工具（3×3, stride 1, pad 1）+ 平均池化 + Gram 矩阵

E06 用不到卷积（16×16 直接展平就够），但 E08（风格迁移）必须用：
风格的载体是**通道之间的相关性**，不是某个像素。而"通道相关性"只有在卷积特征图上才有意义。
"""
import numpy as np


def conv3x3(x, W, pad=1):
    """x: (B,H,W,Cin)  W: (3,3,Cin,Cout) -> (B,H,W,Cout)"""
    B, H, Wd, C = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else x
    out = np.zeros((B, H, Wd, W.shape[3]))
    for i in range(3):
        for j in range(3):
            out += xp[:, i:i + H, j:j + Wd, :] @ W[i, j]
    return out


def conv3x3_backward_x(dout, W, H, Wd, pad=1):
    B = dout.shape[0]
    dxp = np.zeros((B, H + 2 * pad, Wd + 2 * pad, W.shape[2]))
    for i in range(3):
        for j in range(3):
            dxp[:, i:i + H, j:j + Wd, :] += dout @ W[i, j].T
    return dxp[:, pad:pad + H, pad:pad + Wd, :] if pad else dxp


def avgpool2(x):
    """(B,H,W,C) -> (B,H/2,W/2,C)，并返回反传需要的形状。"""
    B, H, Wd, C = x.shape
    H2, W2 = H // 2, Wd // 2
    y = x[:, :H2 * 2, :W2 * 2, :].reshape(B, H2, 2, W2, 2, C).mean(axis=(2, 4))
    return y, (B, H, Wd, C)


def avgpool2_backward(dy, shape):
    B, H, Wd, C = shape
    H2, W2 = dy.shape[1], dy.shape[2]
    dx = np.zeros((B, H2, 2, W2, 2, C))
    dx += dy[:, :, None, :, None, :] / 4.0
    return dx.reshape(B, H2 * 2, W2 * 2, C)


def gram(F):
    """F: (N,C) 特征 -> (C,C) Gram 矩阵。风格 = 通道之间的协方差结构。"""
    N, C = F.shape
    return F.T @ F / max(N, 1)


class FixedFeats:
    """固定随机权重的 3 层卷积特征提取器（不训练，只当"眼睛"）。

    为什么不下载 VGG19：80MB 权重 + 不可离线。随机卷积核也能定义"纹理"——
    Gram 矩阵照样能捕获通道相关性，只是语义没那么像"梵高的笔触"。
    这一点必须在答案册里写明：**这不是艺术级风格迁移，是同一套损失函数的骨架**。
    """

    def __init__(self, cin=3, widths=(16, 32, 32), rng=None, seed=0):
        rng = rng or np.random.default_rng(seed)
        self.Ws = []
        c = cin
        for w in widths:
            self.Ws.append(rng.normal(0, np.sqrt(2.0 / (9 * c)), (3, 3, c, w)))
            c = w
        self.c = c

    def forward(self, x):
        """返回 (features 列表, 反向需要的 cache)。特征在每层 relu 之后。"""
        acts, caches = [], []
        h = x
        for k, W in enumerate(self.Ws):
            z = conv3x3(h, W)
            a = np.maximum(z, 0)
            acts.append(a)
            hh, ww = a.shape[1], a.shape[2]
            p, shp = avgpool2(a)
            caches.append((h, W, z, a, hh, ww, shp))
            h = p
        return acts, caches

    def backward(self, dacts, caches, xshape):
        """dacts: 每层 relu 输出的梯度（list）。返回对输入图像的梯度。"""
        B, H0, W0, C0 = xshape
        dh = None
        for k in range(len(self.Ws) - 1, -1, -1):
            h_in, W, z, a, hh, ww, shp = caches[k]
            d = dacts[k] if dacts[k] is not None else np.zeros_like(a)
            if k < len(self.Ws) - 1:
                d = d + avgpool2_backward(dh, shp)[:, :hh, :ww, :]
            dz = d * (z > 0)
            dh = conv3x3_backward_x(dz, W, hh, ww)
        return dh
