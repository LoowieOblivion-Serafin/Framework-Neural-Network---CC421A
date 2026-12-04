"""Convolucion (Ec. 23-24) via im2col/col2im y capas de submuestreo."""
from __future__ import annotations

import numpy as np

from .. import init as I
from ..core import Module, Parameter
from ..functional import col2im, conv_out_size, im2col


class Conv2d(Module):
    """Correlacion cruzada. Entrada (m, C_in, H, W) -> (m, C_out, H', W').

    Forward:  Y_mat = K_mat @ X_col + b
    Backward: dK_mat = G_mat X_col^T,  dX_col = K_mat^T G_mat,  db = G_mat 1  (Ec. 24)
    """

    def __init__(self, c_in, c_out, kernel_size, stride=1, padding=0, init="he_normal"):
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.c_in, self.c_out, self.kh, self.kw = c_in, c_out, kh, kw
        self.stride, self.pad = stride, padding
        self.K = Parameter(I.get(init)((c_out, c_in, kh, kw)), "K")
        self.b = Parameter(I.zeros((c_out,)), "b", decay=False)

    def forward(self, x):
        m, C, H, W = x.shape
        Ho = conv_out_size(H, self.kh, self.pad, self.stride)
        Wo = conv_out_size(W, self.kw, self.pad, self.stride)
        X_col = im2col(x, self.kh, self.kw, self.stride, self.pad)
        K_mat = self.K.data.reshape(self.c_out, -1)
        Y_mat = K_mat @ X_col + self.b.data[:, None]
        self._cache = (x.shape, X_col, Ho, Wo)
        return Y_mat.reshape(self.c_out, m, Ho, Wo).transpose(1, 0, 2, 3)

    def backward(self, g):
        x_shape, X_col, Ho, Wo = self._cache
        G_mat = g.transpose(1, 0, 2, 3).reshape(self.c_out, -1)
        K_mat = self.K.data.reshape(self.c_out, -1)
        self.K.grad += (G_mat @ X_col.T).reshape(self.K.shape)
        self.b.grad += G_mat.sum(axis=1)
        dX_col = K_mat.T @ G_mat
        return col2im(dX_col, x_shape, self.kh, self.kw, self.stride, self.pad)

    def __repr__(self):
        return (f"Conv2d({self.c_in}, {self.c_out}, k=({self.kh},{self.kw}), "
                f"s={self.stride}, p={self.pad})")


class MaxPool2d(Module):
    """Envia el gradiente de cada ventana a la posicion de su maximo."""

    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        self.k = kernel_size
        self.s = stride or kernel_size

    def forward(self, x):
        m, C, H, W = x.shape
        Ho, Wo = conv_out_size(H, self.k, 0, self.s), conv_out_size(W, self.k, 0, self.s)
        cols = im2col(x.reshape(m * C, 1, H, W), self.k, self.k, self.s, 0)   # (k*k, mC*Ho*Wo)
        idx = np.argmax(cols, axis=0)
        out = cols[idx, np.arange(cols.shape[1])]
        self._cache = (x.shape, idx, cols.shape)
        return out.reshape(m, C, Ho, Wo)

    def backward(self, g):
        (m, C, H, W), idx, cshape = self._cache
        dcols = np.zeros(cshape, dtype=g.dtype)
        dcols[idx, np.arange(cshape[1])] = g.reshape(-1)
        dx = col2im(dcols, (m * C, 1, H, W), self.k, self.k, self.s, 0)
        return dx.reshape(m, C, H, W)


class AvgPool2d(Module):
    """Reparte G / (kh kw) entre las celdas de cada ventana."""

    def __init__(self, kernel_size=2, stride=None):
        super().__init__()
        self.k = kernel_size
        self.s = stride or kernel_size

    def forward(self, x):
        m, C, H, W = x.shape
        Ho, Wo = conv_out_size(H, self.k, 0, self.s), conv_out_size(W, self.k, 0, self.s)
        cols = im2col(x.reshape(m * C, 1, H, W), self.k, self.k, self.s, 0)
        self._cache = (x.shape, cols.shape)
        return cols.mean(axis=0).reshape(m, C, Ho, Wo)

    def backward(self, g):
        (m, C, H, W), cshape = self._cache
        dcols = np.broadcast_to(g.reshape(1, -1) / cshape[0], cshape).astype(g.dtype)
        dx = col2im(dcols, (m * C, 1, H, W), self.k, self.k, self.s, 0)
        return dx.reshape(m, C, H, W)


class GlobalAvgPool2d(Module):
    """(m, C, H, W) -> (m, C)."""

    def forward(self, x):
        self._shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, g):
        m, C, H, W = self._shape
        return np.broadcast_to(g[:, :, None, None] / (H * W), self._shape).copy()
