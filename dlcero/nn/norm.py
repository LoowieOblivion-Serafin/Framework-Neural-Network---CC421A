"""BatchNorm (Ec. 22) y LayerNorm.

Backward compacto de la Ec. 22, por caracteristica j:
    dx_ij = gamma_j / (m sqrt(s2_j + eps)) * (m G_ij - sum_k G_kj - xhat_ij sum_k G_kj xhat_kj)
"""
from __future__ import annotations

import numpy as np

from .. import init as I
from ..core import Module, Parameter, get_default_dtype


def _norm_backward(G, xhat, inv_std, gamma, axis):
    """VJP de y = gamma * (x - mu)/sqrt(s2 + eps) + beta, normalizando sobre `axis`."""
    m = np.prod([G.shape[a] for a in np.atleast_1d(axis)])
    dxhat = G * gamma
    s1 = dxhat.sum(axis=axis, keepdims=True)
    s2 = (dxhat * xhat).sum(axis=axis, keepdims=True)
    return inv_std / m * (m * dxhat - s1 - xhat * s2)


class BatchNorm1d(Module):
    """Entrada (m, n): estadisticas por caracteristica sobre el lote."""

    _buffers = ("running_mean", "running_var")

    def __init__(self, n: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.gamma = Parameter(I.ones((n,)), "gamma", decay=False)
        self.beta = Parameter(I.zeros((n,)), "beta", decay=False)
        self.running_mean = np.zeros(n, dtype=get_default_dtype())
        self.running_var = np.ones(n, dtype=get_default_dtype())
        self.momentum, self.eps = momentum, eps

    # (m, n) <-> vista 2D; BatchNorm2d sobreescribe estos dos metodos
    def _to2d(self, x):
        return x

    def _from2d(self, y, shape):
        return y

    def forward(self, x):
        shape = x.shape
        x2 = self._to2d(x)
        if self.training:
            if x2.shape[0] < 2:   # con m = 1 la varianza del lote es 0
                raise ValueError("BatchNorm en entrenamiento necesita al menos 2 valores por canal")
            mu = x2.mean(axis=0)
            var = x2.var(axis=0)
            m = x2.shape[0]
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var * m / max(m - 1, 1)
        else:
            mu, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = ((x2 - mu) * inv_std).astype(x.dtype)
        # el backward usa el modo del forward, no el modo actual
        self._cache = (xhat, inv_std.astype(x.dtype), shape, self.training)
        y = self.gamma.data * xhat + self.beta.data
        return self._from2d(y, shape)

    def backward(self, g):
        xhat, inv_std, shape, was_training = self._cache
        G = self._to2d(g)
        self.gamma.grad += (G * xhat).sum(axis=0)
        self.beta.grad += G.sum(axis=0)
        if was_training:
            dx = _norm_backward(G, xhat, inv_std, self.gamma.data, axis=0)
        else:                                    # en eval mu, var son constantes
            dx = G * self.gamma.data * inv_std
        return self._from2d(dx, shape)


class BatchNorm2d(BatchNorm1d):
    """Entrada (m, C, H, W): una estadistica por canal sobre (m, H, W)."""

    def _to2d(self, x):
        m, C, H, W = x.shape
        return x.transpose(0, 2, 3, 1).reshape(-1, C)

    def _from2d(self, y, shape):
        m, C, H, W = shape
        return y.reshape(m, H, W, C).transpose(0, 3, 1, 2)


class LayerNorm(Module):
    """Normaliza cada ejemplo sobre el ultimo eje; igual en train y eval."""

    def __init__(self, n: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = Parameter(I.ones((n,)), "gamma", decay=False)
        self.beta = Parameter(I.zeros((n,)), "beta", decay=False)
        self.eps = eps

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        xhat = (x - mu) * inv_std
        self._cache = (xhat, inv_std)
        return self.gamma.data * xhat + self.beta.data

    def backward(self, g):
        xhat, inv_std = self._cache
        n = g.shape[-1]
        self.gamma.grad += (g * xhat).reshape(-1, n).sum(axis=0)
        self.beta.grad += g.reshape(-1, n).sum(axis=0)
        return _norm_backward(g, xhat, inv_std, self.gamma.data, axis=-1)
