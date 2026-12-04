"""Capa densa (Ec. 4 forward, Ec. 13 / Tabla 4 backward)."""
from __future__ import annotations

import numpy as np

from .. import init as I
from ..core import Module, Parameter


class Linear(Module):
    """Z = A_prev @ W.T + b, con W de forma (n_out, n_in).

    Acepta entradas de forma (..., n_in): las dimensiones previas se tratan
    como lote (util en atencion, donde x es (m, n, d_model)).
    """

    def __init__(self, n_in: int, n_out: int, bias: bool = True, init="he_normal"):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.W = Parameter(I.get(init)((n_out, n_in)), "W")
        self.b = Parameter(I.zeros((n_out,)), "b", decay=False) if bias else None
        self._x = None

    def forward(self, x):
        self._x = x
        z = x @ self.W.data.T
        if self.b is not None:
            z = z + self.b.data
        return z

    def backward(self, dz):
        x = self._x
        x2 = x.reshape(-1, self.n_in)
        dz2 = dz.reshape(-1, self.n_out)
        self.W.grad += dz2.T @ x2                 # dW = dZ^T A_prev
        if self.b is not None:
            self.b.grad += dz2.sum(axis=0)         # db = dZ^T 1
        return dz @ self.W.data                    # dA_prev = dZ W

    def __repr__(self):
        return f"Linear({self.n_in}, {self.n_out})"


class Embedding(Module):
    """Tabla de vectores: idx (m, T) -> (m, T, d). Backward acumula con np.add.at."""

    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.W = Parameter(I.normal((vocab, dim), std=dim ** -0.5), "W", decay=False)
        self._idx = None

    def forward(self, idx):
        idx = np.asarray(idx)
        if not np.issubdtype(idx.dtype, np.integer) or idx.min() < 0 or idx.max() >= self.W.shape[0]:
            raise IndexError("Embedding: indices enteros en [0, vocab)")
        self._idx = idx
        return self.W.data[idx]

    def backward(self, grad):
        np.add.at(self.W.grad, self._idx, grad)
        return None
