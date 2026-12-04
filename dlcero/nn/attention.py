"""Atencion escalada multi-cabeza (Ec. 28-29), codificacion posicional y bloque Transformer pre-LN."""
from __future__ import annotations

import numpy as np

from ..core import Module
from ..functional import softmax
from .activation import GELU
from .container import Residual, Sequential
from .dropout import Dropout
from .linear import Linear
from .norm import LayerNorm


class MultiHeadAttention(Module):
    """X (m, n, d_model) -> (m, n, d_model). d_k = d_v = d_model / h.

    S = Q K^T / sqrt(d_k) + M,  A = softmax_filas(S),  O = A V
    dV = A^T dO, dA = dO V^T, dS = A * (dA - rowsum(dA*A)),
    dQ = dS K / sqrt(d_k),  dK = dS^T Q / sqrt(d_k)
    """

    def __init__(self, d_model: int, n_heads: int, causal: bool = False):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model debe ser multiplo positivo de n_heads")
        self.d, self.h, self.dk = d_model, n_heads, d_model // n_heads
        self.causal = causal
        self.Wq = Linear(d_model, d_model, init="xavier_uniform")
        self.Wk = Linear(d_model, d_model, init="xavier_uniform")
        self.Wv = Linear(d_model, d_model, init="xavier_uniform")
        self.Wo = Linear(d_model, d_model, init="xavier_uniform")

    def _split(self, x):                 # (m, n, d) -> (m, h, n, dk)
        m, n, _ = x.shape
        return x.reshape(m, n, self.h, self.dk).transpose(0, 2, 1, 3)

    def _merge(self, x):                 # (m, h, n, dk) -> (m, n, d)
        m, h, n, dk = x.shape
        return x.transpose(0, 2, 1, 3).reshape(m, n, h * dk)

    def forward(self, x):
        Q = self._split(self.Wq(x))
        K = self._split(self.Wk(x))
        V = self._split(self.Wv(x))
        scale = 1.0 / np.sqrt(self.dk)
        S = (Q @ K.transpose(0, 1, 3, 2)) * scale
        if self.causal:
            n = x.shape[1]
            mask = np.triu(np.ones((n, n), dtype=bool), k=1)
            S = np.where(mask, -np.inf, S)
        A = softmax(S, axis=-1)
        O = A @ V
        self._cache = (Q, K, V, A, scale)
        self.attn = A                    # para visualizar mapas de atencion
        return self.Wo(self._merge(O))

    def backward(self, g):
        Q, K, V, A, scale = self._cache
        dO = self._split(self.Wo.backward(g))
        dV = A.transpose(0, 1, 3, 2) @ dO
        dA = dO @ V.transpose(0, 1, 3, 2)
        dS = A * (dA - np.sum(dA * A, axis=-1, keepdims=True))
        dQ = (dS @ K) * scale
        dK = (dS.transpose(0, 1, 3, 2) @ Q) * scale
        # fan-out de X hacia Q, K, V: se suman las tres contribuciones
        return (self.Wq.backward(self._merge(dQ))
                + self.Wk.backward(self._merge(dK))
                + self.Wv.backward(self._merge(dV)))


class PositionalEncoding(Module):
    """Codificacion sinusoidal de Vaswani et al.; sin parametros (backward = identidad)."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div[: d_model // 2])
        self.pe = pe

    def forward(self, x):
        if x.shape[1] > len(self.pe):
            raise ValueError(f"secuencia de {x.shape[1]} > max_len={len(self.pe)}")
        return x + self.pe[: x.shape[1]].astype(x.dtype)

    def backward(self, g):
        return g


class _PreLN(Module):
    """Subcapa(LN(x)) para envolver en Residual: x + Subcapa(LN(x))."""

    def __init__(self, d, sub):
        super().__init__()
        self.ln = LayerNorm(d)
        self.sub = sub

    def forward(self, x):
        return self.sub.forward(self.ln.forward(x))

    def backward(self, g):
        return self.ln.backward(self.sub.backward(g))


class TransformerBlock(Module):
    """Bloque pre-LN: x + MHA(LN(x)), luego x + FFN(LN(x)) (Seccion 3.7.4)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None,
                 causal: bool = False, p_keep: float = 1.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        attn = Sequential(MultiHeadAttention(d_model, n_heads, causal), Dropout(p_keep))
        ffn = Sequential(Linear(d_model, d_ff), GELU(), Linear(d_ff, d_model, init="xavier_uniform"),
                         Dropout(p_keep))
        self.block = Sequential(Residual(_PreLN(d_model, attn)), Residual(_PreLN(d_model, ffn)))

    def forward(self, x):
        return self.block.forward(x)

    def backward(self, g):
        return self.block.backward(g)
