"""Dropout invertido (Ec. 21). p = probabilidad de RETENER (notacion del avance)."""
from __future__ import annotations

from ..core import Module, rng


class Dropout(Module):
    def __init__(self, p_keep: float = 0.5):
        super().__init__()
        if not 0.0 < p_keep <= 1.0:
            raise ValueError("p_keep debe estar en (0, 1]")
        self.p = p_keep
        self._mask = None
        self.frozen = False      # gradient checking: reutiliza la misma mascara

    def forward(self, x):
        if not self.training or self.p == 1.0:
            self._mask = None
            return x
        if not (self.frozen and self._mask is not None and self._mask.shape == x.shape):
            self._mask = (rng().random(x.shape) < self.p).astype(x.dtype) / self.p
        return x * self._mask                    # a~ = (1/p) r * a

    def backward(self, g):
        if self._mask is None:
            return g
        return g * self._mask                    # dL/da = (r/p) * dL/da~

    def __repr__(self):
        return f"Dropout(p_keep={self.p})"
