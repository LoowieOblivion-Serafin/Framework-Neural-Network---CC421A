"""Activaciones elemento a elemento (Tabla 3). backward reutiliza la cache del forward."""
from __future__ import annotations

import math

import numpy as np

from ..core import Module

try:  # erfc vectorizado; sin SciPy usamos math.erfc (mas lento, mismo resultado)
    from scipy.special import erfc as _erfc
except Exception:  # pragma: no cover
    _erfc = np.vectorize(math.erfc, otypes=[float])

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class Sigmoid(Module):
    """Forma estable en ambos signos. Con q = e^{-|z|}:
    sigma(z) = 1/(1+q) (z >= 0) o q/(1+q) (z < 0), y sigma'(z) = q/(1+q)^2, que no
    se anula por redondeo cuando sigma(z) ~ 1."""

    def forward(self, z):
        z = np.asarray(z, dtype=np.result_type(z, np.float32))
        q = np.exp(-np.abs(z))
        self._q = q
        return np.where(z >= 0, 1.0 / (1.0 + q), q / (1.0 + q))

    def backward(self, g):
        q = self._q
        return g * q / (1.0 + q) ** 2           # = sigma(z)(1 - sigma(z))


class Tanh(Module):
    """tanh'(z) = 1 - tanh^2 z = 4q/(1+q)^2 con q = e^{-2|z|}; la segunda forma no
    sufre cancelacion cuando |tanh z| ~ 1."""

    def forward(self, z):
        self._q = np.exp(-2.0 * np.abs(z))
        self._a = np.tanh(z)
        return self._a

    def backward(self, g):
        q = self._q
        return g * 4.0 * q / (1.0 + q) ** 2


class ReLU(Module):
    def forward(self, z):
        self._mask = z > 0
        return np.maximum(z, 0)                  # z * mask daria NaN con -inf

    def backward(self, g):
        return g * self._mask                    # 1[z > 0]


class LeakyReLU(Module):
    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, z):
        self._mask = z > 0
        return np.where(self._mask, z, self.alpha * z)

    def backward(self, g):
        return g * np.where(self._mask, 1.0, self.alpha)


class GELU(Module):
    """GELU exacta: z Phi(z); derivada Phi(z) + z phi(z)."""

    def forward(self, z):
        self._z = z
        # Phi(z) = erfc(-z/sqrt2)/2 evita la cancelacion 1 + erf(.) en la cola negativa
        self._Phi = (0.5 * _erfc(-z / _SQRT2)).astype(z.dtype)
        return z * self._Phi

    def backward(self, g):
        z = self._z
        phi = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        return g * (self._Phi + z * phi)


class Identity(Module):
    def forward(self, x):
        return x

    def backward(self, g):
        return g


ACTIVATIONS = {"sigmoid": Sigmoid, "tanh": Tanh, "relu": ReLU,
               "leaky_relu": LeakyReLU, "gelu": GELU, "identity": Identity}
