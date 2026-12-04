"""Perdidas y penalizaciones (Secciones 3.1, 3.3.3 y 3.6).

Las perdidas devuelven el escalar en forward() y dL/d(salida) en backward();
el factor 1/m de la media entra una unica vez aqui (Ec. 12).
"""
from __future__ import annotations

import numpy as np

from .functional import logsumexp, softmax


def _check_labels(y, m, C):
    y = np.asarray(y).reshape(-1)
    if y.size != m or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= C:
        raise ValueError(f"etiquetas: se esperan {m} enteros en [0, {C})")
    return y


def _same_shape(a, b, name):
    if np.shape(a) != np.shape(b):
        raise ValueError(f"{name}: forma de prediccion {np.shape(a)} != objetivo {np.shape(b)}")


class CrossEntropyLoss:
    """Softmax + entropia cruzada fusionadas (Proposicion 1): dL/dz = (y_hat - y~)/m.

    logits: (m, C) o (m, T, C) (modelado de lenguaje); y: etiquetas enteras.
    label_smoothing alpha: y~ = (1 - alpha) y + alpha / C.
    """

    def __init__(self, label_smoothing: float = 0.0):
        self.alpha = label_smoothing

    def forward(self, logits, y):
        C = logits.shape[-1]
        z = logits.reshape(-1, C)
        m = z.shape[0]
        y = _check_labels(y, m, C)
        # centrar los logits evita la cancelacion LSE(z) - y^T z
        # cuando los logits son enormes (softmax y la perdida son invariantes al desplazamiento)
        z = z - z.max(axis=1, keepdims=True)
        target = np.full_like(z, self.alpha / C)
        target[np.arange(m), y] += 1.0 - self.alpha
        lse = logsumexp(z, axis=1)
        loss = float(np.mean(lse - np.sum(target * z, axis=1)))   # -y^T z + LSE(z)
        self._cache = (z, target, logits.shape)
        return loss

    __call__ = forward

    def backward(self):
        z, target, shape = self._cache
        return ((softmax(z, axis=1) - target) / z.shape[0]).reshape(shape)


class MSELoss:
    """l = 1/2 ||y_hat - y||^2 promediada sobre el lote; dL/dy_hat = (y_hat - y)/m."""

    def forward(self, y_hat, y):
        _same_shape(y_hat, y, "MSELoss")
        self._diff = y_hat - y
        self._m = y_hat.shape[0]
        return float(0.5 * np.sum(self._diff ** 2) / self._m)

    __call__ = forward

    def backward(self):
        return self._diff / self._m


class BCEWithLogitsLoss:
    """Sigmoide + entropia cruzada binaria, media sobre TODOS los elementos:
    dL/dz = (sigma(z) - y) / z.size."""

    def forward(self, z, y):
        _same_shape(z, y, "BCEWithLogitsLoss")
        self._z, self._y = z, y
        loss = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(loss))

    __call__ = forward

    def backward(self):
        e = np.exp(-np.abs(self._z))                      # sigmoide estable
        s = np.where(self._z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
        return (s - self._y) / self._z.size


# ----------------------------------------------------------------------------
# Penalizaciones: suman lambda * dOmega/dtheta a los gradientes ya calculados.
# Solo actuan sobre parametros con decay=True (no sesgos ni gamma/beta).
# ----------------------------------------------------------------------------
def l2_penalty(params, lam: float) -> float:
    """Omega = 1/2 sum ||W||_F^2 ;  dW += lam * W."""
    if lam == 0:
        return 0.0
    total = 0.0
    for p in params:
        if p.decay:
            total += 0.5 * float(np.sum(p.data ** 2))
            p.grad += lam * p.data
    return lam * total


def l1_penalty(params, lam: float) -> float:
    """Omega = sum |W| ;  dW += lam * sign(W)  (subgradiente)."""
    if lam == 0:
        return 0.0
    total = 0.0
    for p in params:
        if p.decay:
            total += float(np.sum(np.abs(p.data)))
            p.grad += lam * np.sign(p.data)
    return lam * total
