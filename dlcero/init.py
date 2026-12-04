"""Inicializadores derivados de la conservacion de la varianza (Seccion 3.4, Tabla 5).

W tiene forma (n_out, n_in) en capas densas y (C_out, C_in, kh, kw) en convoluciones.
"""
from __future__ import annotations

import numpy as np

from .core import get_default_dtype, rng


def fans(shape) -> tuple[int, int]:
    """fan_in / fan_out segun la Tabla de notacion."""
    if len(shape) == 1:
        return shape[0], shape[0]
    if len(shape) == 2:          # densa: (n_out, n_in)
        return shape[1], shape[0]
    receptive = int(np.prod(shape[2:]))   # conv: (C_out, C_in, kh, kw)
    return shape[1] * receptive, shape[0] * receptive


def _normal(shape, std):
    return (rng().standard_normal(shape) * std).astype(get_default_dtype())


def _uniform(shape, a):
    return rng().uniform(-a, a, size=shape).astype(get_default_dtype())


def normal(shape, std=1.0):
    return _normal(shape, std)


def zeros(shape):
    return np.zeros(shape, dtype=get_default_dtype())


def ones(shape):
    return np.ones(shape, dtype=get_default_dtype())


# LeCun: Var[W] = 1/n_in -----------------------------------------------------
def lecun_normal(shape):
    n_in, _ = fans(shape)
    return _normal(shape, np.sqrt(1.0 / n_in))


def lecun_uniform(shape):
    n_in, _ = fans(shape)
    return _uniform(shape, np.sqrt(3.0 / n_in))


# Glorot / Xavier: Var[W] = 2/(n_in + n_out) -----------------------------------
def xavier_normal(shape):
    n_in, n_out = fans(shape)
    return _normal(shape, np.sqrt(2.0 / (n_in + n_out)))


def xavier_uniform(shape):
    n_in, n_out = fans(shape)
    return _uniform(shape, np.sqrt(6.0 / (n_in + n_out)))


# He / Kaiming: Var[W] = 2/n_in -----------------------------------------------
def he_normal(shape):
    n_in, _ = fans(shape)
    return _normal(shape, np.sqrt(2.0 / n_in))


def he_uniform(shape):
    n_in, _ = fans(shape)
    return _uniform(shape, np.sqrt(6.0 / n_in))


def orthogonal(shape, gain=1.0):
    """Todos los valores singulares = gain (isometria dinamica lineal, para W_hh)."""
    rows, cols = shape[0], int(np.prod(shape[1:]))
    a = rng().standard_normal((max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(a)
    q *= np.sign(np.diag(r))          # distribucion uniforme (Haar)
    if rows < cols:
        q = q.T
    return (gain * q[:rows, :cols]).reshape(shape).astype(get_default_dtype())


INITIALIZERS = {
    "lecun_normal": lecun_normal, "lecun_uniform": lecun_uniform,
    "xavier_normal": xavier_normal, "xavier_uniform": xavier_uniform,
    "glorot_normal": xavier_normal, "glorot_uniform": xavier_uniform,
    "he_normal": he_normal, "he_uniform": he_uniform,
    "orthogonal": orthogonal,
}


def get(name_or_fn):
    if callable(name_or_fn):
        return name_or_fn
    return INITIALIZERS[name_or_fn]
