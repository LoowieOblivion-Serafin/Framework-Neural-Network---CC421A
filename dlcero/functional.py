"""Operaciones sin estado: im2col / col2im (Seccion 3.7.1), softmax estable, log-sum-exp."""
from __future__ import annotations

import numpy as np


def conv_out_size(n: int, k: int, pad: int, stride: int) -> int:
    """H' = floor((H + 2 p_d - k_h) / s) + 1  (Ec. 23)."""
    return (n + 2 * pad - k) // stride + 1


def im2col(x: np.ndarray, kh: int, kw: int, stride: int = 1, pad: int = 0) -> np.ndarray:
    """(m, C, H, W) -> X_col de forma (C*kh*kw, m*H'*W').

    Cada columna es una ventana receptiva desenrollada; columnas ordenadas
    como (m, H', W'), filas como (C, kh, kw), que coincide con K.reshape(C_out, -1).
    """
    m, C, H, W = x.shape
    Ho, Wo = conv_out_size(H, kh, pad, stride), conv_out_size(W, kw, pad, stride)
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
    cols = np.empty((m, C, kh, kw, Ho, Wo), dtype=x.dtype)
    for u in range(kh):
        u_end = u + stride * Ho
        for v in range(kw):
            v_end = v + stride * Wo
            cols[:, :, u, v] = xp[:, :, u:u_end:stride, v:v_end:stride]
    return cols.transpose(1, 2, 3, 0, 4, 5).reshape(C * kh * kw, m * Ho * Wo)


def col2im(cols: np.ndarray, x_shape, kh: int, kw: int, stride: int = 1, pad: int = 0) -> np.ndarray:
    """Adjunto de im2col: suma las contribuciones de ventanas solapadas."""
    m, C, H, W = x_shape
    Ho, Wo = conv_out_size(H, kh, pad, stride), conv_out_size(W, kw, pad, stride)
    cols = cols.reshape(C, kh, kw, m, Ho, Wo).transpose(3, 0, 1, 2, 4, 5)
    xp = np.zeros((m, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    for u in range(kh):
        u_end = u + stride * Ho
        for v in range(kw):
            v_end = v + stride * Wo
            xp[:, :, u:u_end:stride, v:v_end:stride] += cols[:, :, u, v]
    if pad:
        return xp[:, :, pad:-pad, pad:-pad]
    return xp


def logsumexp(z: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """LSE(z) = z_max + log sum exp(z - z_max): todos los exponentes <= 0 (Seccion 3.1)."""
    zmax = np.max(z, axis=axis, keepdims=True)
    out = zmax + np.log(np.sum(np.exp(z - zmax), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    return z - logsumexp(z, axis=axis, keepdims=True)


def one_hot(y: np.ndarray, n_classes: int, dtype=None) -> np.ndarray:
    from .core import get_default_dtype
    y = np.asarray(y)
    if y.size and (y.min() < 0 or y.max() >= n_classes):
        raise ValueError("one_hot: etiquetas fuera de rango")
    out = np.zeros((y.size, n_classes), dtype=dtype or get_default_dtype())
    out[np.arange(y.size), y.reshape(-1)] = 1.0
    return out
