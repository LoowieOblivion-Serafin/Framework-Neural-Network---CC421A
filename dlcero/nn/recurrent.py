"""RNN de Elman y LSTM con retropropagacion a traves del tiempo (Ec. 25-27).

Entrada (m, T, n_x) -> salida con todos los estados ocultos (m, T, n_h).
"""
from __future__ import annotations

import numpy as np

from .. import init as I
from ..core import Module, Parameter


def _sigmoid(z):
    """Sigmoide estable por ramas (0.5(1+tanh(z/2)) da 0 para z << 0)."""
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


class RNN(Module):
    """h_t = tanh(W_hh h_{t-1} + W_xh x_t + b_h).

    BPTT (Ec. 25):  delta_t = (1 - h_t^2) * (dL/dh_t + W_hh^T delta_{t+1})
                    dW_hh = sum_t delta_t h_{t-1}^T,  dW_xh = sum_t delta_t x_t^T
    """

    def __init__(self, n_x: int, n_h: int):
        super().__init__()
        self.n_x, self.n_h = n_x, n_h
        self.W_xh = Parameter(I.xavier_uniform((n_h, n_x)), "W_xh")
        self.W_hh = Parameter(I.orthogonal((n_h, n_h)), "W_hh")      # Seccion 3.4
        self.b_h = Parameter(I.zeros((n_h,)), "b_h", decay=False)

    def forward(self, x, h0=None):
        m, T, _ = x.shape
        H = np.zeros((m, T + 1, self.n_h), dtype=x.dtype)
        if h0 is not None:
            H[:, 0] = h0
        Wx, Wh, b = self.W_xh.data, self.W_hh.data, self.b_h.data
        xW = x @ Wx.T                                 # todas las proyecciones de entrada
        for t in range(T):
            H[:, t + 1] = np.tanh(xW[:, t] + H[:, t] @ Wh.T + b)
        self._cache = (x, H)
        return H[:, 1:]

    def backward(self, dH):
        x, H = self._cache
        m, T, _ = x.shape
        Wx, Wh = self.W_xh.data, self.W_hh.data
        dA = np.empty((m, T, self.n_h), dtype=dH.dtype)
        dh_next = np.zeros((m, self.n_h), dtype=dH.dtype)
        for t in reversed(range(T)):
            dh = dH[:, t] + dh_next                   # fan-out: salida y h_{t+1}
            da = dh * (1.0 - H[:, t + 1] ** 2)
            dA[:, t] = da
            dh_next = da @ Wh
        self.dh0 = dh_next
        dA2 = dA.reshape(-1, self.n_h)
        self.W_xh.grad += dA2.T @ x.reshape(-1, self.n_x)
        self.W_hh.grad += dA2.T @ H[:, :-1].reshape(-1, self.n_h)
        self.b_h.grad += dA2.sum(axis=0)
        return dA @ Wx


class LSTM(Module):
    """Pesos apilados W (4 n_h, n_x + n_h) en orden (f, i, g, o); sesgo de olvido b_f = 1.

    c_t = f*c_{t-1} + i*g,  h_t = o*tanh(c_t)   (Ec. 27)
    """

    def __init__(self, n_x: int, n_h: int, forget_bias: float = 1.0):
        super().__init__()
        self.n_x, self.n_h = n_x, n_h
        Wx = I.xavier_uniform((4 * n_h, n_x))
        Wh = np.concatenate([I.orthogonal((n_h, n_h)) for _ in range(4)], axis=0)
        self.W = Parameter(np.concatenate([Wx, Wh], axis=1), "W")
        b = I.zeros((4 * n_h,))
        b[:n_h] = forget_bias
        self.b = Parameter(b, "b", decay=False)

    def forward(self, x, state=None):
        m, T, _ = x.shape
        nh, nx = self.n_h, self.n_x
        dt = x.dtype
        h = np.zeros((m, nh), dtype=dt) if state is None else state[0]
        c = np.zeros((m, nh), dtype=dt) if state is None else state[1]
        W, b = self.W.data, self.b.data
        xW = x @ W[:, :nx].T + b                      # parte de entrada, precalculada
        Wh_T = W[:, nx:].T
        Hs = np.empty((m, T, nh), dtype=dt)
        cache = []
        for t in range(T):
            Z = xW[:, t] + h @ Wh_T
            f = _sigmoid(Z[:, :nh])
            i = _sigmoid(Z[:, nh:2 * nh])
            g = np.tanh(Z[:, 2 * nh:3 * nh])
            o = _sigmoid(Z[:, 3 * nh:])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            Hs[:, t] = h
            cache.append((h_prev, c_prev, f, i, g, o, tc))
        self._cache = (x, cache)
        self.last_state = (h, c)
        return Hs

    def backward(self, dH):
        x, cache = self._cache
        m, T, _ = x.shape
        nh, nx = self.n_h, self.n_x
        W = self.W.data
        dZ_all = np.empty((m, T, 4 * nh), dtype=dH.dtype)
        Hprev = np.empty((m, T, nh), dtype=dH.dtype)
        dh_next = np.zeros((m, nh), dtype=dH.dtype)
        dc_next = np.zeros((m, nh), dtype=dH.dtype)
        Wh = W[:, nx:]
        for t in reversed(range(T)):
            h_prev, c_prev, f, i, g, o, tc = cache[t]
            dh = dH[:, t] + dh_next
            do = dh * tc
            dc = dh * o * (1.0 - tc ** 2) + dc_next
            # c = f*c_prev + i*g  =>  dc/df = c_prev, dc/di = g, dc/dg = i
            df, di, dg = dc * c_prev, dc * g, dc * i
            dc_next = dc * f                          # camino aditivo: dc_t/dc_{t-1} = diag(f)
            dZ = np.concatenate([df * f * (1 - f), di * i * (1 - i),
                                 dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
            dZ_all[:, t] = dZ
            Hprev[:, t] = h_prev
            dh_next = dZ @ Wh
        self.dstate0 = (dh_next, dc_next)
        dZ2 = dZ_all.reshape(-1, 4 * nh)
        V = np.concatenate([x, Hprev], axis=2).reshape(-1, nx + nh)   # v_t = [x_t; h_{t-1}]
        self.W.grad += dZ2.T @ V
        self.b.grad += dZ2.sum(axis=0)
        return dZ_all @ W[:, :nx]
