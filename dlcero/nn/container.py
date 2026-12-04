"""Contenedores: Sequential (registro lineal del modo inverso), Residual, Flatten, SelectLast."""
from __future__ import annotations

from ..core import Module


class Sequential(Module):
    def __init__(self, *layers: Module):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):      # orden topologico inverso
            g = layer.backward(g)
        return g

    def append(self, layer: Module):
        layer.train(self.training)               # la capa nueva hereda el modo
        self.layers.append(layer)
        return self

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)

    def __repr__(self):
        inner = "\n".join(f"  ({i}) {l!r}" for i, l in enumerate(self.layers))
        return f"Sequential(\n{inner}\n)"


class Residual(Module):
    """y = x + F(x);  dL/dx = g + J_F^T g  (Ec. 30)."""

    def __init__(self, fn: Module):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        fx = self.fn.forward(x)
        if fx.shape != x.shape:                  # sin broadcasting en el atajo
            raise ValueError(f"Residual: F(x) {fx.shape} != x {x.shape}")
        return x + fx

    def backward(self, g):
        return g + self.fn.backward(g)


class Flatten(Module):
    def forward(self, x):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, g):
        return g.reshape(self._shape)


class SelectLast(Module):
    """(m, T, d) -> (m, d): toma el ultimo paso temporal (clasificacion de secuencias)."""

    def forward(self, x):
        self._shape = x.shape
        return x[:, -1]

    def backward(self, g):
        import numpy as np
        out = np.zeros(self._shape, dtype=g.dtype)
        out[:, -1] = g
        return out


class MeanPool(Module):
    """(m, T, d) -> (m, d): promedio sobre el eje temporal."""

    def forward(self, x):
        self._T = x.shape[1]
        return x.mean(axis=1)

    def backward(self, g):
        import numpy as np
        return np.repeat(g[:, None, :] / self._T, self._T, axis=1)
