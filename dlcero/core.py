"""Nucleo del framework: Parameter, Module y utilidades de aleatoriedad/precision.

Convencion (Seccion 3.3.4 del avance): fila = ejemplo. Cada Module implementa
    forward(x)        -> guarda en cache lo necesario
    backward(grad)    -> producto vector-Jacobiano (VJP); acumula dL/dtheta en
                         Parameter.grad con += (fan-out, Ec. 5) y devuelve dL/dx.

Contrato: cada forward guarda UNA cache; backward debe llamarse
una vez por forward y en orden inverso. Para usar la misma capa dos veces en un
grafo (pesos compartidos) hay que crear dos instancias que compartan Parameter.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Precision y semilla global
# --------------------------------------------------------------------------
_DEFAULT_DTYPE = np.float32
_RNG = np.random.default_rng(0)


def set_default_dtype(dtype) -> None:
    """float32 para entrenar, float64 para gradient checking (Ec. 14)."""
    global _DEFAULT_DTYPE
    _DEFAULT_DTYPE = np.dtype(dtype).type


def get_default_dtype():
    return _DEFAULT_DTYPE


def manual_seed(seed: int) -> None:
    global _RNG
    _RNG = np.random.default_rng(seed)


def rng() -> np.random.Generator:
    return _RNG


# --------------------------------------------------------------------------
# Parameter
# --------------------------------------------------------------------------
class Parameter:
    """Tensor entrenable con su gradiente (misma forma que el dato).

    decay=False excluye el parametro de L1/L2/weight decay (sesgos, gamma/beta
    de normalizacion), como indica la Seccion 3.6.
    """

    __slots__ = ("data", "grad", "name", "decay")

    def __init__(self, data: np.ndarray, name: str = "", decay: bool = True):
        self.data = np.array(data, dtype=get_default_dtype(), copy=True)
        self.grad = np.zeros_like(self.data)
        self.name = name
        self.decay = decay

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad[...] = 0.0

    def __repr__(self) -> str:  # pragma: no cover
        return f"Parameter(name={self.name!r}, shape={self.data.shape})"


# --------------------------------------------------------------------------
# Module
# --------------------------------------------------------------------------
class Module:
    """Clase base. Los submodulos y parametros se descubren por introspeccion."""

    def __init__(self):
        self.training = True

    # --- interfaz obligatoria -------------------------------------------
    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    # --- recorrido del arbol de modulos --------------------------------
    def _children(self):
        for value in self.__dict__.values():
            if isinstance(value, Module):
                yield value
            elif isinstance(value, (list, tuple)):
                for v in value:
                    if isinstance(v, Module):
                        yield v

    def _own_parameters(self):
        for value in self.__dict__.values():
            if isinstance(value, Parameter):
                yield value

    def parameters(self) -> list[Parameter]:
        params, seen = [], set()
        stack = [self]
        while stack:
            m = stack.pop()
            for p in m._own_parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
            stack.extend(reversed(list(m._children())))
        return params

    def named_parameters(self, prefix: str = ""):
        for k, v in self.__dict__.items():
            if isinstance(v, Parameter):
                yield prefix + k, v
            elif isinstance(v, Module):
                yield from v.named_parameters(prefix + k + ".")
            elif isinstance(v, (list, tuple)):
                for i, sub in enumerate(v):
                    if isinstance(sub, Module):
                        yield from sub.named_parameters(f"{prefix}{k}.{i}.")

    def modules(self):
        yield self
        for c in self._children():
            yield from c.modules()

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True):
        for m in self.modules():
            m.training = mode
        return self

    def eval(self):
        return self.train(False)

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    # --- guardado ------------------------------------------------------
    def state_dict(self) -> dict:
        state = {k: p.data.copy() for k, p in self.named_parameters()}
        for name, m in self._named_modules():
            for buf in getattr(m, "_buffers", ()):
                state[f"{name}{buf}"] = np.copy(getattr(m, buf))
        return state

    def load_state_dict(self, state: dict) -> None:
        for k, p in self.named_parameters():
            if k not in state:
                raise KeyError(f"falta el parametro {k!r}")
            if np.shape(state[k]) != p.data.shape:          # sin broadcasting
                raise ValueError(f"{k}: forma {np.shape(state[k])} != {p.data.shape}")
            p.data[...] = state[k]
        for name, m in self._named_modules():
            for buf in getattr(m, "_buffers", ()):
                key = f"{name}{buf}"
                if key in state:
                    setattr(m, buf, np.copy(state[key]))

    def _named_modules(self, prefix: str = ""):
        yield prefix, self
        for k, v in self.__dict__.items():
            if isinstance(v, Module):
                yield from v._named_modules(prefix + k + ".")
            elif isinstance(v, (list, tuple)):
                for i, sub in enumerate(v):
                    if isinstance(sub, Module):
                        yield from sub._named_modules(f"{prefix}{k}.{i}.")

    def save(self, path: str) -> None:
        np.savez(path, **self.state_dict())

    def load(self, path: str) -> None:
        with np.load(path) as f:
            self.load_state_dict({k: f[k] for k in f.files})
