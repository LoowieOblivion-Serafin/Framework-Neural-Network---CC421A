"""Optimizadores (Tabla 6), planificadores de la tasa y recorte del gradiente (Seccion 3.5-3.6).

Todos comparten la interfaz step()/zero_grad() sobre los Parameter del modelo.
weight_decay acoplado = L2 (se suma lambda*theta al gradiente);
Adam(decoupled=True) / AdamW = decaimiento desacoplado (Ec. 19).
"""
from __future__ import annotations

import math

import numpy as np


class Optimizer:
    def __init__(self, params, lr: float):
        if lr < 0:
            raise ValueError("lr debe ser >= 0")
        uniq, seen = [], set()
        for p in params:                    # sin duplicados
            if id(p) not in seen:
                seen.add(id(p)); uniq.append(p)
        self.params = uniq
        self.lr = lr
        self.t = 0
        self.state = [dict() for _ in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        self.t += 1
        for p, s in zip(self.params, self.state):
            self._update(p, s)

    def _update(self, p, s):  # pragma: no cover
        raise NotImplementedError

    def _coupled_grad(self, p, wd):
        if wd and p.decay:
            return p.grad + wd * p.data
        return p.grad


class SGD(Optimizer):
    """SGD, momentum clasico (bola pesada) y Nesterov.

    momentum: v <- beta v + g ; theta <- theta - eta v
    nesterov: u <- beta u + g ; theta <- theta - eta (g + beta u)
    """

    def __init__(self, params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0):
        super().__init__(params, lr)
        self.beta, self.nesterov, self.wd = momentum, nesterov, weight_decay

    def _update(self, p, s):
        g = self._coupled_grad(p, self.wd)
        if self.beta == 0.0:
            p.data -= self.lr * g
            return
        v = s.get("v")
        v = g.copy() if v is None else self.beta * v + g
        s["v"] = v
        step = g + self.beta * v if self.nesterov else v
        p.data -= self.lr * step


class AdaGrad(Optimizer):
    """s <- s + g^2 ; theta <- theta - eta g / (sqrt(s) + eps)."""

    def __init__(self, params, lr=0.01, eps=1e-10, weight_decay=0.0):
        super().__init__(params, lr)
        self.eps, self.wd = eps, weight_decay

    def _update(self, p, s):
        g = self._coupled_grad(p, self.wd)
        s["s"] = s.get("s", 0.0) + g * g
        p.data -= self.lr * g / (np.sqrt(s["s"]) + self.eps)


class RMSProp(Optimizer):
    """v <- rho v + (1 - rho) g^2 ; theta <- theta - eta g / (sqrt(v) + eps)."""

    def __init__(self, params, lr=1e-3, rho=0.9, eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.rho, self.eps, self.wd = rho, eps, weight_decay

    def _update(self, p, s):
        g = self._coupled_grad(p, self.wd)
        s["v"] = self.rho * s.get("v", 0.0) + (1 - self.rho) * g * g
        p.data -= self.lr * g / (np.sqrt(s["v"]) + self.eps)


class Adam(Optimizer):
    """Adam con correccion de sesgo (Ec. 18).

    decoupled=False: weight_decay es L2 acoplada (lambda*theta entra en m y v).
    decoupled=True : AdamW (Ec. 19), theta <- theta - eta (m_hat/(sqrt(v_hat)+eps) + lambda theta).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, decoupled=False):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.wd, self.decoupled = eps, weight_decay, decoupled

    def _update(self, p, s):
        g = p.grad if self.decoupled else self._coupled_grad(p, self.wd)
        m = s["m"] = self.b1 * s.get("m", 0.0) + (1 - self.b1) * g
        v = s["v"] = self.b2 * s.get("v", 0.0) + (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        step = m_hat / (np.sqrt(v_hat) + self.eps)
        if self.decoupled and self.wd and p.decay:
            step = step + self.wd * p.data
        p.data -= self.lr * step


class AdamW(Adam):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, lr, betas, eps, weight_decay, decoupled=True)


OPTIMIZERS = {"sgd": SGD, "adagrad": AdaGrad, "rmsprop": RMSProp, "adam": Adam, "adamw": AdamW}


# ----------------------------------------------------------------------------
# Recorte por norma global: g <- g * min(1, c/||g||)
# ----------------------------------------------------------------------------
def clip_grad_norm(params, max_norm: float) -> float:
    if max_norm <= 0:
        raise ValueError("max_norm debe ser > 0")
    params = list(params)
    norm = math.sqrt(sum(float(np.sum(p.grad.astype(np.float64) ** 2)) for p in params))
    if not math.isfinite(norm):             # inf * 0 = NaN
        raise FloatingPointError(f"norma del gradiente no finita: {norm}")
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for p in params:
            p.grad *= scale
    return norm


def grad_norm(params) -> float:
    return math.sqrt(sum(float(np.sum(p.grad.astype(np.float64) ** 2)) for p in params))


# ----------------------------------------------------------------------------
# Planificadores: llamar a step() una vez por iteracion (o por epoca).
# ----------------------------------------------------------------------------
class LRScheduler:
    def __init__(self, optimizer: Optimizer):
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.t = 0

    def lr_at(self, t: int) -> float:  # pragma: no cover
        raise NotImplementedError

    def step(self) -> float:
        self.t += 1
        self.opt.lr = self.lr_at(self.t)
        return self.opt.lr


class StepLR(LRScheduler):
    def __init__(self, optimizer, step_size: int, gamma: float = 0.1):
        super().__init__(optimizer)
        self.step_size, self.gamma = step_size, gamma

    def lr_at(self, t):
        return self.base_lr * self.gamma ** (t // self.step_size)


class CosineAnnealingLR(LRScheduler):
    """eta_t = eta_min + 1/2 (eta_max - eta_min)(1 + cos(pi t / T)); restarts=True reinicia cada T."""

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0, restarts: bool = False):
        super().__init__(optimizer)
        self.T, self.eta_min, self.restarts = T_max, eta_min, restarts

    def lr_at(self, t):
        tt = t % self.T if self.restarts else min(t, self.T)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * tt / self.T))


class WarmupCosine(LRScheduler):
    """Calentamiento lineal eta_max (t+1) / T_w para t = 0..T_w-1 (indice desde 0, asi el
    primer paso ya usa eta_max / T_w > 0) y luego coseno hasta T_max."""

    def __init__(self, optimizer, warmup: int, T_max: int, eta_min: float = 0.0):
        super().__init__(optimizer)
        self.warmup, self.T, self.eta_min = warmup, T_max, eta_min
        optimizer.lr = self.lr_at(0)

    def lr_at(self, t):
        if t < self.warmup:
            return self.base_lr * (t + 1) / self.warmup
        tt = min(t - self.warmup, self.T - self.warmup)
        span = max(self.T - self.warmup, 1)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * tt / span))
