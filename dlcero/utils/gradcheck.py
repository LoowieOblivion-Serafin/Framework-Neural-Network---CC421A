"""Verificacion numerica del gradiente (Ec. 14).

Para un modulo aislado usamos L = sum(f(X) * G) con G aleatorio fijo, de modo que
dL/df = G y backward(G) debe devolver el VJP exacto.

    g_hat_j = (L(theta + h e_j) - L(theta - h e_j)) / ((theta_j + h) - (theta_j - h))
    r_j     = |g_j - g_hat_j| / max(|g_j|, |g_hat_j|, 1e-8)                  (Ec. 14)

float64, h = 1e-5, umbral rtol = 1e-7. El denominador usa el paso efectivamente
representado (no 2h), lo que elimina el error de representar theta_j +- h.

Resolucion numerica. La diferencia centrada no puede distinguir diferencias menores
que su error de redondeo, estimado como  atol = 2 eps max(M, 1) / h, con M la
masa absoluta de la suma que forma L: M = sum |f(X) * G| para un modulo aislado
(L = sum f*G tiene cancelaciones: con M = |L| el ruido medido en atencion llego a
3.6 atol; con la masa L1 no supero 0.24 atol en 40 semillas) y M = |L| para una
perdida escalar (suma de terminos no negativos).
Cada elemento se clasifica:

  * INCONCLUSO  si max(|g_j|, |g_hat_j|) < atol: la magnitud del gradiente esta por
                debajo de la resolucion; no se puede distinguir de 0 (p. ej. el sesgo
                de W_K en atencion, cuyo gradiente es 0 por estructura).
                Tambien si theta_j + h == theta_j - h (paso no representable).
  * FALLA       si |g_j - g_hat_j| > rtol * max(|g_j|, |g_hat_j|) + atol.
  * CORRECTO    en otro caso.

Un tensor es FAIL si algun elemento falla, INCONCLUSIVE si ningun elemento es
concluyente y PASS en otro caso. Contar como exactos los elementos bajo la
resolucion seria un error: un backward que devuelve 0 en f(x) = x + 1e12
(atol ~ 44) aprobaria con error 0. Con este criterio ese caso es INCONCLUSIVE.

Ademas: se congelan las mascaras de Dropout, se guardan y restauran los buffers
(running stats de BatchNorm) y los parametros, y se exige float64 en entrada y
parametros.
"""
from __future__ import annotations

import numpy as np

EPS = np.finfo(np.float64).eps
RTOL = 1e-7

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


def roundoff_atol(mass: float, h: float) -> float:
    """Estimacion del error de redondeo de la diferencia centrada (no es una cota rigurosa).

    mass = suma de valores absolutos de los terminos que forman L (o |L| si no hay
    cancelaciones)."""
    return 2 * EPS * max(abs(mass), 1.0) / h


def rel_error(g, g_hat, floor: float = 1e-8):
    """Ec. 14 pura, elemento a elemento."""
    return np.abs(g - g_hat) / np.maximum(np.maximum(np.abs(g), np.abs(g_hat)), floor)


def classify(g, g_hat, atol, rtol=RTOL):
    """Devuelve (estado, estadisticas) para un tensor; ver docstring del modulo."""
    g = np.asarray(g, dtype=np.float64)
    g_hat = np.asarray(g_hat, dtype=np.float64)
    scale = np.maximum(np.abs(g), np.abs(g_hat))
    diff = np.abs(g - g_hat)
    inconclusive = ~np.isfinite(g_hat) | (scale < atol)
    fail = ~inconclusive & ((diff > rtol * scale + atol) | ~np.isfinite(g))
    conclusive = ~inconclusive
    r = rel_error(g, g_hat)
    r_c = np.where(diff <= atol, 0.0, r)[conclusive]
    if fail.any():
        status = FAIL
    elif not conclusive.any():
        status = INCONCLUSIVE
    else:
        status = PASS
    stats = {"status": status,
             "rel": float(r_c.max()) if r_c.size else float("nan"),   # Ec. 14, elementos concluyentes
             "rel_raw": float(np.nan_to_num(r, nan=np.inf).max()) if r.size else float("nan"),
             "abs": float(np.nan_to_num(diff, nan=np.inf).max()) if diff.size else float("nan"),
             # margen = diff / tolerancia sobre elementos concluyentes (< 1 aprueba)
             "margin": float(np.nan_to_num(diff / (rtol * scale + atol), nan=np.inf)[conclusive].max())
             if conclusive.any() else float("nan"),
             "atol": float(atol), "n": int(g.size), "n_fail": int(fail.sum()),
             "n_inconclusive": int(inconclusive.sum())}
    return status, stats


def _summary(stats, detailed):
    if detailed:
        return stats
    # forma compacta para tests: error relativo si PASS, inf si FAIL, nan si INCONCLUSIVE
    if stats["status"] == FAIL:
        return float("inf")
    if stats["status"] == INCONCLUSIVE:
        return float("nan")
    return stats["rel"]


def _numeric_grad(f, arr, idxs, h):
    out = np.zeros(len(idxs))
    for n, ix in enumerate(idxs):
        old = arr[ix]
        try:
            arr[ix] = old + h
            up = arr[ix]
            fp = f()
            arr[ix] = old - h
            dn = arr[ix]
            fm = f()
        finally:
            arr[ix] = old                         # se restaura aunque f() falle
        den = float(up) - float(dn)
        out[n] = (fp - fm) / den if den != 0 else np.nan
    return out


def _sample_indices(shape, max_checks, rng):
    size = int(np.prod(shape))
    if size == 0:
        return []
    flat = np.arange(size) if size <= max_checks else rng.choice(size, max_checks, replace=False)
    return [np.unravel_index(i, shape) for i in flat]


class _Frozen:
    """Congela Dropout y guarda/restaura buffers (running stats) y parametros."""

    def __init__(self, module):
        self.module = module

    def __enter__(self):
        from ..nn.dropout import Dropout
        mods = list(self.module.modules())
        self.drop = [(m, m.frozen) for m in mods if isinstance(m, Dropout)]
        for m, _ in self.drop:
            m.frozen = True
        self.bufs = [(m, b, np.copy(getattr(m, b))) for m in mods for b in getattr(m, "_buffers", ())]
        self.params = [(p, p.data.copy()) for p in self.module.parameters()]
        for p, _ in self.params:
            if p.data.dtype != np.float64:
                raise TypeError(f"gradcheck exige parametros float64; {p.name!r} es {p.data.dtype}. "
                                "Construye el modulo despues de dl.set_default_dtype(np.float64).")
        return self

    def restore_buffers(self):
        for m, b, v in self.bufs:
            setattr(m, b, np.copy(v))

    def __exit__(self, *exc):
        for m, fr in self.drop:
            m.frozen = fr
        self.restore_buffers()
        for p, v in self.params:
            p.data[...] = v
        return False


def _as_input(x):
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.floating):
        return np.array(x, dtype=np.float64)
    return x


def gradcheck_module(module, x, h: float = 1e-5, max_checks: int = 200, seed: int = 0,
                     check_input: bool = True, forward_kwargs=None, detailed: bool = False,
                     rtol: float = RTOL):
    """Compara backward() del modulo con diferencias centradas.

    detailed=False: {tensor: error relativo} (inf = FAIL, nan = INCONCLUSIVE).
    detailed=True : {tensor: dict con status, rel, rel_raw, abs, atol, n, n_fail, n_inconclusive}.
    """
    rng = np.random.default_rng(seed)
    forward_kwargs = forward_kwargs or {}
    x = _as_input(x)
    results = {}
    with _Frozen(module) as fz:
        y = module.forward(x, **forward_kwargs)
        G = rng.standard_normal(y.shape)

        def loss():
            fz.restore_buffers()
            return float(np.sum(module.forward(x, **forward_kwargs) * G))

        module.zero_grad()
        fz.restore_buffers()
        atol = roundoff_atol(float(np.sum(np.abs(module.forward(x, **forward_kwargs) * G))), h)
        dx = module.backward(G)
        grads = {name: p.grad.copy() for name, p in module.named_parameters()}

        if check_input and dx is not None and np.issubdtype(x.dtype, np.floating):
            idxs = _sample_indices(x.shape, max_checks, rng)
            ana = np.array([dx[i] for i in idxs])
            num = _numeric_grad(loss, x, idxs, h)
            results["input"] = _summary(classify(ana, num, atol, rtol)[1], detailed)
        for name, p in module.named_parameters():
            idxs = _sample_indices(p.data.shape, max_checks, rng)
            ana = np.array([grads[name][i] for i in idxs])
            num = _numeric_grad(loss, p.data, idxs, h)
            results[name] = _summary(classify(ana, num, atol, rtol)[1], detailed)
    return results


def gradcheck_loss(loss_fn, z, y, h: float = 1e-5, detailed: bool = False, rtol: float = RTOL):
    """Verifica dL/dz de una perdida (softmax+CE, MSE, ...)."""
    z = np.array(z, dtype=np.float64)
    atol = roundoff_atol(loss_fn.forward(z, y), h)
    ana = loss_fn.backward().copy()
    idxs = [np.unravel_index(i, z.shape) for i in range(z.size)]
    num = _numeric_grad(lambda: loss_fn.forward(z, y), z, idxs, h)
    return _summary(classify(np.array([ana[i] for i in idxs]), num, atol, rtol)[1], detailed)


def gradcheck_model(model, loss_fn, x, y, h: float = 1e-5, max_checks: int = 50, seed: int = 0,
                    detailed: bool = False, rtol: float = RTOL):
    """Verificacion de extremo a extremo: modelo + perdida."""
    rng = np.random.default_rng(seed)
    x = _as_input(x)
    res = {}
    with _Frozen(model) as fz:
        def loss():
            fz.restore_buffers()
            return loss_fn.forward(model.forward(x), y)

        model.zero_grad()
        atol = roundoff_atol(loss(), h)
        model.backward(loss_fn.backward())
        grads = {name: p.grad.copy() for name, p in model.named_parameters()}
        for name, p in model.named_parameters():
            idxs = _sample_indices(p.data.shape, max_checks, rng)
            ana = np.array([grads[name][i] for i in idxs])
            num = _numeric_grad(loss, p.data, idxs, h)
            res[name] = _summary(classify(ana, num, atol, rtol)[1], detailed)
    return res
