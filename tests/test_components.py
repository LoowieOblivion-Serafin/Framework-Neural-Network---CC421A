"""Pruebas de optimizadores, inicializadores, planificadores y del propio gradcheck."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dlcero as dl  # noqa: E402
from dlcero import init as I  # noqa: E402
from dlcero import nn, optim  # noqa: E402
from dlcero.core import Parameter  # noqa: E402
from dlcero.utils import gradcheck_module  # noqa: E402


@pytest.fixture(autouse=True)
def float64():
    dl.set_default_dtype(np.float64)
    dl.manual_seed(0)
    yield
    dl.set_default_dtype(np.float32)


# ------------------------------------------------------- el gradcheck detecta errores
class BuggyTanh(nn.Tanh):
    def backward(self, g):
        return g * (1.0 - self._a)            # error tipico: falta el cuadrado


class BuggyLinear(nn.Linear):
    def backward(self, dz):
        self.W.grad += dz.T @ self._x
        self.b.grad += dz.sum(axis=0)
        return dz @ self.W.data * 0.999       # error sutil de 0.1 %


def test_gradcheck_catches_wrong_derivative():
    res = gradcheck_module(BuggyTanh(), np.random.default_rng(0).standard_normal((3, 4)))
    assert res["input"] > 1e-3


def test_gradcheck_catches_subtle_scale_bug():
    res = gradcheck_module(BuggyLinear(4, 3), np.random.default_rng(0).standard_normal((3, 4)))
    assert res["input"] > 1e-4 and res["W"] < 1e-7


# ------------------------------------------------------- inicializadores (Tabla 5)
@pytest.mark.parametrize("name,target", [
    ("lecun_normal", lambda i, o: 1 / i), ("lecun_uniform", lambda i, o: 1 / i),
    ("xavier_normal", lambda i, o: 2 / (i + o)), ("xavier_uniform", lambda i, o: 2 / (i + o)),
    ("he_normal", lambda i, o: 2 / i), ("he_uniform", lambda i, o: 2 / i)])
def test_init_variance(name, target):
    W = I.get(name)((400, 300))               # n_out = 400, n_in = 300
    assert abs(W.var() / target(300, 400) - 1) < 0.03


def test_conv_fans():
    assert I.fans((16, 3, 5, 5)) == (75, 400)


def test_orthogonal():
    Q = I.orthogonal((20, 20))
    assert np.allclose(Q @ Q.T, np.eye(20), atol=1e-10)
    assert np.allclose(np.linalg.svd(I.orthogonal((10, 30)), compute_uv=False), 1.0)


# ------------------------------------------------------- optimizadores (Tabla 6)
def _param(v):
    return Parameter(np.array(v, dtype=float))


def test_sgd_step():
    p = _param([1.0, -2.0]); p.grad[:] = [0.5, 1.0]
    optim.SGD([p], lr=0.1).step()
    assert np.allclose(p.data, [0.95, -2.1])


def test_momentum_and_nesterov_follow_table6():
    p = _param([0.0]); opt = optim.SGD([p], lr=0.1, momentum=0.9)
    for _ in range(2):
        p.grad[:] = 1.0; opt.step()
    assert np.isclose(p.data[0], -0.1 * 1.0 - 0.1 * 1.9)     # v1 = 1, v2 = 1.9
    q = _param([0.0]); opt = optim.SGD([q], lr=0.1, momentum=0.9, nesterov=True)
    q.grad[:] = 1.0; opt.step()
    assert np.isclose(q.data[0], -0.1 * (1 + 0.9 * 1))       # theta -= eta (g + beta u)


def test_adam_first_step_is_lr_times_sign():
    """Con correccion de sesgo, m_hat1 = g y v_hat1 = g^2: el primer paso vale eta*sign(g)."""
    p = _param([1.0, 1.0, 1.0]); p.grad[:] = [3.0, -1e-3, 50.0]
    optim.Adam([p], lr=0.01).step()
    assert np.allclose(p.data, 1.0 - 0.01 * np.sign([3.0, -1e-3, 50.0]), atol=1e-6)


def test_adamw_differs_from_adam_l2():
    """L2 acoplada se divide por sqrt(v_hat); el decaimiento desacoplado no (Seccion 3.6)."""
    a, b = _param([1.0, 1.0]), _param([1.0, 1.0])
    oa = optim.Adam([a], lr=0.1, weight_decay=0.1)
    ob = optim.AdamW([b], lr=0.1, weight_decay=0.1)
    for _ in range(5):
        a.grad[:] = [10.0, 0.01]; b.grad[:] = [10.0, 0.01]
        oa.step(); ob.step()
    assert not np.allclose(a.data, b.data)


def test_weight_decay_skips_biases():
    lin = nn.Linear(3, 2)
    b0 = lin.b.data.copy() + 1.0; lin.b.data[:] = b0
    opt = optim.SGD(lin.parameters(), lr=0.1, weight_decay=1.0)
    opt.zero_grad(); opt.step()
    assert np.allclose(lin.b.data, b0)


@pytest.mark.parametrize("make", [
    lambda ps: optim.SGD(ps, lr=0.1), lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9),
    lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True),
    lambda ps: optim.AdaGrad(ps, lr=0.5), lambda ps: optim.RMSProp(ps, lr=0.01),
    lambda ps: optim.Adam(ps, lr=0.05), lambda ps: optim.AdamW(ps, lr=0.05, weight_decay=0.0)])
def test_optimizers_minimise_quadratic(make):
    A = np.array([1.0, 10.0])
    p = _param([-4.0, 1.5]); opt = make([p])
    for _ in range(500):
        p.grad[:] = A * p.data; opt.step()
    assert 0.5 * np.sum(A * p.data ** 2) < 1e-2


def test_clip_grad_norm():
    p, q = _param([3.0]), _param([4.0])
    p.grad[:] = 3.0; q.grad[:] = 4.0
    n = optim.clip_grad_norm([p, q], 1.0)
    assert np.isclose(n, 5.0) and np.isclose(np.hypot(p.grad[0], q.grad[0]), 1.0)
    assert np.isclose(p.grad[0] / q.grad[0], 0.75)            # conserva la direccion


def test_schedulers():
    p = _param([0.0]); opt = optim.SGD([p], lr=1.0)
    cos = optim.CosineAnnealingLR(opt, T_max=10)
    lrs = [cos.step() for _ in range(10)]
    assert np.isclose(lrs[4], 0.5) and np.isclose(lrs[-1], 0.0)
    opt.lr = 1.0
    w = optim.WarmupCosine(opt, warmup=4, T_max=20)
    first = [w.step() for _ in range(4)]
    assert np.allclose(first[:3], [0.5, 0.75, 1.0]) and first[3] <= 1.0
    opt.lr = 1.0
    s = optim.StepLR(opt, step_size=3, gamma=0.1)
    assert np.allclose([s.step() for _ in range(6)], [1, 1, 0.1, 0.1, 0.1, 0.01])


# ------------------------------------------------------- modos train/eval y guardado
def test_state_dict_roundtrip(tmp_path):
    m = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    m(np.random.default_rng(0).standard_normal((8, 3)))
    path = str(tmp_path / "m.npz")
    m.save(path)
    m2 = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    m2.load(path)
    x = np.random.default_rng(1).standard_normal((5, 3))
    assert np.allclose(m.eval()(x), m2.eval()(x))
