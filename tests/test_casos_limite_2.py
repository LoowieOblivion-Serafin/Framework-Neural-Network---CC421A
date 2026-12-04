"""Pruebas de casos limite (parte 2): activaciones en valores extremos, inicializadores,
Residual, metricas y modos de train.py, ventanas de char_batches y robustez del
gradient checking. Las marcadas "antes ..." fallaban antes de su correccion.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dlcero as dl  # noqa: E402
from dlcero import init, nn  # noqa: E402
from dlcero.core import Module  # noqa: E402
from dlcero.data import DataLoader, char_batches  # noqa: E402
from dlcero.losses import CrossEntropyLoss  # noqa: E402
from dlcero.optim import SGD  # noqa: E402
from dlcero.train import EarlyStopping, evaluate, fit, predict  # noqa: E402
from dlcero.utils import gradcheck_module  # noqa: E402


@pytest.fixture(autouse=True)
def float64():
    dl.set_default_dtype(np.float64)
    dl.manual_seed(7)
    yield
    dl.set_default_dtype(np.float32)


# ----------------------------------------------------------------- init.py
@pytest.mark.parametrize("name,var", [
    ("lecun_normal", lambda fi, fo: 1 / fi), ("lecun_uniform", lambda fi, fo: 1 / fi),
    ("xavier_normal", lambda fi, fo: 2 / (fi + fo)), ("xavier_uniform", lambda fi, fo: 2 / (fi + fo)),
    ("he_normal", lambda fi, fo: 2 / fi), ("he_uniform", lambda fi, fo: 2 / fi),
])
def test_init_variances_dense_and_conv(name, var):
    fn = init.get(name)
    for shape in [(300, 400), (64, 16, 3, 3)]:
        fi, fo = init.fans(shape)
        W = fn(shape)
        assert abs(W.var() / var(fi, fo) - 1) < 0.05, (name, shape, W.var(), var(fi, fo))


def test_fans_conv():
    assert init.fans((8, 3, 5, 5)) == (75, 200)


@pytest.mark.parametrize("shape", [(6, 6), (4, 9), (9, 4)])
def test_orthogonal(shape):
    W = init.orthogonal(shape, gain=2.0)
    s = np.linalg.svd(W, compute_uv=False)
    assert np.allclose(s, 2.0)


# ----------------------------------------------------------------- activation.py
def test_sigmoid_derivative_tail():                      # antes 0 exacto en z = 40
    s = nn.Sigmoid()
    z = np.array([40.0, -40.0, 0.0])
    s(z)
    g = s.backward(np.ones(3))
    ref = np.exp(-40.0) / (1 + np.exp(-40.0)) ** 2
    assert np.allclose(g[:2], ref, rtol=1e-12) and g[2] == 0.25


def test_tanh_derivative_tail():                         # antes 0 exacto en z = 20
    t = nn.Tanh()
    t(np.array([20.0, -20.0]))
    g = t.backward(np.ones(2))
    ref = 1 / np.cosh(20.0) ** 2
    assert np.allclose(g, ref, rtol=1e-12)


def test_gelu_negative_tail():                           # antes -0.0 en z = -10
    from scipy.stats import norm
    y = nn.GELU()(np.array([-10.0]))
    ref = -10.0 * norm.cdf(-10.0)
    assert y[0] < 0 and math.isclose(y[0], ref, rel_tol=1e-12)


def test_relu_infinities():                              # antes NaN con -inf
    y = nn.ReLU()(np.array([-np.inf, np.inf, -1.0, 2.0]))
    assert np.array_equal(y, [0.0, np.inf, 0.0, 2.0])


# ----------------------------------------------------------------- container.py
def test_residual_rejects_broadcasting():
    with pytest.raises(ValueError):
        nn.Residual(nn.Linear(4, 1))(np.ones((3, 4)))


# ----------------------------------------------------------------- train.py
class _Seq(Module):
    """Clasificador de tokens: (m, T, d) -> (m, T, C)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 2)

    def forward(self, x):
        return self.lin.forward(x)

    def backward(self, g):
        return self.lin.backward(g)


def test_token_accuracy_is_per_label():                  # antes podia dar 4.0
    model = _Seq()
    X = np.random.default_rng(0).standard_normal((5, 4, 3))
    y = np.argmax(model(X), axis=-1)                     # todas correctas
    _, acc = evaluate(model, CrossEntropyLoss(), X, y)
    assert acc == 1.0


def test_evaluate_and_predict_preserve_mode():
    model = nn.Sequential(nn.Linear(3, 2), nn.Dropout(0.5)).eval()
    X, y = np.ones((4, 3)), np.zeros(4, dtype=int)
    evaluate(model, CrossEntropyLoss(), X, y)
    predict(model, X)
    assert not any(m.training for m in model.modules())
    model.train()
    evaluate(model, CrossEntropyLoss(), X, y)
    assert all(m.training for m in model.modules())


def test_early_stopping_monitor_val_loss_restores_best():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 4)); y = (X[:, 0] > 0).astype(int)
    model = nn.Sequential(nn.Linear(4, 2))
    es = EarlyStopping(patience=2, mode="min", monitor="val_loss")
    hist = fit(model, CrossEntropyLoss(), SGD(model.parameters(), lr=0.5),
               DataLoader(X, y, 16), val_data=(X, y), epochs=6, early_stopping=es, verbose=False)
    best = min(h["val_loss"] for h in hist)
    assert es.best == best
    vl, _ = evaluate(model, CrossEntropyLoss(), X, y)
    assert math.isclose(vl, best, rel_tol=1e-12)          # se restauro el mejor estado


def test_early_stopping_validates_args():
    with pytest.raises(ValueError):
        EarlyStopping(mode="maxx")


def test_clip_zero_rejected():                            # antes clip=0 desactivaba en silencio
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        fit(model, CrossEntropyLoss(), SGD(model.parameters(), lr=0.1),
            DataLoader(np.ones((4, 2)), np.zeros(4, dtype=int), 2), clip=0, verbose=False)


# ----------------------------------------------------------------- data.py
def test_char_batches_reaches_last_start():               # el ultimo inicio era inalcanzable
    N, T = 6, 2                                           # inicios validos 0..3
    ids = np.arange(N)
    starts = set()
    for x, y in char_batches(ids, batch_size=64, seq_len=T, n_batches=5):
        assert np.array_equal(y, x + 1)
        starts.update(x[:, 0].tolist())
    assert starts == {0, 1, 2, 3}


def test_char_batches_minimal_corpus():                   # N = T + 1 -> un unico inicio
    x, y = next(char_batches(np.arange(4), batch_size=2, seq_len=3, n_batches=1))
    assert x.tolist() == [[0, 1, 2]] * 2 and y.tolist() == [[1, 2, 3]] * 2
    with pytest.raises(ValueError):
        next(char_batches(np.arange(3), batch_size=1, seq_len=3, n_batches=1))


def test_dataloader_validates():
    with pytest.raises(ValueError):
        DataLoader(np.ones((4, 2)), np.ones(3))


# ----------------------------------------------------------------- utils/gradcheck.py
class _BadOffset(Module):
    """f(x) = x + 1e12 con backward erroneo (0). La diferencia centrada no tiene
    resolucion para verlo (atol ~ 44); antes se aprobaba con error 0."""

    def forward(self, x):
        return x + 1e12

    def backward(self, g):
        return 0 * g


def test_gradcheck_does_not_pass_unresolvable_wrong_backward():
    res = gradcheck_module(_BadOffset(), np.random.default_rng(0).standard_normal((3, 4)), detailed=True)
    assert res["input"]["status"] != "PASS"


def test_gradcheck_detects_wrong_backward_when_resolvable():
    class Bad(Module):
        def forward(self, x):
            return x

        def backward(self, g):
            return 0.999 * g
    res = gradcheck_module(Bad(), np.random.default_rng(0).standard_normal((3, 4)), detailed=True)
    assert res["input"]["status"] == "FAIL"


def test_gradcheck_freezes_dropout_automatically():       # antes error ~1
    res = gradcheck_module(nn.Dropout(0.5), np.random.default_rng(1).standard_normal((4, 6)), detailed=True)
    assert res["input"]["status"] == "PASS"


def test_gradcheck_preserves_batchnorm_running_stats():
    bn = nn.BatchNorm1d(3)
    rm, rv = bn.running_mean.copy(), bn.running_var.copy()
    gradcheck_module(bn, np.random.default_rng(2).standard_normal((5, 3)) * 3)
    assert np.array_equal(rm, bn.running_mean) and np.array_equal(rv, bn.running_var)


def test_gradcheck_rejects_float32_parameters():           # antes error 1e-3 engañoso
    dl.set_default_dtype(np.float32)
    lin = nn.Linear(3, 2)
    dl.set_default_dtype(np.float64)
    with pytest.raises(TypeError):
        gradcheck_module(lin, np.ones((2, 3)))


def test_gradcheck_restores_parameters():
    lin = nn.Linear(3, 2)
    W = lin.W.data.copy()
    gradcheck_module(lin, np.ones((2, 3)))
    assert np.array_equal(W, lin.W.data)
