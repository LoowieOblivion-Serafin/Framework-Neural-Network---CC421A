"""Pruebas de casos limite (parte 1).

Cubren propiedades que el gradient checking NO verifica: estado entre llamadas,
modos train/eval, estabilidad numerica, validacion de formas y semantica de
optimizadores. Las marcadas "FALLABA" fallaban antes de las correcciones.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dlcero as dl  # noqa: E402
from dlcero import nn, optim  # noqa: E402
from dlcero.core import Parameter  # noqa: E402
from dlcero.losses import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss  # noqa: E402


@pytest.fixture(autouse=True)
def setup():
    dl.set_default_dtype(np.float64)
    dl.manual_seed(42)
    yield
    dl.set_default_dtype(np.float32)


X3 = np.array([[1., 2.], [3., 5.], [7., 9.]])
G3 = np.array([[1., 2.], [3., -1.], [2., 4.]])


# 1. FALLABA: BatchNorm debe usar el modo del forward, no el activo en backward
def test_batchnorm_cached_training_mode():
    bn = nn.BatchNorm1d(2)
    bn(X3); ref = bn.backward(G3).copy()
    bn.zero_grad(); bn(X3); bn.eval()
    assert np.allclose(bn.backward(G3), ref)


# 2. FALLABA: lote unitario en entrenamiento -> error explicito, no running_var -> 0
def test_batchnorm_rejects_single_sample_in_training():
    with pytest.raises(ValueError):
        nn.BatchNorm1d(2)(np.array([[3., 4.]]))
    bn = nn.BatchNorm1d(2); bn(X3); bn.eval()
    assert bn(np.array([[3., 4.]])).shape == (1, 2)        # en eval si se permite


# 3. BatchNorm: running stats convergen a media y varianza insesgada; eval las usa
def test_batchnorm_running_stats_and_eval():
    bn = nn.BatchNorm1d(2, momentum=1.0)
    bn(X3)
    assert np.allclose(bn.running_mean, X3.mean(0))
    assert np.allclose(bn.running_var, X3.var(0, ddof=1))
    bn.eval()
    expected = (X3 - X3.mean(0)) / np.sqrt(X3.var(0, ddof=1) + bn.eps)
    assert np.allclose(bn(X3), expected)


# 4. Conv2d: ventanas superpuestas suman en col2im (kernel de unos, G de unos)
def test_conv2d_overlapping_windows_count():
    conv = nn.Conv2d(1, 1, 3, stride=1, padding=0)
    conv.K.data[...] = 1.0
    x = np.zeros((1, 1, 5, 5))
    conv(x)
    dx = conv.backward(np.ones((1, 1, 3, 3)))
    # el pixel central pertenece a las 9 ventanas; la esquina a 1
    assert dx[0, 0, 2, 2] == 9 and dx[0, 0, 0, 0] == 1 and dx[0, 0, 0, 2] == 3


# 5. Atencion causal: la salida en t no depende de tokens posteriores (forward y backward)
def test_causal_attention_independence():
    mha = nn.MultiHeadAttention(8, 2, causal=True)
    x = np.random.default_rng(0).standard_normal((1, 5, 8))
    y1 = mha(x).copy()
    x2 = x.copy(); x2[0, 3:] += 10.0
    y2 = mha(x2)
    assert np.allclose(y1[0, :3], y2[0, :3])
    mha(x)
    g = np.zeros((1, 5, 8)); g[0, 1] = 1.0                  # perdida solo en t = 1
    dx = mha.backward(g)
    assert np.allclose(dx[0, 2:], 0.0)


# 6. Dropout: escala 1/p en train, identidad en eval, backward con la misma mascara
def test_dropout_scaling_and_eval():
    d = nn.Dropout(0.25)
    x = np.ones((4, 1000))
    y = d(x)
    assert set(np.unique(y)) <= {0.0, 4.0}
    assert np.array_equal(d.backward(np.ones_like(x)), y)
    assert np.array_equal(d.eval()(x), x)
    with pytest.raises(ValueError):
        nn.Dropout(0.0)


# 7. AdamW vs Adam: el decay desacoplado no entra en los momentos; sesgos exentos
def test_adamw_decoupled_and_bias_exempt():
    w = Parameter(np.array([2.0])); b = Parameter(np.array([2.0]), decay=False)
    opt = optim.AdamW([w, b], lr=0.1, weight_decay=0.5)
    w.grad[:] = 0.0; b.grad[:] = 0.0
    opt.step()
    assert np.isclose(w.data[0], 2.0 * (1 - 0.1 * 0.5))      # solo decaimiento
    assert b.data[0] == 2.0
    assert np.all(opt.state[0]["m"] == 0)                     # momentos sin lambda*theta


# 8. FALLABA: CrossEntropy invariante a desplazar todos los logits (cancelacion)
@pytest.mark.parametrize("shift", [0.0, 1e6, 1e12])
def test_cross_entropy_shift_invariance(shift):
    # hasta 1e12 los logits desplazados siguen siendo representables en float64
    # (con 1e16 el espaciado es 2 y la ENTRADA ya pierde la informacion)
    z = np.array([[0.0, 0.0], [1.0, -1.0]])
    y = np.array([0, 1])
    ce = CrossEntropyLoss()
    ref = ce(z, y)
    assert np.isclose(ce(z + shift, y), ref, rtol=1e-6)


def test_cross_entropy_huge_equal_logits():
    assert np.isclose(CrossEntropyLoss()(np.array([[1e16, 1e16]]), np.array([0])), np.log(2))


# 9. FALLABA: carga estricta de formas
def test_load_state_dict_rejects_wrong_shape():
    a = nn.Linear(3, 2)
    st = a.state_dict(); st["b"] = np.array([7.0])
    with pytest.raises(ValueError):
        a.load_state_dict(st)


# 10. Planificadores en las fronteras
def test_scheduler_boundaries():
    p = Parameter(np.zeros(1))
    opt = optim.SGD([p], lr=1.0)
    w = optim.WarmupCosine(opt, warmup=4, T_max=10)
    assert np.isclose(opt.lr, 0.25)                           # t = 0 ya es > 0
    lrs = [w.step() for _ in range(12)]
    assert max(lrs) <= 1.0 + 1e-12 and np.isclose(lrs[-1], 0.0)


# --- validaciones adicionales -------------------------
def test_bce_rejects_broadcasting():          # FALLABA: gradiente de forma (4,4)
    with pytest.raises(ValueError):
        BCEWithLogitsLoss()(np.zeros((4, 1)), np.array([0., 1, 0, 1]))
    with pytest.raises(ValueError):
        MSELoss()(np.zeros((4, 1)), np.zeros(4))


def test_labels_and_indices_validated():      # FALLABA: -1 indexaba desde el final
    with pytest.raises(ValueError):
        CrossEntropyLoss()(np.zeros((1, 3)), np.array([-1]))
    with pytest.raises(IndexError):
        nn.Embedding(5, 2)(np.array([[-1]]))


def test_stable_sigmoid_tails():              # FALLABA: sigma(-40) daba 0
    from dlcero.nn.recurrent import _sigmoid
    assert np.isclose(_sigmoid(np.array(-40.0)), 1 / (1 + np.exp(40)), rtol=1e-12, atol=0)
    s = BCEWithLogitsLoss(); s(np.array([[-40.0]]), np.array([[0.0]]))
    assert s.backward()[0, 0] > 0


def test_optimizer_dedupes_and_clip_validates():
    p = Parameter(np.array([1.0])); p.grad[:] = 1.0
    optim.SGD([p, p], lr=0.1).step()
    assert np.isclose(p.data[0], 0.9)                         # una sola actualizacion
    p.grad[:] = np.inf
    with pytest.raises(FloatingPointError):
        optim.clip_grad_norm([p], 1.0)
