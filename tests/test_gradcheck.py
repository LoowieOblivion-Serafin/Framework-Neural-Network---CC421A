"""Hito H2: todos los backward superan gradient checking con error relativo < 1e-7 (Ec. 14).

Ejecutar:  python -m pytest -q tests
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dlcero as dl  # noqa: E402
from dlcero import nn  # noqa: E402
from dlcero.losses import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss  # noqa: E402
from dlcero.utils import gradcheck_loss, gradcheck_model, gradcheck_module  # noqa: E402

TOL = 1e-7


@pytest.fixture(autouse=True)
def float64():
    dl.set_default_dtype(np.float64)
    dl.manual_seed(1234)
    yield
    dl.set_default_dtype(np.float32)


def R(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def assert_ok(res, tol=TOL):
    bad = {k: v for k, v in res.items() if not v < tol}
    assert not bad, f"errores relativos sobre {tol}: {bad} (todos: {res})"


# ----------------------------------------------------------------- capas densas
@pytest.mark.parametrize("init", ["he_normal", "xavier_uniform", "lecun_normal"])
def test_linear(init):
    assert_ok(gradcheck_module(nn.Linear(7, 5, init=init), R(4, 7)))


def test_linear_3d_input():
    assert_ok(gradcheck_module(nn.Linear(6, 4), R(2, 3, 6)))


@pytest.mark.parametrize("act", [nn.Sigmoid, nn.Tanh, nn.ReLU, nn.LeakyReLU, nn.GELU])
def test_activations(act):
    assert_ok(gradcheck_module(act(), R(5, 6)))


def test_mlp_sequential():
    model = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 3))
    assert_ok(gradcheck_module(model, R(4, 6)))


def test_residual():
    assert_ok(gradcheck_module(nn.Residual(nn.Sequential(nn.Linear(5, 5), nn.Tanh())), R(3, 5)))


# ----------------------------------------------------------------- perdidas
def test_softmax_cross_entropy():
    y = np.array([0, 2, 1, 2])
    assert gradcheck_loss(CrossEntropyLoss(), R(4, 3), y) < TOL


def test_label_smoothing():
    y = np.array([0, 2, 1, 2])
    assert gradcheck_loss(CrossEntropyLoss(label_smoothing=0.1), R(4, 3), y) < TOL


def test_cross_entropy_sequence():
    y = np.random.default_rng(0).integers(0, 5, size=(2, 3))
    assert gradcheck_loss(CrossEntropyLoss(), R(2, 3, 5), y) < TOL


def test_mse_and_bce():
    assert gradcheck_loss(MSELoss(), R(4, 2), R(4, 2, seed=1)) < TOL
    yb = (np.random.default_rng(0).random((4, 2)) > 0.5).astype(float)
    assert gradcheck_loss(BCEWithLogitsLoss(), R(4, 2), yb) < TOL


def test_end_to_end_mlp_with_loss():
    model = nn.Sequential(nn.Linear(6, 10), nn.GELU(), nn.Linear(10, 4))
    res = gradcheck_model(model, CrossEntropyLoss(), R(8, 6), np.arange(8) % 4)
    assert_ok(res)


# ----------------------------------------------------------------- regularizacion
def test_dropout_frozen_mask():
    d = nn.Dropout(p_keep=0.7)
    d.frozen = True
    assert_ok(gradcheck_module(d, R(4, 6)))


def test_dropout_eval_is_identity():
    d = nn.Dropout(p_keep=0.5).eval()
    x = R(3, 4)
    assert np.array_equal(d(x), x)


def test_dropout_unbiased():
    d = nn.Dropout(p_keep=0.8)
    x = np.ones((2000, 50))
    assert abs(d(x).mean() - 1.0) < 0.01           # E[a~] = a


def test_l2_l1_penalty_gradients():
    from dlcero.losses import l1_penalty, l2_penalty
    lin = nn.Linear(3, 2)
    lin.zero_grad()
    l2_penalty(lin.parameters(), 0.1)
    assert np.allclose(lin.W.grad, 0.1 * lin.W.data) and np.all(lin.b.grad == 0)
    lin.zero_grad()
    l1_penalty(lin.parameters(), 0.1)
    assert np.allclose(lin.W.grad, 0.1 * np.sign(lin.W.data))


# ----------------------------------------------------------------- normalizacion
def test_batchnorm1d_train():
    assert_ok(gradcheck_module(nn.BatchNorm1d(5), R(6, 5) * 3 + 1))


def test_batchnorm1d_eval():
    bn = nn.BatchNorm1d(5)
    bn(R(20, 5))
    bn.eval()
    assert_ok(gradcheck_module(bn, R(6, 5)))


def test_batchnorm2d():
    assert_ok(gradcheck_module(nn.BatchNorm2d(3), R(4, 3, 3, 3)))


def test_layernorm():
    assert_ok(gradcheck_module(nn.LayerNorm(6), R(2, 3, 6) * 2 + 0.5))


# ----------------------------------------------------------------- convolucion
@pytest.mark.parametrize("stride,pad", [(1, 0), (1, 1), (2, 1)])
def test_conv2d(stride, pad):
    assert_ok(gradcheck_module(nn.Conv2d(2, 3, 3, stride=stride, padding=pad), R(2, 2, 5, 5)))


def test_conv2d_matches_naive_loop():
    """La convolucion via im2col coincide con la definicion (Ec. 23)."""
    conv = nn.Conv2d(2, 3, 3, stride=2, padding=1)
    x = R(2, 2, 6, 5)
    y = conv(x)
    K, b, s, p = conv.K.data, conv.b.data, 2, 1
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    ref = np.zeros_like(y)
    for n in range(x.shape[0]):
        for o in range(3):
            for i in range(y.shape[2]):
                for j in range(y.shape[3]):
                    ref[n, o, i, j] = b[o] + np.sum(K[o] * xp[n, :, s * i:s * i + 3, s * j:s * j + 3])
    assert np.allclose(y, ref)


def test_maxpool_avgpool():
    assert_ok(gradcheck_module(nn.MaxPool2d(2), R(2, 3, 4, 4)))
    assert_ok(gradcheck_module(nn.AvgPool2d(2), R(2, 3, 4, 4)))
    assert_ok(gradcheck_module(nn.GlobalAvgPool2d(), R(2, 3, 4, 4)))


def test_small_cnn_end_to_end():
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(4, 4, 3), nn.Tanh(), nn.Flatten(), nn.Linear(4 * 1 * 1, 3))
    assert_ok(gradcheck_model(model, CrossEntropyLoss(), R(3, 1, 6, 6), np.array([0, 1, 2])))


# ----------------------------------------------------------------- recurrentes
def test_rnn_bptt():
    assert_ok(gradcheck_module(nn.RNN(3, 4), R(2, 5, 3)))


def test_lstm_bptt():
    assert_ok(gradcheck_module(nn.LSTM(3, 4), R(2, 5, 3)))


def test_lstm_forget_bias_initialised_to_one():
    lstm = nn.LSTM(3, 4)
    assert np.all(lstm.b.data[:4] == 1.0) and np.all(lstm.b.data[4:] == 0.0)


def test_rnn_classifier_end_to_end():
    model = nn.Sequential(nn.LSTM(3, 5), nn.SelectLast(), nn.Linear(5, 2))
    assert_ok(gradcheck_model(model, CrossEntropyLoss(), R(4, 6, 3), np.array([0, 1, 1, 0])))


# ----------------------------------------------------------------- atencion
@pytest.mark.parametrize("causal", [False, True])
def test_multihead_attention(causal):
    mha = nn.MultiHeadAttention(8, 2, causal=causal)
    res = gradcheck_module(mha, R(2, 4, 8), detailed=True)
    # dL/db_K = 0 exactamente: q^T (k + b) suma q^T b a toda la fila de S y softmax
    # es invariante a eso. Ec. 14 solo mide redondeo ahi; se verifica por separado.
    wkb = res.pop("Wk.b")
    assert np.abs(mha.Wk.b.grad).max() < 1e-12 and wkb["abs"] < 1e-9
    assert wkb["status"] == "INCONCLUSIVE"
    assert all(v["status"] == "PASS" for v in res.values()), res


def test_attention_rows_sum_to_one_and_causal_mask():
    mha = nn.MultiHeadAttention(8, 2, causal=True)
    mha(R(1, 5, 8))
    A = mha.attn
    assert np.allclose(A.sum(-1), 1.0)
    assert np.allclose(np.triu(A[0, 0], k=1), 0.0)


def test_transformer_block():
    res = gradcheck_module(nn.TransformerBlock(8, 2, d_ff=16, causal=True), R(2, 4, 8), detailed=True)
    wkb = [k for k in res if k.endswith("Wk.b")]
    assert len(wkb) == 1 and res.pop(wkb[0])["status"] == "INCONCLUSIVE"   # gradiente 0 por estructura
    assert all(v["status"] == "PASS" for v in res.values()), res


def test_positional_encoding_and_embedding():
    assert_ok(gradcheck_module(nn.PositionalEncoding(6), R(2, 4, 6)))
    emb = nn.Embedding(7, 4)
    idx = np.array([[0, 3, 3], [6, 1, 0]])
    res = gradcheck_module(emb, idx, check_input=False)
    assert_ok(res)
