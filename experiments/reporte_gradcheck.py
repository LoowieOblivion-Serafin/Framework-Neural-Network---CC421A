"""Hito H2: tabla de errores relativos maximos del gradient checking para cada modulo.

Genera results/gradcheck.md (tabla lista para pegar en el informe) y gradcheck.json.
Uso: python experiments/reporte_gradcheck.py
"""
import numpy as np
from _common import RESULTS, save_json

import dlcero as dl
from dlcero import nn
from dlcero.losses import CrossEntropyLoss, MSELoss
from dlcero.utils import gradcheck_loss, gradcheck_model, gradcheck_module

dl.set_default_dtype(np.float64)
TOL = 1e-7


def R(*s, seed=0):
    return np.random.default_rng(seed).standard_normal(s)


def drop():
    return nn.Dropout(0.7)          # gradcheck congela la mascara automaticamente


def bn_eval():
    b = nn.BatchNorm1d(5); b(R(20, 5)); return b.eval()


CASES = [
    ("Linear", "Ec. 13 / Tabla 4", lambda: (nn.Linear(7, 5), R(4, 7))),
    ("Sigmoid", "Tabla 3", lambda: (nn.Sigmoid(), R(5, 6))),
    ("Tanh", "Tabla 3", lambda: (nn.Tanh(), R(5, 6))),
    ("ReLU", "Tabla 3", lambda: (nn.ReLU(), R(5, 6))),
    ("LeakyReLU", "Tabla 3", lambda: (nn.LeakyReLU(), R(5, 6))),
    ("GELU", "Tabla 3", lambda: (nn.GELU(), R(5, 6))),
    ("Dropout (máscara fija)", "Ec. 21", lambda: (drop(), R(4, 6))),
    ("BatchNorm1d (train)", "Ec. 22", lambda: (nn.BatchNorm1d(5), R(6, 5) * 3 + 1)),
    ("BatchNorm1d (eval)", "Ec. 22", lambda: (bn_eval(), R(6, 5))),
    ("BatchNorm2d", "Ec. 22", lambda: (nn.BatchNorm2d(3), R(4, 3, 3, 3))),
    ("LayerNorm", "Sec. 3.6", lambda: (nn.LayerNorm(6), R(2, 3, 6))),
    ("Conv2d s=1 p=1", "Ec. 24", lambda: (nn.Conv2d(2, 3, 3, padding=1), R(2, 2, 5, 5))),
    ("Conv2d s=2 p=1", "Ec. 24", lambda: (nn.Conv2d(2, 3, 3, stride=2, padding=1), R(2, 2, 5, 5))),
    ("MaxPool2d", "Sec. 3.7.1", lambda: (nn.MaxPool2d(2), R(2, 3, 4, 4))),
    ("AvgPool2d", "Sec. 3.7.1", lambda: (nn.AvgPool2d(2), R(2, 3, 4, 4))),
    ("RNN (BPTT)", "Ec. 25", lambda: (nn.RNN(3, 4), R(2, 5, 3))),
    ("LSTM (BPTT)", "Ec. 27", lambda: (nn.LSTM(3, 4), R(2, 5, 3))),
    ("MultiHeadAttention", "Ec. 29", lambda: (nn.MultiHeadAttention(8, 2), R(2, 4, 8))),
    ("MHA causal", "Ec. 28-29", lambda: (nn.MultiHeadAttention(8, 2, causal=True), R(2, 4, 8))),
    ("Residual", "Ec. 30", lambda: (nn.Residual(nn.Sequential(nn.Linear(5, 5), nn.Tanh())), R(3, 5))),
    ("TransformerBlock pre-LN", "Sec. 3.7.4", lambda: (nn.TransformerBlock(8, 2, d_ff=16, causal=True), R(2, 4, 8))),
]


def _summ(res):
    """Estado del modulo y peores errores entre tensores concluyentes.

    Estado: FAIL si algun tensor falla; PASS si ninguno falla (los INCONCLUSIVE se
    listan en la nota: su gradiente esta bajo la resolucion numerica).
    """
    concl = {k: v for k, v in res.items() if v["status"] != "INCONCLUSIVE"}
    status = "FAIL" if any(v["status"] == "FAIL" for v in res.values()) else ("PASS" if concl else "INCONCLUSIVE")
    inc = [k for k, v in res.items() if v["status"] == "INCONCLUSIVE"]
    part = [k for k, v in concl.items() if v["n_inconclusive"]]
    note = ", ".join([f"{k}: inconcluso (|g| bajo resolución)" for k in inc] +
                     [f"{k}: {res[k]['n_inconclusive']}/{res[k]['n']} elem. bajo resolución" for k in part])
    g = lambda key: max((v[key] for v in concl.values()), default=float("nan"))  # noqa: E731
    return status, g("margin"), g("rel_raw"), g("abs"), note


def main():
    dl.manual_seed(1234)
    rows, out = [], {}
    for name, ref, make in CASES:
        mod, x = make()
        res = gradcheck_module(mod, x, detailed=True)
        out[name] = res
        rows.append((name, ref, len(res), *_summ(res)))
    for name, ref, fn in [
        ("Softmax + CE", "Prop. 1", lambda: gradcheck_loss(CrossEntropyLoss(), R(4, 3), np.array([0, 2, 1, 2]), detailed=True)),
        ("CE + label smoothing", "Sec. 3.6", lambda: gradcheck_loss(CrossEntropyLoss(0.1), R(4, 3), np.array([0, 2, 1, 2]), detailed=True)),
        ("MSE", "Sec. 3.1", lambda: gradcheck_loss(MSELoss(), R(4, 2), R(4, 2, seed=1), detailed=True)),
    ]:
        res = {"logits": fn()}; out[name] = res
        rows.append((name, ref, 1, *_summ(res)))
    cnn = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(4, 4, 3),
                        nn.Tanh(), nn.Flatten(), nn.Linear(4, 3))
    res = gradcheck_model(cnn, CrossEntropyLoss(), R(3, 1, 6, 6), np.array([0, 1, 2]), detailed=True)
    out["CNN completa + CE"] = res
    rows.append(("CNN completa + CE", "Alg. 1", len(res), *_summ(res)))

    lines = ["| Módulo | Derivación | Tensores | Estado | margen máx | máx r (Ec. 14 pura) | máx abs(g − ĝ) | Nota |",
             "|---|---|---:|:---:|---:|---:|---:|---|"]
    ok_count = 0
    for name, ref, n, status, margin, raw, ab, note in rows:
        ok = status == "PASS" and margin < 1
        ok_count += ok
        lines.append(f"| {name} | {ref} | {n} | {'✔ PASS' if ok else '✘ ' + status} | {margin:.2f} | {raw:.1e} | {ab:.1e} | {note} |")
    md = "\n".join(lines)
    print(md)
    print(f"\n{ok_count}/{len(rows)} módulos PASS (ningún tensor FAIL)")
    legend = ("\n\n**Criterio.** Cada elemento se clasifica con "
              "atol = 2·ε·max(M, 1)/h, M = Σ|f(X)·G| (masa de la suma que forma L) o |L| para pérdidas: "
              "*inconcluso* si max(|g|, |ĝ|) < atol (gradiente bajo la resolución numérica), "
              "*falla* si |g − ĝ| > 1e-7·max(|g|, |ĝ|) + atol, *correcto* en otro caso. "
              "*margen máx*: máx |g − ĝ| / (1e-7·max(|g|, |ĝ|) + atol) sobre elementos concluyentes "
              "(< 1 aprueba; muestra qué tan cerca del umbral quedó cada módulo). *máx r (Ec. 14 pura)*: "
              "error relativo sin ajuste; puede superar 1e-7 en elementos con |g| pequeño, donde domina "
              "el redondeo. El sesgo de W_K en atención es "
              "inconcluso porque su gradiente es 0 por estructura (softmax es invariante a sumar una "
              "constante por fila); un test aparte verifica |g| < 1e-12.\n")
    with open(f"{RESULTS}/gradcheck.md", "w", encoding="utf-8") as f:
        f.write("# Hito H2: gradient checking (float64, h = 1e-5, Ec. 14)\n\n" + md + legend)
    save_json("gradcheck.json", out)


if __name__ == "__main__":
    main()
