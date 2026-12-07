# Hito H2: gradient checking (float64, h = 1e-5, Ec. 14)

| Módulo | Derivación | Tensores | Estado | margen máx | máx r (Ec. 14 pura) | máx abs(g − ĝ) | Nota |
|---|---|---:|:---:|---:|---:|---:|---|
| Linear | Ec. 13 / Tabla 4 | 3 | ✔ PASS | 0.01 | 1.1e-09 | 9.5e-11 |  |
| Sigmoid | Tabla 3 | 1 | ✔ PASS | 0.00 | 5.0e-10 | 3.9e-11 |  |
| Tanh | Tabla 3 | 1 | ✔ PASS | 0.02 | 2.1e-09 | 1.1e-10 |  |
| ReLU | Tabla 3 | 1 | ✔ PASS | 0.00 | 3.9e-10 | 4.9e-11 | input: 16/30 elem. bajo resolución |
| LeakyReLU | Tabla 3 | 1 | ✔ PASS | 0.10 | 3.5e-08 | 6.6e-11 |  |
| GELU | Tabla 3 | 1 | ✔ PASS | 0.03 | 3.4e-09 | 5.5e-11 |  |
| Dropout (máscara fija) | Ec. 21 | 1 | ✔ PASS | 0.01 | 1.1e-09 | 8.6e-11 | input: 10/24 elem. bajo resolución |
| BatchNorm1d (train) | Ec. 22 | 3 | ✔ PASS | 0.19 | 2.6e-03 | 1.8e-10 |  |
| BatchNorm1d (eval) | Ec. 22 | 3 | ✔ PASS | 0.04 | 5.5e-09 | 2.3e-10 |  |
| BatchNorm2d | Ec. 22 | 3 | ✔ PASS | 0.35 | 1.5e-03 | 1.6e-09 |  |
| LayerNorm | Sec. 3.6 | 3 | ✔ PASS | 0.28 | 1.5e-04 | 3.0e-10 |  |
| Conv2d s=1 p=1 | Ec. 24 | 3 | ✔ PASS | 0.02 | 9.5e-09 | 3.0e-10 |  |
| Conv2d s=2 p=1 | Ec. 24 | 3 | ✔ PASS | 0.02 | 4.6e-09 | 1.5e-10 |  |
| MaxPool2d | Sec. 3.7.1 | 1 | ✔ PASS | 0.00 | 4.6e-10 | 5.9e-11 | input: 72/96 elem. bajo resolución |
| AvgPool2d | Sec. 3.7.1 | 1 | ✔ PASS | 0.00 | 2.6e-10 | 2.6e-11 |  |
| RNN (BPTT) | Ec. 25 | 4 | ✔ PASS | 0.02 | 2.1e-08 | 2.1e-10 |  |
| LSTM (BPTT) | Ec. 27 | 3 | ✔ PASS | 0.08 | 2.1e-08 | 1.1e-10 |  |
| MultiHeadAttention | Ec. 29 | 9 | ✔ PASS | 0.04 | 1.1e-08 | 1.9e-10 | Wk.b: inconcluso (|g| bajo resolución) |
| MHA causal | Ec. 28-29 | 9 | ✔ PASS | 0.06 | 9.6e-08 | 2.6e-10 | Wk.b: inconcluso (|g| bajo resolución) |
| Residual | Ec. 30 | 3 | ✔ PASS | 0.02 | 2.5e-09 | 2.0e-10 |  |
| TransformerBlock pre-LN | Sec. 3.7.4 | 17 | ✔ PASS | 0.18 | 9.9e-08 | 1.1e-09 | block.layers.0.fn.sub.layers.0.Wk.b: inconcluso (|g| bajo resolución) |
| Softmax + CE | Prop. 1 | 1 | ✔ PASS | 0.00 | 3.2e-10 | 7.5e-12 |  |
| CE + label smoothing | Sec. 3.6 | 1 | ✔ PASS | 0.00 | 1.4e-10 | 8.6e-12 |  |
| MSE | Sec. 3.1 | 1 | ✔ PASS | 0.00 | 8.6e-11 | 6.7e-12 |  |
| CNN completa + CE | Alg. 1 | 6 | ✔ PASS | 0.01 | 1.0e-09 | 1.1e-10 |  |

**Criterio.** Cada elemento se clasifica con atol = 2·ε·max(M, 1)/h, M = Σ|f(X)·G| (masa de la suma que forma L) o |L| para pérdidas: *inconcluso* si max(|g|, |ĝ|) < atol (gradiente bajo la resolución numérica), *falla* si |g − ĝ| > 1e-7·max(|g|, |ĝ|) + atol, *correcto* en otro caso. *margen máx*: máx |g − ĝ| / (1e-7·max(|g|, |ĝ|) + atol) sobre elementos concluyentes (< 1 aprueba; muestra qué tan cerca del umbral quedó cada módulo). *máx r (Ec. 14 pura)*: error relativo sin ajuste; puede superar 1e-7 en elementos con |g| pequeño, donde domina el redondeo. El sesgo de W_K en atención es inconcluso porque su gradiente es 0 por estructura (softmax es invariante a sumar una constante por fila); un test aparte verifica |g| < 1e-12.
