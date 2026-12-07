# dlcero — framework de redes neuronales desde cero (NumPy)

Implementación del proyecto descrito en `avance (4).pdf` (Inteligencia Artificial, UNI 2026-2).
Sin bibliotecas de deep learning ni de diferenciación automática: cada `backward` es el producto
vector–Jacobiano derivado a mano en el avance y verificado con *gradient checking*.

## Instalación y prueba rápida

Con [uv](https://docs.astral.sh/uv/) (recomendado; usa `pyproject.toml` y `uv.lock`):

```bash
uv sync                                        # crea .venv con las dependencias fijadas
uv run pytest -q tests                         # 110 tests, ~2 s
uv run python experiments/exp_mnist_mlp.py     # cualquier script, con uv run delante
```

Sin uv:

```powershell
pip install -r requirements.txt
python -m pytest -q tests                      # 110 tests, ~2 s
python experiments/reporte_gradcheck.py        # tabla H2 -> results/gradcheck.md
python experiments/exp_mnist_mlp.py            # hito H1 (~2 min, CPU)
```

MNIST se toma de `./data/mnist.npz` o de la caché de Keras (`~/.keras/datasets/mnist.npz`).
Fashion-MNIST, CIFAR-10 y tiny Shakespeare se descargan solo con `--download`.
Para registrar en Weights & Biases: `pip install wandb`, `wandb login` y añadir `--wandb`.

## De la teoría al código (Sección 3.8 del avance)

| Avance | Código |
|---|---|
| Ec. 4, 12–13, Tabla 4 (capa densa) | `dlcero/nn/linear.py` → `Linear` |
| Tabla 3 (activaciones) | `dlcero/nn/activation.py` |
| Ec. 2, Prop. 1 (softmax + CE estable, LSE) | `dlcero/losses.py` → `CrossEntropyLoss` |
| Ec. 5 (VJP, fan-out con `+=`) | `dlcero/core.py` (`Module`, `Parameter`), `nn/container.py` (`Sequential`, `Residual`) |
| Ec. 14 (gradient checking) | `dlcero/utils/gradcheck.py` |
| Tabla 5 (LeCun, Xavier, He, ortogonal) | `dlcero/init.py` |
| Ec. 18–19, Tabla 6, planificadores, recorte | `dlcero/optim.py` |
| Sec. 3.6 (L1/L2, dropout invertido, BatchNorm/LayerNorm, label smoothing, parada temprana, aumento de datos) | `losses.py`, `nn/dropout.py`, `nn/norm.py`, `train.py`, `data.py` |
| Ec. 23–24 (im2col/col2im, pooling) | `dlcero/functional.py`, `nn/conv.py` |
| Ec. 25–27 (RNN, LSTM, BPTT) | `dlcero/nn/recurrent.py` |
| Ec. 28–30 (atención multi-cabeza, pre-LN, residual) | `dlcero/nn/attention.py` |
| Algoritmo 1 | `dlcero/train.py` → `fit` |

## Experimentos

| Script | Qué comprueba | Salida |
|---|---|---|
| `reporte_gradcheck.py` | H2: todo backward PASS (tolerancia relativa 1e-7 + redondeo; PASS/FAIL/INCONCLUSIVE) | `results/gradcheck.md` |
| `exp_varianza.py` | Ec. 17 / Fig. 3: varianza vs profundidad (50 capas ReLU) | `fig3_varianza_profundidad.png` |
| `exp_optim_cuadratica.py` | Fig. 4: optimizadores en cuadrática con κ = 25 | `fig4_optimizadores_cuadratica.png` |
| `exp_mnist_mlp.py` | H1: MLP ≥ 98 % en MNIST | `h1_mnist_mlp.json` |
| `exp_optimizadores_mnist.py` | Velocidad relativa de los 8 optimizadores; Adam+L2 vs AdamW | `exp_optimizadores_mnist.png` |
| `exp_regularizacion.py` | Brecha de generalización con N = 2000 | `exp_regularizacion.png` |
| `exp_cnn.py` | CNN (im2col + BatchNorm) en MNIST / Fashion / CIFAR-10 (el JSON guarda también el CPU en `maquina`) | `exp_cnn_*.json` |
| `graficar_cnn.py` | Curvas de pérdida y exactitud de las tres CNN, leídas de sus JSON | `exp_cnn_curvas.png` |
| `exp_char_lm.py` | RNN / LSTM / Transformer por carácter en tiny Shakespeare (`--clip 0` → sufijo `_noclip`) | `exp_char_*.png` |
| `exp_bptt_gradiente.py` | Ec. 26–27: señal del gradiente vs distancia temporal (RNN por norma de W_hh; LSTM por sesgo de olvido); sin datos | `exp_bptt_gradiente.png` |
| `comparar_recorte.py` | RNN con y sin recorte del gradiente en los mismos ejes (Ec. 26) | `exp_char_rnn_recorte.png` |

## Documentación del proceso

- `docs/BITACORA_DEPURACION.md` — errores encontrados por el gradient checking y su corrección.
- `Tarea-Amir.md`, `Tarea-Alvaro.md`, `Tarea-Aaron.md`, `Tarea-Jarem.md` — lo que le toca a cada integrante (en el orden de la exposición).
