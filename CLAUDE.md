# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proyecto

`dlcero`: framework de redes neuronales desde cero, **solo NumPy** (curso Inteligencia Artificial CC421A, UNI 2026-2). Implementa la teoría de `avance (4).pdf`; el README mapea cada ecuación/tabla del avance a su archivo. Prohibido usar bibliotecas de deep learning o de diferenciación automática: cada `backward` es un VJP derivado a mano. Código, comentarios, docs y mensajes de error están en español (sin tildes en el código fuente).

## Comandos

```bash
uv sync                                                    # .venv desde pyproject.toml/uv.lock (wandb: uv sync --extra wandb)
uv run pytest -q tests                                     # suite completa (~2 s, 110 tests)
uv run pytest -q tests/test_gradcheck.py::test_linear      # un solo test
uv run pytest -q tests -k lstm                             # por nombre
uv run python experiments/reporte_gradcheck.py             # regenera results/gradcheck.md (hito H2)
uv run python experiments/exp_mnist_mlp.py                 # hito H1 (~2 min CPU)
uv run python experiments/exp_char_lm.py --model transformer  # rnn|lstm|transformer; --clip 0 desactiva recorte
uv run python experiments/make_resultados_finales.py       # reconstruye results/RESULTADOS_FINALES.md desde los JSON
```

`requirements.txt` se mantiene para quien instale con pip; si cambian las dependencias, actualizar ambos (`uv add ...`).

No hay linter ni build configurados. Datasets en `./data/` (ignorado por git); MNIST también se lee de `~/.keras/datasets/mnist.npz`. Fashion-MNIST, CIFAR-10 y tiny Shakespeare solo se descargan con `--download`. `--wandb` activa Weights & Biases.

## Arquitectura

**Contrato de `Module` (`dlcero/core.py`)** — base de todo:
- `forward(x)` guarda **una** caché; `backward(grad)` devuelve dL/dx y **acumula** con `+=` en `Parameter.grad` (fan-out, Ec. 5). Un backward por forward, en orden inverso. Para pesos compartidos se usan dos instancias que comparten el mismo `Parameter`.
- Convención: fila = ejemplo (eje 0 es el lote).
- Submódulos y parámetros se descubren por **introspección de `__dict__`** (atributos `Module`/`Parameter`, o listas/tuplas de ellos). No hay registro explícito: guardar una capa en un dict u otro contenedor la vuelve invisible para `parameters()`, `train()/eval()` y `state_dict()`.
- Estado no entrenable se declara con la tupla de clase `_buffers` (p. ej. `running_mean`/`running_var` en `nn/norm.py`); `state_dict`, `load_state_dict` y el gradcheck (`_Frozen`) lo respetan.
- `Parameter(decay=False)` excluye sesgos y gamma/beta de L1/L2/weight decay.
- dtype global: `set_default_dtype` (float32 para entrenar, float64 para gradcheck); RNG global vía `manual_seed()`/`rng()`.
- Las capas con modo (BN, Dropout) guardan el modo en la caché del forward, no lo leen en backward.

**Pérdidas (`losses.py`)** no son `Module`: `forward(logits, y)` devuelve escalar y `backward()` sin argumentos devuelve dL/dlogits. Exigen formas iguales (sin broadcasting silencioso).

**Entrenamiento (`train.py`)**: `fit()` implementa el Algoritmo 1 (zero_grad → forward → pérdida → backward → penalización → recorte → step → scheduler). `l1/l2` de `fit` y `weight_decay` del optimizador se suman: usar solo uno. Loggers desacoplados (`HistoryLogger`, `PrintLogger`, `WandbLogger`, `MultiLogger`); `fit` no llama `logger.finish()`. `evaluate()` con logits (m, T, C) normaliza por token.

**Optimizadores (`optim.py`)**: base `Optimizer` con `step()/_update(p, state)`; weight decay acoplado = L2, `AdamW`/`Adam(decoupled=True)` = desacoplado.

**Verificación (`utils/gradcheck.py`)**: diferencias centradas con tolerancia relativa 1e-7 **más** una tolerancia absoluta de redondeo; resultado PASS/FAIL/INCONCLUSIVE (inconcluso = gradiente exactamente cero, p. ej. sesgo `b_K` de la atención). Toda capa nueva debe tener test en `tests/test_gradcheck.py` (`gradcheck_module`/`gradcheck_loss`/`gradcheck_model`, fixture autouse en float64). Los errores de estado, formas, modos y estabilidad numérica que el gradcheck no detecta van en `tests/test_casos_limite*.py`. `docs/BITACORA_DEPURACION.md` registra los bugs hallados y su corrección; conviene agregar ahí los nuevos.

**Experimentos (`experiments/`)**: cada script importa `_common.py` (agrega la raíz al `sys.path`, backend Agg, `save_json` → `results/`, `savefig` → `results/figures/`, `make_logger`). Los JSON, figuras y `.npz` de `results/` se versionan. `RESULTADOS_FINALES.md` es generado: no editarlo a mano, toda cifra debe salir de un JSON.

## Documentos del equipo

`Tarea-*.md` asigna a cada integrante sus módulos, experimentos y bloque de la exposición (con casillas `[x]` que se marcan al terminar). `docs/NOTAS_EXPOSICION_JAREM.md` son notas de exposición.
