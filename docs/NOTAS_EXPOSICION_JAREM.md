# Notas para la exposición (Jarem): convolución, normalización y resultados

Apuntes para explicar sin mirar el código. Las referencias son archivo:línea.

## 1. im2col / col2im (Ec. 23–24)

- **Idea:** cada ventana receptiva `C × kh × kw` se desenrolla en una columna. `X_col` tiene forma `(C·kh·kw, m·H'·W')`. Con el núcleo como matriz `K_mat = K.reshape(C_out, -1)`, la convolución es un solo producto: `Y_mat = K_mat @ X_col + b` (`dlcero/nn/conv.py:26-34`).
- **Tamaño de salida (Ec. 23):** `H' = floor((H + 2p − kh)/s) + 1` (`dlcero/functional.py:7-9`).
- **im2col** (`dlcero/functional.py:12-27`): solo hace `kh·kw` iteraciones de Python. Cada una copia una rebanada con paso `stride` de toda la imagen a la vez.
- **Backward (Ec. 24)** (`dlcero/nn/conv.py:36-43`):
  - `dK = G_mat @ X_colᵀ`, `db = G_mat · 1`, `dX_col = K_matᵀ @ G_mat`.
  - Para volver a la forma de la imagen se aplica `col2im(dX_col)`.
- **Por qué col2im es el adjunto de im2col:** im2col copia cada píxel a todas las columnas de las ventanas que lo contienen. Es una matriz de 0/1, `P`, con `X_col = P x`. El VJP de ese reparto es `Pᵀ`, que suma en cada píxel los gradientes de todas esas columnas. Por eso col2im usa `+=` (`dlcero/functional.py:40`): con paso < kernel las ventanas se solapan, y asignar en lugar de sumar perdería gradiente.
- **Prueba de referencia:** `test_conv2d_matches_naive_loop` (`tests/test_gradcheck.py:146`) compara con cuatro bucles ingenuos. Además el gradient checking valida el backward.

## 2. BatchNorm (Ec. 22)

Código: `dlcero/nn/norm.py:43-72`. `BatchNorm2d` reordena `(m, C, H, W)` a `(m·H·W, C)` y usa una estadística por canal (`:78-84`).

- **Train:** usa `μ` y `σ²` del lote y actualiza `running_mean`/`running_var` con momentum 0.1 (`:49-53`). La varianza acumulada usa la corrección `m/(m−1)`.
- **Eval:** usa `running_mean` y `running_var` como constantes. La salida de un ejemplo no depende de los demás.
- **Backward:** el modo se guarda en la caché (`:59`). En train, `μ` y `σ²` dependen de la entrada y entran en el gradiente (`_norm_backward`, `:14-20`). En eval son constantes (`:70-71`). Bitácora, caso 8.
- **Por qué regulariza:** en train la estadística del lote cambia en cada mini-lote, así que cada ejemplo se normaliza con ruido que depende de los otros. Es un ruido parecido al de dropout.
- **Por qué falla con un solo ejemplo en train:** con `m = 1` por canal la varianza del lote es 0 y `x̂` pierde sentido. El código lanza `ValueError` (`:47-48`). Tests: `tests/test_casos_limite.py:34-50`.
- `LayerNorm` (`:87-109`) la explica Aarón: normaliza por ejemplo y no tiene modo train/eval.

## 3. CIFAR-10 sin fuga de datos

`dlcero/data.py:91-114`. La validación se separa **antes** de calcular la media y la desviación por canal (`:108-111`). Si se calcularan con todo, la normalización del entrenamiento ya incluiría información de las imágenes de validación. Bitácora, caso 18.

Aumento de datos `random_crop_flip` (`dlcero/data.py:156-168`): recorte aleatorio con relleno reflejado de 4 píxeles y volteo horizontal con probabilidad 0.5. Solo se aplica al entrenamiento (`transform=aug` del `DataLoader`).

## 4. MaxPool

`dlcero/nn/conv.py:58-72`. Forward: im2col sobre cada canal por separado, `argmax` por ventana. Backward: solo la posición del máximo recibe gradiente (`dcols[idx, …] = g`). El resto de la ventana recibe 0, y col2im lo devuelve a su posición.

## 5. ¿Por qué tan lento comparado con PyTorch?

- Todo corre en CPU con NumPy, sin kernels de convolución fusionados ni GPU.
- im2col **copia** los datos `kh·kw` veces (cada píxel aparece hasta 9 veces con kernel 3×3) y esa memoria se guarda para el backward.
- Hay bucles de Python en im2col/col2im y en `random_crop_flip` (un recorte por imagen).
- Las cifras de tiempo por época salen de `time_s` en `results/exp_cnn_*.json` y están resumidas en `results/RESULTADOS_FINALES.md`.

## 6. Demo en vivo

`python -m pytest -q tests` → `110 passed` en ~2 s. Probarla antes en la PC de la exposición (necesita `pip install -r requirements.txt`).
