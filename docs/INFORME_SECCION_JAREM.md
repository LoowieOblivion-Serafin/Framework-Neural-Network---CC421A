# Sección del informe (Jarem): convolución, normalización y resultados finales

> Borrador para integrar en el informe (lo une Amir). Toda cifra de resultados sale de un archivo de `results/`; entre paréntesis se indica cuál. Las referencias al código son `archivo:línea`. Cifras de `results/` tal como estaban al cerrar este borrador (06/12/2026). Las tres corridas de la CNN se repitieron ese día en un AMD Ryzen 7 5700X (8 núcleos, 16 hilos), sin GPU, y la máquina queda anotada en el campo `maquina` de cada `results/exp_cnn_*.json`.

## 1. Convolución vía im2col (Ec. 23–24)

`Conv2d` (`dlcero/nn/conv.py:11-43`) implementa la correlación cruzada de la Ec. 23 sin bucles sobre ejemplos, canales ni posiciones: la convierte en un solo producto de matrices.

### 1.1 Forward

- **Tamaño de salida (Ec. 23):** H′ = ⌊(H + 2p − k_h)/s⌋ + 1, y análogamente W′ (`conv_out_size`, `dlcero/functional.py:7-9`).
- **im2col** (`dlcero/functional.py:12-27`) desenrolla cada ventana receptiva de tamaño C·k_h·k_w en una columna de X_col, de forma (C·k_h·k_w, m·H′·W′). Las filas siguen el orden (C, k_h, k_w), el mismo de `K.reshape(C_out, -1)`, y las columnas el orden (m, H′, W′). El bucle de Python recorre solo los k_h·k_w desplazamientos (9 con un núcleo 3×3); cada iteración copia de una vez, con paso s, la rebanada correspondiente de todo el lote (`:22-26`).
- **Producto:** `Y_mat = K_mat @ X_col + b` (`dlcero/nn/conv.py:31-32`), con K_mat de forma (C_out, C·k_h·k_w). Después se reordena a (m, C_out, H′, W′) (`:34`).

### 1.2 Backward y por qué col2im es el adjunto de im2col

Con G_mat el gradiente de salida reordenado a (C_out, m·H′·W′), la convolución es una capa afín sobre X_col y su VJP es el de la Ec. 13 (Ec. 24; `dlcero/nn/conv.py:36-43`):

| Cantidad | Fórmula | Código |
|---|---|---|
| ∂L/∂K | G_mat X_colᵀ | `G_mat @ X_col.T` (`:40`) |
| ∂L/∂b | G_mat 1 | `G_mat.sum(axis=1)` (`:41`) |
| ∂L/∂X_col | K_matᵀ G_mat | `K_mat.T @ G_mat` (`:42`) |
| ∂L/∂X | col2im(∂L/∂X_col) | `col2im(...)` (`:43`) |

im2col es lineal: X_col = P x, donde P es una matriz de ceros y unos que copia cada píxel en todas las columnas cuyas ventanas lo contienen. Su VJP es Pᵀ, y aplicar Pᵀ significa **sumar** en cada píxel los gradientes de todas esas columnas. Por eso `col2im` acumula con `+=` (`dlcero/functional.py:40`). Cuando el paso es menor que el núcleo, las ventanas se solapan y asignar en lugar de sumar perdería gradiente. Con un núcleo 3×3 de unos, paso 1 y G de unos sobre una imagen 5×5, el píxel central pertenece a 9 ventanas y recibe 9, la esquina recibe 1 y el centro de un borde recibe 3 (`tests/test_casos_limite.py:61-69`). Es la misma operación que una convolución transpuesta.

### 1.3 Submuestreo

- **MaxPool2d** (`dlcero/nn/conv.py:50-72`): aplica im2col a cada canal por separado, guarda el `argmax` de cada ventana y devuelve el máximo. En el backward, solo esa posición recibe el gradiente (`dcols[idx, …] = g`, `:70`); las demás reciben 0, y col2im las devuelve a su lugar.
- **AvgPool2d** (`:75-94`): reparte G/(k_h·k_w) entre las celdas de cada ventana, como dice la Sec. 3.7.1.

## 2. Normalización por lotes (Ec. 22)

`BatchNorm1d` (`dlcero/nn/norm.py:23-72`) normaliza cada característica con la media μ y la varianza s² del mini-lote: x̂ = (x − μ)/√(s² + ε), y = γ x̂ + β. `BatchNorm2d` (`:75-84`) reordena (m, C, H, W) a (m·H·W, C) y reutiliza el mismo código, así que cada canal tiene una sola estadística, calculada sobre el lote y las posiciones.

**Entrenamiento y evaluación.**

| | Entrenamiento | Evaluación |
|---|---|---|
| μ, s² | del mini-lote (`:49-50`) | `running_mean`, `running_var` (`:55`) |
| Estadísticas acumuladas | media móvil con momentum 0.1; la varianza se corrige con m/(m − 1) (`:52-53`) | no cambian |
| Backward | μ y s² dependen de x y entran en el gradiente (Ec. 22, `_norm_backward`, `:14-20,69`) | μ y s² son constantes: dx = G γ/√(s² + ε) (`:70-71`) |
| Salida de un ejemplo | depende de los demás ejemplos del lote | depende solo de ese ejemplo |

El backward compacto de la Ec. 22 se implementa tal cual: dx = γ/(m√(s² + ε)) · (m G − Σ G − x̂ Σ G x̂) (`:14-20`).

**Dos errores que el gradient checking no veía** (bitácora, caso 8):
- El backward leía el modo **actual** del módulo. Si se llamaba a `eval()` entre el forward y el backward, usaba la fórmula equivocada. Ahora el modo se guarda en la caché del forward (`:59`) y el backward usa ese (`tests/test_casos_limite.py:34-39`).
- Con un solo valor por característica en entrenamiento, la varianza del lote es 0 y `running_var` se iba a 0. Ahora se lanza `ValueError` (`:47-48`). En evaluación un solo ejemplo sí está permitido (`tests/test_casos_limite.py:42-47`).

**Por qué regulariza.** En entrenamiento, μ y s² cambian en cada mini-lote, así que cada ejemplo se normaliza con un ruido que depende de los otros ejemplos del lote, parecido al del dropout (Sec. 3.6). Su función principal es estabilizar y acelerar el entrenamiento; con pocos datos, por sí sola no reduce la brecha (en la sección de Álvaro, con N = 2000, BatchNorm sola dio la brecha más grande, `results/exp_regularizacion.json`).

## 3. Datos: CIFAR-10 sin fuga y aumento de datos

- **Normalización sin fuga** (`dlcero/data.py:91-114`). CIFAR-10 se estandariza por canal. La validación (5,000 imágenes) se separa **antes** de estimar la media y la desviación (`:108-111`). Así, esas estadísticas salen solo de las 45,000 imágenes de entrenamiento, y las de validación y prueba se normalizan con ellas. Antes se normalizaba con todo el conjunto, y la validación filtraba información al entrenamiento (bitácora, caso 18). MNIST y Fashion-MNIST solo se escalan a [0, 1] (`:41-45`).
- **Aumento de datos** `random_crop_flip` (`dlcero/data.py:156-168`): recorte aleatorio de 32×32 sobre la imagen con 4 píxeles de relleno reflejado y volteo horizontal con probabilidad 0.5. Solo se aplica al entrenamiento de CIFAR-10, como `transform` del `DataLoader` (`experiments/exp_cnn.py:57`); la validación y la prueba no se aumentan.

## 4. Verificación

Fuente: `results/gradcheck.md` (filas que corresponden a esta sección; el criterio se explica en la sección de Amir).

| Módulo | Derivación | Estado | margen máx | máx \|g − ĝ\| | Nota |
|---|---|:---:|---:|---:|---|
| Conv2d s=1 p=1 | Ec. 24 | PASS | 0.02 | 3.0e-10 | |
| Conv2d s=2 p=1 | Ec. 24 | PASS | 0.02 | 1.5e-10 | |
| MaxPool2d | Sec. 3.7.1 | PASS | 0.00 | 5.9e-11 | 72/96 elementos de la entrada bajo resolución (no son el máximo: gradiente 0) |
| AvgPool2d | Sec. 3.7.1 | PASS | 0.00 | 2.6e-11 | |
| BatchNorm1d (train) | Ec. 22 | PASS | 0.19 | 1.8e-10 | |
| BatchNorm1d (eval) | Ec. 22 | PASS | 0.04 | 2.3e-10 | |
| BatchNorm2d | Ec. 22 | PASS | 0.35 | 1.6e-09 | el mayor margen de toda la tabla, todavía lejos de 1 |
| CNN completa + CE | Alg. 1 | PASS | 0.01 | 1.1e-10 | conv → ReLU → pool → conv → tanh → densa, de extremo a extremo |

Pruebas adicionales:
- **Contra la definición.** `test_conv2d_matches_naive_loop` (`tests/test_gradcheck.py:146-159`) compara la salida vía im2col con cuatro bucles anidados que implementan literalmente la Ec. 23, con paso 2 y relleno 1. El gradient checking prueba que el backward es la derivada del forward; esta prueba comprueba que el forward es la convolución correcta.
- `test_conv2d` (`:141-143`) verifica tres combinaciones de paso y relleno: (1, 0), (1, 1) y (2, 1).
- `BatchNorm`: modo guardado en la caché, rechazo de m = 1 y estadísticas acumuladas insesgadas que se usan en evaluación (`tests/test_casos_limite.py:34-58`).

## 5. Experimentos con la CNN

### 5.1 Configuración

Modelo (`small_cnn`, `experiments/exp_cnn.py:20-28`), con ancho 16:

```
[Conv 3×3 (16) → BatchNorm2d → ReLU → MaxPool 2×2] → [Conv 3×3 (32) → BatchNorm2d → ReLU → MaxPool 2×2]
→ Flatten → Dropout(p_keep = 0.7) → Densa 128 → ReLU → Densa 10
```

Las convoluciones usan relleno 1, así que solo el pooling reduce el tamaño: 28 → 14 → 7 en MNIST y 32 → 16 → 8 en CIFAR-10. El modelo tiene **207,018 parámetros** en MNIST y Fashion-MNIST y **268,746** en CIFAR-10. Cerca del 97 % están en la primera capa densa (32·7·7·128 + 128 = 200,832 en MNIST), y las dos convoluciones suman solo 4,800 (cálculo a partir de `small_cnn`; no figura en el JSON).

Entrenamiento, igual en los tres conjuntos: entropía cruzada fusionada, AdamW (η = 2·10⁻³, weight decay desacoplado 10⁻⁴; `:56`), lote 64 (`:57`), coseno hasta 0 por iteración (`:58`), recorte del gradiente con c = 5 y `EarlyStopping(patience = 4)` sobre la exactitud de validación, con el mejor modelo restaurado al final (`:59-61`). La semilla es 0 (`:41`). Para ahorrar tiempo, la validación usa las primeras 2,000 de las 5,000 imágenes separadas (`:52`) y la prueba usa las 10,000 completas.

| Conjunto | Entrada | Épocas | Ejemplos de entrenamiento | Aumento |
|---|---|---:|---:|---|
| MNIST | 1×28×28 | 3 | 55,000 (todo) | no |
| Fashion-MNIST | 1×28×28 | 5 | 55,000 (todo) | no |
| CIFAR-10 | 3×32×32 | 10 | 20,000 de 45,000 (`--n-train 20000`) | recorte + volteo |

### 5.2 Resultados

| Conjunto | Exactitud de prueba | Pérdida de prueba | Mejor validación (época) | JSON |
|---|---:|---:|---|---|
| MNIST | **98.89 %** | 0.0309 | 98.70 % (2) | `results/exp_cnn_mnist.json` |
| Fashion-MNIST | **91.20 %** | 0.2416 | 91.35 % (5) | `results/exp_cnn_fashion.json` |
| CIFAR-10 | **65.87 %** | 0.9776 | 65.65 % (10) | `results/exp_cnn_cifar10.json` |

La parada temprana no llegó a detener ninguna corrida (la paciencia de 4 épocas no se agotó), pero sí decidió qué modelo se evaluó. En MNIST la validación dio 98.70 % en las épocas 2 y 3. Como la época 3 no **supera** a la 2, `EarlyStopping` restauró los pesos de la época 2, y la cifra de prueba corresponde a ese modelo (`dlcero/train.py:107-121`). La prueba no se usó para elegir nada.

Evolución por época (`history` de cada JSON; la exactitud de entrenamiento es en línea, con dropout y aumento activos):

| Conjunto | Época | Pérdida entren. | Exactitud entren. | Pérdida val. | Exactitud val. |
|---|---:|---:|---:|---:|---:|
| MNIST | 1 | 0.1674 | 94.71 % | 0.0742 | 97.95 % |
| | 2 | 0.0581 | 98.16 % | 0.0443 | 98.70 % |
| | 3 | 0.0360 | 98.85 % | 0.0421 | 98.70 % |
| Fashion-MNIST | 1 | 0.4521 | 83.93 % | 0.3154 | 88.30 % |
| | 3 | 0.2619 | 90.25 % | 0.2447 | 89.75 % |
| | 5 | 0.2107 | 92.14 % | 0.2262 | 91.35 % |
| CIFAR-10 | 1 | 1.7378 | 36.80 % | 1.4107 | 49.95 % |
| | 4 | 1.2787 | 54.38 % | 1.0986 | 61.55 % |
| | 7 | 1.1567 | 58.74 % | 1.0024 | 64.55 % |
| | 10 | 1.1151 | 60.30 % | 0.9748 | 65.65 % |

Figura: `../results/figures/exp_cnn_curvas.png` (pérdida y exactitud por época de los tres conjuntos; la línea discontinua marca la exactitud de prueba). Se regenera con `python experiments/graficar_cnn.py`.

### 5.3 Interpretación

- **La convolución aprovecha la estructura de la imagen.** Con el MLP de H1 como referencia (`results/h1_mnist_mlp.json` y `results/h1_fashion_mlp.json`: 535,818 parámetros, 15 épocas), la CNN tiene el 39 % de los parámetros y menos épocas, y aun así comete menos errores. En MNIST el error de prueba baja de 1.61 % a 1.11 % (98.39 % → 98.89 %, un 31 % menos de errores) con 3 épocas. En Fashion-MNIST baja de 10.42 % a 8.80 % (89.58 % → 91.20 %, un 16 % menos) con 5 épocas. La comparación no está controlada: también cambian η, el tamaño del lote, el planificador y el dropout. Lo que muestra es que la conectividad local y los pesos compartidos dan más exactitud con menos parámetros, que es lo que predice la Sec. 3.7.1.
- **Fashion-MNIST es más difícil que MNIST** con el mismo modelo: 91.20 % frente a 98.89 %. Las clases de prendas se parecen más entre sí que los dígitos. Al final, la brecha entre el entrenamiento en línea y la validación es de 0.79 puntos (92.14 % frente a 91.35 %): hay poco sobreajuste.
- **CIFAR-10 queda subajustado.** La exactitud de entrenamiento en línea (60.30 %) está **por debajo** de la de validación (65.65 %) en todas las épocas. No es un error: en entrenamiento la red ve imágenes recortadas y volteadas, con el 30 % de las activaciones apagadas, mientras que la validación se mide en modo `eval`, sin aumento ni dropout. Además, la pérdida de validación sigue bajando hasta la última época (0.9749 → 0.9748). Con un modelo de ancho 16, la mitad de los datos y 10 épocas, el límite está en la capacidad y el cómputo, no en el sobreajuste. Más épocas, más datos o un modelo más ancho deberían subir la cifra. No se probó por el costo en CPU (Sec. 6).
- **Reproducibilidad.** Al repetir las tres corridas el 06/12 con la misma semilla, todas las métricas (pérdidas, exactitudes y normas del gradiente de cada época, y la exactitud y pérdida de prueba) salieron **idénticas bit a bit** a las del commit `7767385`. Solo cambiaron los tiempos por época (Sec. 6).

## 6. Tabla final de resultados

`results/RESULTADOS_FINALES.md` reúne las cifras de todo el equipo. La genera `experiments/make_resultados_finales.py`: cada celda se lee de un JSON y no se copia nada a mano. Si falta un JSON, o si una corrida de Shakespeare no usó tiny Shakespeare, la fila queda como «pendiente».

| Conjunto | Modelo | Épocas / ejemplos | Resultado | JSON |
|---|---|---|---|---|
| MNIST | MLP (H1) | 15 / 55,000 | 98.39 % | `results/h1_mnist_mlp.json` |
| MNIST | CNN | 3 / 55,000 | 98.89 % | `results/exp_cnn_mnist.json` |
| Fashion-MNIST | CNN | 5 / 55,000 | 91.20 % | `results/exp_cnn_fashion.json` |
| CIFAR-10 | CNN | 10 / 20,000 | 65.87 % | `results/exp_cnn_cifar10.json` |
| Fashion-MNIST | MLP (comparación) | 15 / 55,000 | 89.58 % | `results/h1_fashion_mlp.json` |
| tiny Shakespeare | RNN | 600 iteraciones (lote 32) | pérdida de val. 1.9515 | `results/exp_char_rnn.json` |
| tiny Shakespeare | LSTM | 600 iteraciones (lote 32) | pérdida de val. 2.1119 | `results/exp_char_lstm.json` |
| tiny Shakespeare | Transformer | 600 iteraciones (lote 32) | pérdida de val. 1.9672 | `results/exp_char_transformer.json` |
| tiny Shakespeare | RNN sin recorte | 600 iteraciones (lote 32) | pérdida de val. 1.9649 | `results/exp_char_rnn_noclip.json` |

Las filas de Shakespeare las analiza Aarón en su sección.

## 7. Limitaciones

- **Velocidad: NumPy puro y solo CPU.** Tiempo medio por época en el Ryzen 7 5700X (`history[i]["time_s"]` y `maquina.cpu` de cada JSON): **71.9 s** en MNIST (55,000 imágenes), **70.6 s** en Fashion-MNIST (55,000) y **46.8 s** en CIFAR-10 (20,000). Eso equivale a unas 765 imágenes por segundo en MNIST y 427 en CIFAR-10 (cálculo a partir de esos campos). CIFAR-10 es más lento por imagen porque tiene 3 canales y 32×32 píxeles, y porque `random_crop_flip` recorre las imágenes una por una en Python. En las corridas anteriores (commit `7767385`) los tiempos fueron de 60.1, 60.5 y 34.4 s con métricas idénticas. Esas corridas no registraban la máquina, así que la diferencia no se puede atribuir: el tiempo depende de la máquina y de su carga, y el informe usa los tiempos vigentes de `results/`.
- **Por qué es lento frente a PyTorch.** im2col **copia** los datos: con un núcleo 3×3 y relleno 1, cada píxel aparece hasta 9 veces. En la segunda convolución de MNIST, con lote 64, la entrada tiene 64·16·14·14 ≈ 2.0·10⁵ valores y X_col tiene 144 × 12,544 ≈ 1.8·10⁶ (unos 7.2 MB en float32), que además se guardan para el backward. No hay núcleos de convolución fusionados ni GPU, y quedan bucles de Python en im2col/col2im (k_h·k_w iteraciones) y en el aumento de datos.
- **Escala reducida en CIFAR-10.** 20,000 de las 45,000 imágenes de entrenamiento, 10 épocas y un modelo de ancho 16. El 65.87 % no es comparable con los resultados publicados con el conjunto completo y redes profundas.
- **Una sola semilla (0)** y validación de 2,000 imágenes, que tiene una resolución de 0.05 puntos. Por eso hay empates entre épocas, como el de MNIST. No se informan barras de error entre semillas.
- **Comparación CNN–MLP no controlada** (Sec. 5.3): cambian el modelo y también los hiperparámetros.
- **Sin Weights & Biases.** Las tres corridas tienen `"wandb": false` en su `config`, y el historial completo de cada época está en el JSON.

---

## Preparación para preguntas

**¿Qué hace col2im y por qué es el adjunto de im2col?** im2col es lineal: X_col = P x, con P de ceros y unos que copia cada píxel en las columnas de todas las ventanas que lo contienen. El VJP de una copia es una suma, así que col2im aplica Pᵀ: acumula con `+=` en cada píxel los gradientes de todas sus ventanas. Con ventanas solapadas, asignar en vez de sumar perdería gradiente. Con un núcleo de unos, el píxel central de una imagen 5×5 recibe 9 (`tests/test_casos_limite.py:61`).

**¿BatchNorm en entrenamiento y en evaluación?** En entrenamiento usa la media y la varianza del lote, que entran en el gradiente, y actualiza las estadísticas acumuladas. En evaluación usa esas estadísticas como constantes, así que la salida de un ejemplo no depende del resto del lote. El backward usa el modo que se guardó en el forward (bitácora, caso 8).

**¿Por qué BatchNorm regulariza?** Porque en entrenamiento cada ejemplo se normaliza con estadísticas que dependen de los otros ejemplos del lote, lo que equivale a inyectar ruido, como el dropout. Pero su función principal es estabilizar el entrenamiento; con 2,000 ejemplos, sola no redujo la brecha (sección de Álvaro).

**¿Por qué falla con un solo ejemplo en entrenamiento?** Porque la varianza de un solo valor es 0: x̂ deja de tener sentido y `running_var` se iría a 0. El código lanza `ValueError`. En evaluación sí se acepta un solo ejemplo.

**En CIFAR-10, ¿por qué la exactitud de entrenamiento es menor que la de validación?** Porque se mide en línea, con aumento de datos y dropout activos, mientras que la validación se mide en modo `eval`, sin ninguno de los dos. La pérdida de validación sigue bajando al final: el modelo está subajustado, no sobreajustado.

**¿Cómo evitaron la fuga de datos en CIFAR-10?** Se separa la validación antes de calcular la media y la desviación por canal, que salen solo del entrenamiento (bitácora, caso 18).

**¿Por qué tan lento comparado con PyTorch?** Por CPU y NumPy, sin núcleos fusionados ni GPU. im2col copia cada píxel hasta 9 veces y guarda esa copia para el backward, y quedan bucles de Python en im2col/col2im y en el aumento de datos. Las cifras de tiempo están en `time_s` de cada JSON.

**¿Cómo saben que la convolución es correcta?** Por dos caminos independientes. El gradient checking verifica que el backward es la derivada del forward (margen 0.02 en Conv2d). `test_conv2d_matches_naive_loop` verifica que el forward es la Ec. 23, comparándolo con cuatro bucles anidados.

**¿La cifra de la CNN es reproducible?** En la misma configuración, sí: al repetir las tres corridas, todas las métricas salieron idénticas bit a bit. Solo cambió el tiempo por época.

---

## Notas para el integrador (respuestas a `docs/INFORME_ANEXOS_Y_AUDITORIA.md`)

- **W&B (B.1, D.1).** Confirmado por Jarem: **nunca** corrió con `--wandb`. El párrafo de B.1 («no se usó») se puede pegar tal cual.
- **Figuras de la CNN (C.6, n.º 10).** Nueva `results/figures/exp_cnn_curvas.png`, generada por el nuevo `experiments/graficar_cnn.py` desde el `history` de los JSON.
- **Metadatos de la máquina (C.6, n.º 11).** `exp_cnn.py` ahora guarda `maquina` (CPU, núcleos, sistema, versiones de Python y NumPy) en cada JSON, y `RESULTADOS_FINALES.md` cita el CPU en las limitaciones. Las tres corridas se repitieron el 06/12 por eso. Métricas idénticas bit a bit; tiempos por época actuales: 71.9 / 70.6 / 46.8 s (antes 60.1 / 60.5 / 34.4 s). **La auditoría C.2 citaba los tiempos anteriores: hay que actualizarlos.** Las exactitudes no cambian.
- **Constantes del generador (C.6, n.º 9).** `RESULTADOS_FINALES.md` ahora dice explícitamente que 55,000 / 45,000 y la semilla 0 son constantes del código, no campos del JSON, y que la validación de la CNN usa 2,000 imágenes.
- **Reproducibilidad de H1.** Dato que puede ayudar: las CNN, repetidas en la misma máquina, salen idénticas bit a bit. Que H1 diera 98.45 % y luego 98.39 % es compatible con que las dos corridas se hicieran en máquinas distintas (otra biblioteca BLAS u otro orden de las sumas en paralelo). No está verificado.
- **Cronograma (B.2).** Investigado en el repositorio y en el avance:
  - El avance (`avance (4).pdf`, creado el 11/10/2026 según sus metadatos) fijaba H1 para el 1/11, H2 para el 18/11 y H3 para el 29/11 (Sec. 4).
  - El repositorio no tiene ningún commit antes del **03/12 a las 21:07** (`f167d17`). En ese commit entraron a la vez el framework completo, las pruebas, los primeros resultados y los `Tarea-*.md`, que dicen «Jue 3: preparar el entorno».
  - Es decir, **tampoco H1 ni H2 tienen constancia antes del 03/12**. El retraso de H3 es una consecuencia de eso, como prevé el propio avance: «un retraso en cualquiera de ellos desplaza todas las tareas que dependen de él».
  - La causa de fondo, por qué el código llegó al repositorio el 03/12, no consta en ningún archivo ni commit. La tiene que poner el equipo.
  - Texto propuesto, solo con lo que tiene evidencia:

  > **Cronograma.** El avance fijaba los hitos H1, H2 y H3 para el 1, el 18 y el 29 de noviembre. El framework completo (fases 0 a 2, con H1 y H2) se integró al repositorio el 3 de diciembre, [CAUSA: completar con el equipo]. Como cada hito depende del anterior (Sec. 4 del avance), los experimentos de la fase 3 se ejecutaron entre el 3 y el 6 de diciembre: los de clasificación quedaron congelados el 4 y los de tiny Shakespeare y optimizadores el 6, cuando también se repitieron H1 y H2. La entrega del 7 de diciembre no cambió.
