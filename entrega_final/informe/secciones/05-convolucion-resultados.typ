#import "../../comun/estilo.typ": *

= Convolución, normalización y resultados finales <sec:cnn>

== Convolución vía im2col (Ec. 23–24)

`Conv2d` (`dlcero/nn/conv.py:11-43`) implementa la correlación cruzada de la Ec. 23 sin bucles sobre ejemplos, canales ni posiciones: la convierte en un solo producto de matrices @lecun1998gradient.

*Forward.*
- *Tamaño de salida (Ec. 23):* $H' = floor((H + 2p - k_h) \/ s) + 1$, y lo mismo para W′ (`conv_out_size`, `dlcero/functional.py:7-9`).
- *im2col* (`dlcero/functional.py:12-27`) desenrolla cada ventana receptiva de tamaño C·k_h·k_w en una columna de X_col, de forma (C·k_h·k_w, m·H′·W′). Las filas siguen el orden (C, k_h, k_w), el mismo de `K.reshape(C_out, -1)`, y las columnas el orden (m, H′, W′). El bucle de Python recorre solo los k_h·k_w desplazamientos (9 con un núcleo 3×3); cada iteración copia de una vez, con paso s, la rebanada correspondiente de todo el lote.
- *Producto:* `Y_mat = K_mat @ X_col + b`, con K_mat de forma (C_out, C·k_h·k_w), que después se reordena a (m, C_out, H′, W′).

*Backward y por qué col2im es el adjunto de im2col.* Con G_mat el gradiente de salida reordenado a (C_out, m·H′·W′), la convolución es una capa afín sobre X_col, y su VJP es el de la Ec. 13 (Ec. 24):

#tabla(
  [Backward de la convolución (`dlcero/nn/conv.py:36-43`).],
  columns: 3,
  [*Cantidad*], [*Fórmula*], [*Código*],
  [∂L/∂K], [$G_"mat" X_"col"^T$], [`G_mat @ X_col.T`],
  [∂L/∂b], [$G_"mat" bold(1)$], [`G_mat.sum(axis=1)`],
  [∂L/∂X_col], [$K_"mat"^T G_"mat"$], [`K_mat.T @ G_mat`],
  [∂L/∂X], [col2im(∂L/∂X_col)], [`col2im(...)`],
)

im2col es lineal: $X_"col" = P bold(x)$, donde P es una matriz de ceros y unos que copia cada píxel en todas las columnas cuyas ventanas lo contienen. Su VJP es Pᵀ, y aplicar Pᵀ significa *sumar* en cada píxel los gradientes de todas esas columnas. Por eso `col2im` acumula con `+=` (`dlcero/functional.py:40`). Cuando el paso es menor que el núcleo, las ventanas se solapan, y asignar en lugar de sumar perdería gradiente. Con un núcleo 3×3 de unos, paso 1 y G de unos sobre una imagen 5×5, el píxel central pertenece a 9 ventanas y recibe 9, la esquina recibe 1 y el centro de un borde recibe 3 (`tests/test_casos_limite.py:61-69`). Es la misma operación que una convolución transpuesta.

*Submuestreo.* `MaxPool2d` aplica im2col a cada canal por separado, guarda el `argmax` de cada ventana y devuelve el máximo; en el backward solo esa posición recibe el gradiente y las demás reciben 0. `AvgPool2d` reparte G/(k_h·k_w) entre las celdas de cada ventana (Sec. 3.7.1).

== Normalización por lotes (Ec. 22)

`BatchNorm1d` (`dlcero/nn/norm.py:23-72`) normaliza cada característica con la media μ y la varianza s² del mini-lote: $hat(x) = (x - mu) \/ sqrt(s^2 + epsilon)$, $y = gamma hat(x) + beta$ @ioffe2015batch. `BatchNorm2d` reordena (m, C, H, W) a (m·H·W, C) y reutiliza el mismo código, así que cada canal tiene una sola estadística, calculada sobre el lote y las posiciones.

#tabla(
  [BatchNorm en entrenamiento y en evaluación.],
  columns: (auto, 1fr, 1fr),
  [], [*Entrenamiento*], [*Evaluación*],
  [μ, s²], [del mini-lote], [`running_mean`, `running_var`],
  [Estadísticas acumuladas], [media móvil con momentum 0.1; la varianza se corrige con m/(m − 1)], [no cambian],
  [Backward], [μ y s² dependen de x y entran en el gradiente (Ec. 22)], [μ y s² son constantes: dx = Gγ/√(s² + ε)],
  [Salida de un ejemplo], [depende de los demás ejemplos del lote], [depende solo de ese ejemplo],
)

El backward compacto de la Ec. 22 se implementa tal cual: $d x = gamma \/ (m sqrt(s^2 + epsilon)) (m G - sum G - hat(x) sum G hat(x))$.

*Dos errores que el _gradient checking_ no veía* (bitácora, caso 8):
- El backward leía el modo *actual* del módulo. Si se llamaba a `eval()` entre el forward y el backward, usaba la fórmula equivocada. Ahora el modo se guarda en la caché del forward.
- Con un solo valor por característica en entrenamiento, la varianza del lote es 0 y `running_var` se iba a 0. Ahora se lanza `ValueError`. En evaluación sí se permite un solo ejemplo.

*Por qué regulariza.* En entrenamiento, μ y s² cambian en cada mini-lote, así que cada ejemplo se normaliza con un ruido que depende de los otros ejemplos del lote, parecido al del _dropout_. Su función principal es estabilizar y acelerar el entrenamiento; con pocos datos, por sí sola no reduce la brecha (@sec:regularizacion).

== Datos: CIFAR-10 sin fuga y aumento de datos

- *Normalización sin fuga* (`dlcero/data.py:91-114`). CIFAR-10 se estandariza por canal. La validación (5,000 imágenes) se separa *antes* de estimar la media y la desviación, que salen solo de las 45,000 imágenes de entrenamiento; las de validación y prueba se normalizan con ellas. Antes se normalizaba con todo el conjunto y la validación filtraba información al entrenamiento (bitácora, caso 18). MNIST y Fashion-MNIST solo se escalan a [0, 1].
- *Aumento de datos* `random_crop_flip` (`dlcero/data.py:156-168`): recorte aleatorio de 32×32 sobre la imagen con 4 píxeles de relleno reflejado y volteo horizontal con probabilidad 0.5. Solo se aplica al entrenamiento de CIFAR-10.

== Verificación

Las filas de la tabla H2 que corresponden a esta sección (@anexo-a) aprueban: Conv2d con paso 1 y 2 (margen 0.02), MaxPool2d y AvgPool2d (0.00), BatchNorm1d en entrenamiento (0.19) y en evaluación (0.04), BatchNorm2d (0.35, el mayor margen de toda la tabla, todavía lejos de 1) y la CNN completa con entropía cruzada (0.01). Además:
- *Contra la definición.* `test_conv2d_matches_naive_loop` compara la salida vía im2col con cuatro bucles anidados que implementan literalmente la Ec. 23, con paso 2 y relleno 1. El _gradient checking_ prueba que el backward es la derivada del forward; esta prueba comprueba que el forward es la convolución correcta.
- `test_conv2d` verifica tres combinaciones de paso y relleno: (1, 0), (1, 1) y (2, 1).

== Experimentos con la CNN

*Modelo* (`small_cnn`, `experiments/exp_cnn.py:20-28`), con ancho 16:

#align(center, block(inset: 6pt, stroke: 0.5pt + luma(160), radius: 3pt, text(size: 9.5pt)[
  [Conv 3×3 (16) → BatchNorm2d → ReLU → MaxPool 2×2] → [Conv 3×3 (32) → BatchNorm2d → ReLU → MaxPool 2×2] \
  → Flatten → Dropout(p_keep = 0.7) → Densa 128 → ReLU → Densa 10
]))

Las convoluciones usan relleno 1, así que solo el agrupamiento reduce el tamaño: 28 → 14 → 7 en MNIST y 32 → 16 → 8 en CIFAR-10. El modelo tiene *207,018 parámetros* en MNIST y Fashion-MNIST y *268,746* en CIFAR-10. Cerca del 97 % está en la primera capa densa, y las dos convoluciones suman solo 4,800 (cálculo a partir de `small_cnn`; no figura en el JSON).

*Entrenamiento*, igual en los tres conjuntos: entropía cruzada fusionada, AdamW (η = 2·10⁻³, _weight decay_ desacoplado 10⁻⁴), lote 64, coseno hasta 0 por iteración, recorte del gradiente con c = 5 y `EarlyStopping(patience = 4)` sobre la exactitud de validación, con el mejor modelo restaurado al final. Semilla 0. Para ahorrar tiempo, la validación usa las primeras 2,000 de las 5,000 imágenes separadas; la prueba usa las 10,000 completas.

#tabla(
  [Configuración de las corridas de la CNN.],
  columns: 5,
  align: (left, center, right, right, left),
  [*Conjunto*], [*Entrada*], [*Épocas*], [*Ejemplos de entrenamiento*], [*Aumento*],
  [MNIST], [1×28×28], [3], [55,000 (todo)], [no],
  [Fashion-MNIST], [1×28×28], [5], [55,000 (todo)], [no],
  [CIFAR-10], [3×32×32], [10], [20,000 de 45,000], [recorte + volteo],
)

#tabla(
  [Resultados de la CNN (`results/exp_cnn_*.json`).],
  columns: 4,
  align: (left, right, right, left),
  [*Conjunto*], [*Exactitud de prueba*], [*Pérdida de prueba*], [*Mejor validación (época)*],
  [MNIST], [*98.89 %*], [0.0309], [98.70 % (2)],
  [Fashion-MNIST], [*91.20 %*], [0.2416], [91.35 % (5)],
  [CIFAR-10], [*65.87 %*], [0.9776], [65.65 % (10)],
)

La parada temprana no detuvo ninguna corrida (la paciencia de 4 épocas no se agotó), pero sí decidió qué modelo se evaluó. En MNIST la validación dio 98.70 % en las épocas 2 y 3; como la época 3 no *supera* a la 2, `EarlyStopping` restauró los pesos de la época 2, y la cifra de prueba corresponde a ese modelo. La prueba no se usó para elegir nada.

#tabla(
  [Evolución por época de la CNN (`history` de cada JSON; la exactitud de entrenamiento es en línea, con _dropout_ y aumento activos).],
  columns: 6,
  align: (left, right, right, right, right, right),
  [*Conjunto*], [*Época*], [*Pérdida entren.*], [*Exactitud entren.*], [*Pérdida val.*], [*Exactitud val.*],
  [MNIST], [1], [0.1674], [94.71 %], [0.0742], [97.95 %],
  [], [2], [0.0581], [98.16 %], [0.0443], [98.70 %],
  [], [3], [0.0360], [98.85 %], [0.0421], [98.70 %],
  [Fashion-MNIST], [1], [0.4521], [83.93 %], [0.3154], [88.30 %],
  [], [3], [0.2619], [90.25 %], [0.2447], [89.75 %],
  [], [5], [0.2107], [92.14 %], [0.2262], [91.35 %],
  [CIFAR-10], [1], [1.7378], [36.80 %], [1.4107], [49.95 %],
  [], [4], [1.2787], [54.38 %], [1.0986], [61.55 %],
  [], [7], [1.1567], [58.74 %], [1.0024], [64.55 %],
  [], [10], [1.1151], [60.30 %], [0.9748], [65.65 %],
)

#fig("exp_cnn_curvas.png", [Pérdida y exactitud por época de la CNN en los tres conjuntos; la línea discontinua marca la exactitud de prueba.], width: 95%)

*Interpretación.*
- *La convolución aprovecha la estructura de la imagen.* Frente al MLP de H1 (535,818 parámetros y 15 épocas), la CNN tiene el 39 % de los parámetros y menos épocas, y aun así comete menos errores. En MNIST el error de prueba baja de 1.61 % a 1.11 % (un 31 % menos de errores) con 3 épocas; en Fashion-MNIST, de 10.42 % a 8.80 % (un 16 % menos) con 5 épocas. La comparación no está controlada, porque también cambian η, el lote, el planificador y el _dropout_. Lo que muestra es que la conectividad local y los pesos compartidos dan más exactitud con menos parámetros, como predice la Sec. 3.7.1.
- *Fashion-MNIST es más difícil que MNIST* con el mismo modelo (91.20 % frente a 98.89 %): las prendas se parecen más entre sí que los dígitos. La brecha final entre el entrenamiento en línea y la validación es de 0.79 puntos: hay poco sobreajuste.
- *CIFAR-10 queda subajustado.* La exactitud de entrenamiento en línea (60.30 %) está *por debajo* de la de validación (65.65 %) en todas las épocas. No es un error: en entrenamiento la red ve imágenes recortadas y volteadas, con el 30 % de las activaciones apagadas, mientras que la validación se mide en modo evaluación, sin aumento ni _dropout_. La pérdida de validación sigue bajando hasta la última época. Con un modelo de ancho 16, menos de la mitad de los datos y 10 épocas, el límite está en la capacidad y en el cómputo, no en el sobreajuste.
- *Reproducibilidad.* Al repetir las tres corridas el 06/12 con la misma semilla, todas las métricas salieron idénticas bit a bit a las de la corrida anterior (commit `7767385`). Solo cambiaron los tiempos por época.

== Tabla final de resultados

`results/RESULTADOS_FINALES.md` reúne las cifras de todo el equipo. Lo genera `experiments/make_resultados_finales.py`: cada celda se lee de un JSON y nada se copia a mano.

#tabla(
  [Resultados finales del proyecto (`results/RESULTADOS_FINALES.md`).],
  columns: (auto, auto, auto, auto, 1fr),
  align: (left, left, left, right, left),
  [*Conjunto*], [*Modelo*], [*Épocas / ejemplos*], [*Resultado*], [*JSON*],
  [MNIST], [MLP (H1)], [15 / 55,000], [98.39 %], [`h1_mnist_mlp.json`],
  [MNIST], [CNN], [3 / 55,000], [98.89 %], [`exp_cnn_mnist.json`],
  [Fashion-MNIST], [CNN], [5 / 55,000], [91.20 %], [`exp_cnn_fashion.json`],
  [CIFAR-10], [CNN], [10 / 20,000], [65.87 %], [`exp_cnn_cifar10.json`],
  [Fashion-MNIST], [MLP (comparación)], [15 / 55,000], [89.58 %], [`h1_fashion_mlp.json`],
  [tiny Shakespeare], [RNN], [600 iter. (lote 32)], [1.9515 nats], [`exp_char_rnn.json`],
  [tiny Shakespeare], [LSTM], [600 iter. (lote 32)], [2.1119 nats], [`exp_char_lstm.json`],
  [tiny Shakespeare], [Transformer], [600 iter. (lote 32)], [1.9672 nats], [`exp_char_transformer.json`],
  [tiny Shakespeare], [RNN sin recorte], [600 iter. (lote 32)], [1.9649 nats], [`exp_char_rnn_noclip.json`],
)

En clasificación, el resultado es la exactitud de prueba; en _tiny Shakespeare_, la pérdida de validación final.
