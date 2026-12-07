#import "../../comun/estilo.typ": *

= Convolución, normalización y resultados finales <sec:cnn>

== Convolución mediante im2col (Ec. 23 y 24)

La capa `Conv2d` implementa la correlación cruzada de la Ec. 23 sin bucles sobre ejemplos, canales ni posiciones, ya que la reduce a un único producto de matrices @lecun1998gradient. El tamaño de la salida es $H' = floor((H + 2p - k_h) \/ s) + 1$, y análogamente para el ancho. La transformación im2col desenrolla cada ventana receptiva, de tamaño C·k_h·k_w, en una columna de una matriz X_col de forma (C·k_h·k_w, m·H′·W′), cuyas filas siguen el mismo orden que el núcleo aplanado. Para construirla, el bucle de Python recorre solo los k_h·k_w desplazamientos posibles, nueve en el caso de un núcleo de 3 × 3, y en cada iteración copia de una vez la rebanada correspondiente de todo el lote. La convolución se reduce entonces a `Y_mat = K_mat @ X_col + b`, cuyo resultado se reordena a la forma (m, C_out, H′, W′).

En el paso hacia atrás, la convolución se comporta como una capa afín sobre X_col, de modo que su producto vector–Jacobiano es el de la Ec. 13 (Ec. 24). Si G denota el gradiente de la salida reordenado a (C_out, m·H′·W′), se obtiene ∂L/∂K = G X_colᵀ, ∂L/∂b = G·1 y ∂L/∂X_col = K_matᵀ G, y a este último se le aplica col2im para devolverlo a la forma de la imagen.

La razón por la que col2im es la operación adjunta de im2col merece una explicación. La transformación im2col es lineal, $X_"col" = P bold(x)$, donde P es una matriz de ceros y unos que copia cada píxel en todas las columnas cuyas ventanas lo contienen. Su producto vector–Jacobiano es Pᵀ, y aplicar Pᵀ equivale a sumar, en cada píxel, los gradientes de todas esas columnas, motivo por el cual col2im acumula en lugar de asignar. Cuando el paso es menor que el núcleo, las ventanas se solapan, y asignar haría perder gradiente. Una prueba lo ilustra con un núcleo de unos de 3 × 3, paso 1 y gradiente de unos sobre una imagen de 5 × 5, en la que el píxel central pertenece a nueve ventanas y recibe 9, una esquina recibe 1 y el centro de un borde recibe 3. Se trata, en definitiva, de la misma operación que una convolución transpuesta.

El agrupamiento máximo aplica im2col a cada canal por separado, guarda la posición del máximo de cada ventana y, en el paso hacia atrás, entrega el gradiente solo a esa posición, mientras que el agrupamiento promedio reparte el gradiente por igual entre las celdas de la ventana (Sec. 3.7.1).

== Normalización por lotes (Ec. 22)

`BatchNorm1d` normaliza cada característica con la media μ y la varianza s² del mini-lote, $hat(x) = (x - mu) \/ sqrt(s^2 + epsilon)$, y luego aplica la transformación afín $y = gamma hat(x) + beta$ @ioffe2015batch. `BatchNorm2d` reordena el tensor de forma (m, C, H, W) a (m·H·W, C) y reutiliza el mismo código, de modo que cada canal tiene una única estadística calculada sobre el lote y las posiciones. La capa se comporta de manera distinta según el modo, como se describe a continuación.

=== Comportamiento en entrenamiento

Durante el entrenamiento, la capa normaliza con la media y la varianza del mini-lote y, al mismo tiempo, actualiza unas estadísticas acumuladas mediante una media móvil con momento 0.1, en la que la varianza se corrige por el factor m/(m − 1) para que resulte insesgada. Como μ y s² dependen de la entrada, también intervienen en el gradiente, y la propagación hacia atrás implementa tal cual la forma compacta de la Ec. 22,
$ d x = gamma / (m sqrt(s^2 + epsilon)) (m G - sum G - hat(x) sum G hat(x)). $
Una consecuencia de este modo es que la salida de cada ejemplo depende de los demás ejemplos del lote, ya que se normaliza con estadísticas que cambian en cada mini-lote. Ese ruido, parecido al del _dropout_, explica que BatchNorm tenga cierto efecto regularizador, si bien su función principal es estabilizar y acelerar el entrenamiento, y con pocos datos no basta por sí sola para reducir la brecha de generalización (@sec:regularizacion).

=== Comportamiento en evaluación

En evaluación, la capa usa las estadísticas acumuladas como constantes, de modo que la salida de un ejemplo depende únicamente de ese ejemplo y el gradiente se reduce a dx = Gγ/√(s² + ε). Las estadísticas acumuladas no cambian en este modo.

=== Errores que la verificación numérica no detectaba

Durante el desarrollo aparecieron dos errores de BatchNorm que la verificación numérica no podía detectar, porque no afectan a la relación entre el paso hacia adelante y su derivada (bitácora, caso 8). El primero era que el paso hacia atrás leía el modo actual del módulo, de modo que, si se llamaba a `eval()` entre ambos pasos, usaba la fórmula equivocada; ahora el modo se guarda en la caché del paso hacia adelante. El segundo era que, con un solo valor por característica durante el entrenamiento, la varianza del lote se anulaba y arrastraba a cero la varianza acumulada, por lo que ahora ese caso produce un error explícito, aunque en evaluación sigue permitiéndose un único ejemplo.

== Preparación de los datos de CIFAR-10

CIFAR-10 se estandariza por canal, y para evitar una fuga de información la validación, de 5,000 imágenes, se separa antes de estimar la media y la desviación, que se calculan solo con las 45,000 imágenes de entrenamiento y se aplican luego a la validación y a la prueba. En una versión anterior la normalización usaba el conjunto completo, de modo que la validación filtraba información al entrenamiento (bitácora, caso 18). MNIST y Fashion-MNIST, en cambio, solo se escalan al intervalo [0, 1]. Al entrenamiento de CIFAR-10 se le aplica, además, un aumento de datos que consiste en un recorte aleatorio de 32 × 32 sobre la imagen con cuatro píxeles de relleno reflejado y un volteo horizontal con probabilidad 0.5, mientras que la validación y la prueba no se aumentan.

== Verificación

Todas las filas de la tabla de H2 correspondientes a esta sección aprueban (@anexo-a). Las convoluciones con paso 1 y 2 tienen un margen de 0.02, los dos tipos de agrupamiento quedan en 0.00, BatchNorm1d alcanza 0.19 en entrenamiento y 0.04 en evaluación, y BatchNorm2d registra 0.35, el mayor margen de toda la tabla pero todavía lejos de 1, mientras que la red convolucional completa con su pérdida queda en 0.01. Como la verificación numérica solo garantiza que el paso hacia atrás es la derivada del paso hacia adelante, se añadió una prueba que compara la salida de im2col con cuatro bucles anidados que implementan literalmente la Ec. 23, con paso 2 y relleno 1, para asegurar que el paso hacia adelante calcula la convolución correcta.

== Experimentos con la red convolucional

La red usada en los tres conjuntos de datos tiene dos bloques convolucionales, cada uno formado por una convolución de 3 × 3, BatchNorm2d, ReLU y un agrupamiento máximo de 2 × 2, con 16 y 32 canales respectivamente, seguidos de un _dropout_ con probabilidad de conservación 0.7, una capa densa de 128 unidades con ReLU y la capa de salida de 10 clases. Como las convoluciones usan relleno 1, solo el agrupamiento reduce el tamaño espacial, que pasa de 28 a 14 y luego a 7 en MNIST, y de 32 a 16 y luego a 8 en CIFAR-10. El modelo tiene 207,018 parámetros en MNIST y Fashion-MNIST y 268,746 en CIFAR-10, de los cuales cerca del 97 % pertenecen a la primera capa densa, mientras que las dos convoluciones suman apenas 4,800 (cifras calculadas a partir de la arquitectura, que no figuran en los archivos JSON).

El entrenamiento fue igual en los tres conjuntos, con entropía cruzada fusionada, AdamW (η = 2·10⁻³ y decaimiento desacoplado de 10⁻⁴), lotes de 64, planificador coseno hasta cero, recorte del gradiente con c = 5 y parada temprana con paciencia de 4 épocas, restaurando al final el mejor modelo, y semilla 0. Para ahorrar tiempo, la validación usó las primeras 2,000 de las 5,000 imágenes reservadas, mientras que la prueba usó las 10,000 completas. Entre un conjunto y otro solo variaron los datos y la duración del entrenamiento. En MNIST y Fashion-MNIST, con imágenes de 1 × 28 × 28, se usaron las 55,000 imágenes de entrenamiento durante 3 y 5 épocas, respectivamente, y sin aumento de datos. En CIFAR-10, con imágenes de 3 × 32 × 32, se entrenó durante 10 épocas con 20,000 de las 45,000 imágenes disponibles y con el aumento de recorte y volteo descrito antes. La @tab:cnnres recoge los resultados.

#tabla(
  [Resultados de la red convolucional (`results/exp_cnn_*.json`).],
  columns: 4,
  align: (left, right, right, left),
  [*Conjunto*], [*Exactitud de prueba*], [*Pérdida de prueba*], [*Mejor validación (época)*],
  [MNIST], [*98.89 %*], [0.0309], [98.70 % (2)],
  [Fashion-MNIST], [*91.20 %*], [0.2416], [91.35 % (5)],
  [CIFAR-10], [*65.87 %*], [0.9776], [65.65 % (10)],
) <tab:cnnres>

La parada temprana no llegó a detener ninguna corrida, aunque sí determinó qué modelo se evaluó. En MNIST, la validación alcanzó 98.70 % tanto en la segunda como en la tercera época, y como la tercera no supera a la segunda, se restauraron los pesos de la época 2, que son los que produjeron la cifra de prueba. La @tab:cnnevol y la @fig:cnn muestran la evolución por época.

#tabla(
  [Evolución por época de la red convolucional. La exactitud de entrenamiento se mide en línea, con _dropout_ y aumento activos.],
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
) <tab:cnnevol>

#fig("exp_cnn_curvas.png", [Pérdida y exactitud por época de la red convolucional en los tres conjuntos; la línea discontinua marca la exactitud de prueba.], width: 95%) <fig:cnn>

Frente al perceptrón de H1, que tiene 535,818 parámetros y se entrenó durante 15 épocas, la red convolucional usa el 39 % de los parámetros y menos épocas, y aun así comete menos errores. En MNIST, el error de prueba baja de 1.61 % a 1.11 % con solo tres épocas, lo que supone un 31 % menos de errores, y en Fashion-MNIST baja de 10.42 % a 8.80 % con cinco épocas, un 16 % menos. Es cierto que la comparación no está controlada, porque también cambian la tasa de aprendizaje, el tamaño del lote, el planificador y el _dropout_, pero ilustra lo que predice la Sec. 3.7.1, a saber, que la conectividad local y los pesos compartidos logran más exactitud con menos parámetros.

Con el mismo modelo, Fashion-MNIST resulta bastante más difícil que MNIST (91.20 % frente a 98.89 %), lo cual es razonable dado que las prendas se parecen más entre sí que los dígitos; aun así, la brecha final entre entrenamiento y validación, de 0.79 puntos, indica poco sobreajuste. CIFAR-10, por el contrario, queda subajustado, y su exactitud de entrenamiento (60.30 %) permanece por debajo de la de validación (65.65 %) en todas las épocas. Esto no es un error, sino la consecuencia de que la red se entrena con imágenes recortadas y volteadas y con el 30 % de las activaciones apagadas, mientras que la validación se mide en modo de evaluación, sin aumento ni _dropout_. Como además la pérdida de validación sigue bajando hasta la última época, el límite de este resultado está en la capacidad del modelo y en el cómputo disponible, y no en el sobreajuste.

Finalmente, al repetir las tres corridas el 6 de diciembre con la misma semilla, todas las métricas resultaron idénticas bit a bit a las de la corrida anterior, y solo cambiaron los tiempos por época.

== Resultados finales

La @tab:finales reúne los resultados de todo el proyecto, tal como figuran en `results/RESULTADOS_FINALES.md`, archivo que se genera automáticamente a partir de los JSON, de modo que ninguna cifra se copia a mano. En clasificación se informa la exactitud de prueba y, en _tiny Shakespeare_, la pérdida de validación final.

#tabla(
  [Resultados finales del proyecto.],
  columns: (auto, auto, auto, auto, 1fr),
  align: (left, left, left, right, left),
  [*Conjunto*], [*Modelo*], [*Épocas o iteraciones*], [*Resultado*], [*Archivo de origen*],
  [MNIST], [MLP (H1)], [15 épocas], [98.39 %], [`h1_mnist_mlp.json`],
  [MNIST], [CNN], [3 épocas], [98.89 %], [`exp_cnn_mnist.json`],
  [Fashion-MNIST], [CNN], [5 épocas], [91.20 %], [`exp_cnn_fashion.json`],
  [CIFAR-10], [CNN (20,000 imágenes)], [10 épocas], [65.87 %], [`exp_cnn_cifar10.json`],
  [Fashion-MNIST], [MLP (comparación)], [15 épocas], [89.58 %], [`h1_fashion_mlp.json`],
  [tiny Shakespeare], [RNN], [600 iteraciones], [1.9515 nats], [`exp_char_rnn.json`],
  [tiny Shakespeare], [LSTM], [600 iteraciones], [2.1119 nats], [`exp_char_lstm.json`],
  [tiny Shakespeare], [Transformer], [600 iteraciones], [1.9672 nats], [`exp_char_transformer.json`],
  [tiny Shakespeare], [RNN sin recorte], [600 iteraciones], [1.9649 nats], [`exp_char_rnn_noclip.json`],
) <tab:finales>
