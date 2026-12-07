#import "../../comun/estilo.typ": *

= Optimizadores, atención y modelos de lenguaje <sec:optim>

== Optimizadores (Tabla 6, Ec. 18 y 19)

Todos los optimizadores comparten la misma interfaz, con los métodos `step()` y `zero_grad()` sobre los parámetros del modelo, y cada uno se distingue únicamente por su regla de actualización. En lo que sigue, g denota el gradiente, η la tasa de aprendizaje y ε una constante pequeña que evita divisiones entre cero.

=== Descenso por gradiente y métodos con momento

SGD actualiza los parámetros en la dirección opuesta al gradiente, $theta <- theta - eta g$. El método de Momentum, o de la bola pesada, acumula una velocidad que promedia los gradientes recientes, $v <- beta v + g$, y avanza con ella, $theta <- theta - eta v$. La variante de Nesterov mantiene la misma acumulación, $u <- beta u + g$, pero corrige el paso anticipando la posición siguiente, $theta <- theta - eta (g + beta u)$.

=== Métodos adaptativos

AdaGrad adapta la tasa de cada coordenada según la suma de los cuadrados de sus gradientes pasados, $s <- s + g^2$, y avanza con $theta <- theta - eta g \/ (sqrt(s) + epsilon)$, de modo que las coordenadas con gradientes grandes reciben pasos cada vez menores. Como esa suma solo crece, RMSProp la reemplaza por un promedio exponencial, $v <- rho v + (1 - rho) g^2$, y avanza con $theta <- theta - eta g \/ (sqrt(v) + epsilon)$.

=== Adam y AdamW

Adam (Ec. 18) @kingma2015adam combina ambas ideas, ya que mantiene un promedio exponencial del gradiente y otro de su cuadrado,
$ m <- beta_1 m + (1 - beta_1) g, quad v <- beta_2 v + (1 - beta_2) g^2, quad theta <- theta - eta hat(m) / (sqrt(hat(v)) + epsilon). $
Como m y v parten de cero, en los primeros pasos subestiman sus valores, y por eso se corrigen mediante $hat(m) = m \/ (1 - beta_1^t)$ y $hat(v) = v \/ (1 - beta_2^t)$. En el primer paso se obtiene $hat(m) = g$ y $hat(v) = g^2$, de modo que la actualización vale η·sign(g) con independencia de la escala del gradiente, propiedad que verifica una de las pruebas del framework.

AdamW (Ec. 19) @loshchilov2019decoupled añade a la regla de Adam un decaimiento de los pesos, $theta <- theta - eta lambda theta$, que se aplica fuera de m y v, y es precisamente ahí donde se diferencia de la regularización L2. Con L2 acoplada, el término λθ se suma al gradiente antes de entrar en m y v, y en consecuencia Adam lo divide entre $sqrt(hat(v))$, de modo que los pesos con gradientes grandes reciben poco decaimiento y los de gradientes pequeños reciben mucho, y la regularización deja de ser uniforme. AdamW, en cambio, aplica λθ después de la normalización adaptativa, con la misma intensidad para todos los pesos. En ambos casos, los sesgos y los parámetros de normalización quedan exentos del decaimiento.

=== Cuadrática mal condicionada

El primer experimento minimiza $f(theta) = 1/2 theta^T A theta$ con A = diag(1, 25), cuyo número de condición es κ = 25, partiendo de θ₀ = (−4, 1.5). La @tab:cuadratica recoge la distancia al mínimo tras 60 y 300 pasos y el primer paso en que esa distancia baja de 10⁻⁶, y la @fig:cuadratica muestra las trayectorias.

#tabla(
  [Distancia f − f\* al mínimo en la cuadrática con κ = 25 (`results/exp_optim_cuadratica.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Optimizador*], [*Tras 60 pasos*], [*Tras 300 pasos*], [*Primer paso bajo 10⁻⁶*],
  [SGD (η = 0.07)], [1.32·10⁻³], [9.8·10⁻¹⁹], [110],
  [Momentum (η = 0.03, β = 0.7)], [*2.28·10⁻⁸*], [3.8·10⁻⁴⁶], [*44*],
  [Nesterov (η = 0.03, β = 0.7)], [2.87·10⁻⁷], [1.9·10⁻⁴⁰], [57],
  [AdaGrad (η = 0.5)], [1.19·10⁻²], [1.1·10⁻¹²], [158],
  [RMSProp (η = 0.05, ρ = 0.9)], [5.10·10⁻¹], [8.1·10⁻³], [113#footnote[RMSProp sin planificador baja de 10⁻⁶ en el paso 113, pero no se mantiene allí, pues sigue oscilando y a los 300 pasos su distancia vuelve a ser de 8.1·10⁻³.]],
  [RMSProp con coseno], [5.74·10⁻¹], [1.0·10⁻³¹], [122],
  [Adam (η = 0.1)], [2.57·10⁻²], [5.5·10⁻¹³], [157],
  [Adam con coseno (η = 0.1)], [3.24·10⁻²], [2.2·10⁻⁹], [162],
) <tab:cuadratica>

#fig("fig4_optimizadores_cuadratica.png", [Trayectorias durante los primeros 60 pasos y distancia al mínimo durante 300 pasos en la cuadrática con κ = 25.], width: 92%) <fig:cuadratica>

Momentum resulta el método más rápido, ya que alcanza la tolerancia en 44 pasos frente a los 110 de SGD. La explicación es que, en la dirección de curvatura alta, el gradiente cambia de signo de un paso a otro y sus oscilaciones se cancelan en el promedio v, mientras que en la dirección plana los gradientes conservan el signo, se acumulan y elevan la velocidad efectiva hasta η/(1 − β). RMSProp sin planificador, en cambio, no llega a converger, porque al dividir entre $sqrt(v) approx |g|$ su paso conserva una magnitud cercana a η en cada coordenada aun en las proximidades del mínimo, de modo que oscila a su alrededor. Basta con añadir un planificador coseno, que lleva η a cero, para que la oscilación se apague y el mismo método llegue a 10⁻³¹. Por último, los métodos adaptativos no aportan ventajas en este problema, dado que, con solo dos coordenadas y una matriz diagonal, un Momentum bien sintonizado ya compensa el mal condicionamiento.

=== Perceptrón multicapa en MNIST

El segundo experimento entrena un perceptrón con capas de 784, 256, 128 y 10 unidades y ReLU, con lotes de 128 ejemplos, durante 5 épocas y con la misma semilla para todos los optimizadores. Los resultados figuran en la @tab:optmnist y la @fig:optmnist.

#tabla(
  [Optimizadores en MNIST tras 5 épocas (`results/exp_optimizadores_mnist.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Optimizador*], [*Validación (época 5)*], [*Prueba*], [*‖W‖ final*],
  [SGD (η = 0.1)], [95.98 %], [96.65 %], [29.8],
  [Momentum (η = 0.01, β = 0.9)], [96.26 %], [96.85 %], [29.8],
  [Nesterov (η = 0.01, β = 0.9)], [96.16 %], [96.89 %], [29.8],
  [AdaGrad (η = 0.01)], [97.30 %], [97.69 %], [33.1],
  [RMSProp (η = 10⁻³)], [97.42 %], [97.66 %], [38.1],
  [Adam (η = 10⁻³)], [97.66 %], [97.73 %], [37.0],
  [Adam con L2 (λ = 10⁻²)], [94.14 %], [*94.73 %*], [*7.8*],
  [AdamW (λ = 10⁻²)], [97.58 %], [*97.69 %*], [36.4],
) <tab:optmnist>

#fig("exp_optimizadores_mnist.png", [Pérdida de entrenamiento (media móvil) y exactitud de validación de cada optimizador en MNIST.], width: 85%) <fig:optmnist>

Los métodos adaptativos superan a SGD y Momentum en alrededor de un punto tras cinco épocas. El resultado más llamativo, sin embargo, es el de la regularización, pues con el mismo λ = 10⁻² Adam con L2 acoplada pierde tres puntos (94.73 %), mientras que AdamW no pierde ninguno (97.69 %). La norma final de los pesos es coherente con el mecanismo descrito antes, ya que L2 los reduce hasta 7.8 y AdamW los deja en 36.4, cerca del valor de Adam sin regularizar. Conviene precisar que el experimento mide el efecto y no el mecanismo, el cual se deduce de la Ec. 18; aun así, la consecuencia práctica es clara, puesto que un valor de λ ajustado para una variante no puede trasladarse a la otra.

== Planificadores y recorte del gradiente

El framework ofrece tres planificadores de la tasa de aprendizaje. El de paso fijo (`StepLR`) multiplica la tasa por un factor γ cada s pasos, $eta_t = eta_0 gamma^(floor(t \/ s))$. El coseno (`CosineAnnealingLR`) la reduce suavemente desde $eta_0$ hasta $eta_"min"$ a lo largo de T pasos,
$ eta_t = eta_"min" + 1/2 (eta_0 - eta_"min")(1 + cos(pi t \/ T)), $
y el calentamiento seguido de coseno (`WarmupCosine`) la hace crecer linealmente, $eta_t = eta_0 (t + 1) \/ T_w$, durante los primeros $T_w$ pasos, para luego continuar con el coseno hasta T. El calentamiento evita dar pasos grandes mientras m y v todavía son estimaciones ruidosas, y el coseno elimina la oscilación final observada en RMSProp al llevar η a cero. Los modelos de lenguaje de este trabajo usan AdamW (λ = 10⁻²) con calentamiento durante 50 pasos seguido de un coseno hasta el paso 600.

El recorte del gradiente se aplica sobre la norma global, $g <- g dot min(1, c \/ norm(g))$, calculada sobre todos los parámetros a la vez para conservar la dirección del gradiente. Si la norma resulta infinita o indefinida, el framework lanza un error en lugar de propagar valores NaN.

== Atención multi-cabeza (Ec. 28 y 29) <sec:atencion>

La atención escalada calcula
$ S = (Q K^T) / sqrt(d_k) + M, quad A = "softmax"_"filas"(S), quad O = A V, $
con $d_k = d_"model" \/ h$ por cabeza @vaswani2017attention. El factor $1 \/ sqrt(d_k)$ se justifica porque, si las componentes de q y k tienen varianza unitaria, el producto qᵀk suma d_k términos y su varianza es d_k; sin la escala, los logits crecerían con $sqrt(d_k)$, la softmax se saturaría hasta volverse casi una función indicadora y su Jacobiano tendería a cero, con lo que el gradiente se desvanecería. La máscara causal M vale −∞ por encima de la diagonal, de modo que cada posición atiende solo a las anteriores, y dos pruebas lo confirman, verificando que cada fila de A suma 1 y que modificar posiciones futuras no altera las salidas pasadas.

La propagación hacia atrás sigue la regla del producto vector–Jacobiano, con $d V = A^T d O$, $d A = d O thin V^T$, $d S = A dot.o (d A - "rowsum"(d A dot.o A))$, $d Q = d S thin K \/ sqrt(d_k)$ y $d K = d S^T Q \/ sqrt(d_k)$. Como la entrada alimenta a las tres proyecciones Q, K y V, sus contribuciones se suman, lo que constituye otro caso del fan-out de la Ec. 5.

La atención ofrece, además, un ejemplo instructivo de gradiente nulo por estructura. El sesgo b_K de la proyección de claves suma el término $q_i^T b_K$ a toda la fila i de S, y la softmax es invariante a sumar una constante por fila, de manera que ese sesgo no afecta a la pérdida y su gradiente es exactamente cero. Por esa razón aparece como inconcluso en la tabla de H2, y una prueba aparte comprueba que su gradiente es menor que 10⁻¹², lo cual descarta un error en la propagación hacia atrás (bitácora, caso 2). Todos los módulos de atención, tanto la versión estándar como la causal y el bloque Transformer, aprueban la verificación.

== Bloque Transformer pre-LN (Sec. 3.7.4)

El bloque Transformer aplica dos subcapas con normalización previa y conexión residual,
$ bold(x) <- bold(x) + "MHA"("LN"(bold(x))), quad bold(x) <- bold(x) + "FFN"("LN"(bold(x))), $
donde la red de alimentación directa está formada por una capa densa de d a 4d, una GELU y otra capa densa de 4d a d. En el código, `TransformerBlock` combina la clase `Residual` con una envoltura que aplica `LayerNorm` antes de cada subcapa. El atajo residual aporta el término identidad en $partial L \/ partial bold(x) = bold(g) + J_F^T bold(g)$ (Ec. 30), que deja pasar el gradiente sin atenuación a través de toda la pila @he2016deep, y al situar la normalización antes de la subcapa ese camino directo no queda afectado por ella, lo que estabiliza el entrenamiento sin necesidad de calentamientos largos. A diferencia de BatchNorm, LayerNorm normaliza cada ejemplo y cada posición por separado, de modo que no depende del lote y se comporta igual en entrenamiento y en evaluación. El modelo de lenguaje completa la arquitectura con una codificación posicional sinusoidal, sin parámetros, y una normalización final.

== Modelos de lenguaje por carácter en _tiny Shakespeare_

Los tres modelos recurrentes y de atención se compararon en la predicción del siguiente carácter de _tiny Shakespeare_, un texto de 1,115,394 caracteres con un vocabulario de 65 símbolos, del que se reservó el 10 % para validación. Todos compartieron la configuración, con dimensión 128, dos capas, secuencias de 64 caracteres, lotes de 32, 600 iteraciones, AdamW (η = 3·10⁻³, λ = 10⁻²) con calentamiento y coseno, y recorte con c = 1; el Transformer usó, además, cuatro cabezas. La @tab:char resume los resultados, y la @tab:charevol y la @fig:char muestran su evolución.

#tabla(
  [Modelos de lenguaje por carácter en _tiny Shakespeare_ (`results/exp_char_*.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Modelo*], [*Parámetros*#footnote[Calculados a partir de la arquitectura, ya que no figuran en los archivos JSON.]], [*Pérdida de validación (nats)*], [*Bits por carácter*],
  [RNN], [82,497], [*1.952*], [2.82],
  [LSTM], [279,873], [2.112], [3.05],
  [Transformer], [413,505], [1.967], [2.84],
  [RNN sin recorte], [82,497], [1.965], [2.83],
) <tab:char>

#tabla(
  [Pérdida de validación cada 100 iteraciones.],
  columns: 7,
  align: (left, right, right, right, right, right, right),
  [*Modelo*], [*100*], [*200*], [*300*], [*400*], [*500*], [*600*],
  [RNN], [2.31], [2.12], [2.00], [1.96], [1.96], [1.95],
  [LSTM], [2.74], [2.31], [2.20], [2.13], [2.11], [2.11],
  [Transformer], [2.56], [2.30], [2.12], [2.00], [1.97], [1.97],
) <tab:charevol>

// Cada PNG (1012 × 426 px) tiene dos paneles; se recorta cada mitad para formar una cuadrícula de 2 × 3.
#let panel(archivo, x0, x1) = layout(sz => {
  let w = sz.width
  let d = w * 1012 / (x1 - x0)
  box(width: w, height: d * 426 / 1012, clip: true, place(top + left, dx: -d * x0 / 1012, image("/results/figures/" + archivo, width: d)))
})
#let modelos = ("exp_char_rnn.png", "exp_char_lstm.png", "exp_char_transformer.png")
#figure(
  grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 8pt,
    row-gutter: 10pt,
    ..modelos.map(f => panel(f, 0, 477)),
    ..modelos.map(f => panel(f, 477, 1012)),
  ),
  caption: [Entrenamiento de la RNN, la LSTM y el Transformer (columnas, de izquierda a derecha). La fila superior muestra la entropía cruzada de entrenamiento y de validación, y la inferior, la norma global del gradiente antes del recorte.],
) <fig:char>

Con este presupuesto, que equivale a unos 1.2 millones de caracteres procesados (600 × 32 × 64), es decir, aproximadamente una pasada por el texto de entrenamiento, la red recurrente simple y el Transformer empatan, con 1.952 y 1.967 nats. La diferencia de 0.016 nats es menor que el ruido de la estimación, porque la validación usa solo cinco lotes, unos diez mil caracteres. La LSTM, en cambio, termina peor (2.112) y es también la que más tarda en arrancar, con 2.74 nats a las 100 iteraciones. Con 3.4 veces los parámetros de la red simple y cuatro compuertas por aprender, 600 pasos con una tasa decreciente no le alcanzan para aprovechar su memoria de largo plazo. Este resultado no contradice la teoría, puesto que la ventaja de la LSTM, que la @sec:rnn muestra en el flujo del gradiente, aparece con dependencias largas y entrenamientos prolongados, y además la LSTM aprueba la verificación numérica, lo que descarta un error de implementación. El Transformer, por su parte, sigue bajando de forma sostenida hasta el final y es el candidato a mejorar más con un entrenamiento más largo, aunque no lo afirmamos sin haber realizado esa corrida.

=== Recorte del gradiente (Ec. 26) <sec:recorte>

Para evaluar el recorte se repitió el entrenamiento de la red recurrente simple sin él, con los resultados de la @tab:recorte y la @fig:recorte.

#tabla(
  [Red recurrente simple con y sin recorte del gradiente (`results/exp_char_rnn_recorte.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [], [*Pérdida de validación*], [*‖g‖ máximo*], [*Iteraciones con ‖g‖ > 1*],
  [Con recorte (c = 1)], [1.952], [3.03], [17],
  [Sin recorte], [1.965], [2.70], [19],
) <tab:recorte>

#fig("exp_char_rnn_recorte.png", [Entropía cruzada y norma global del gradiente de la red recurrente simple con y sin recorte en _tiny Shakespeare_.], width: 85%) <fig:recorte>

El recorte llegó a actuar en 17 iteraciones, todas al comienzo, durante el calentamiento; sin embargo, el gradiente no explotó, ya que su norma máxima fue de aproximadamente 3, y las dos curvas casi coinciden. Esto se explica porque AdamW normaliza cada paso entre $sqrt(hat(v))$ y el calentamiento mantiene η pequeño al inicio, de modo que el tamaño del paso ya está acotado. En suma, la Ec. 26 indica cuándo el producto de Jacobianos puede explotar, como ocurre con ‖W_hh‖ > 1 en la @sec:rnn, pero no que explote siempre, y con Adam y calentamiento ese fenómeno no se presentó en estas corridas.
