#import "../../comun/estilo.typ": *

= Diseño del framework, retropropagación y verificación <sec:diseno>

En `dlcero` no existe un grafo de operaciones ni una cinta que registre el cálculo, como ocurre en las bibliotecas con diferenciación automática. En su lugar, cada módulo implementa un método `forward`, que calcula la salida y guarda en una caché lo que necesitará después, y un método `backward`, que calcula el producto vector–Jacobiano derivado a mano. Sobre esa idea se construyen el núcleo, formado por las clases `Parameter` y `Module`, y el contenedor `Sequential`.

== Diseño (Sec. 3.8)

=== El contrato de los módulos

Todo módulo cumple un contrato sencillo, resumido en la @tab:contrato. El método `forward` guarda una sola caché, y por eso a cada llamada de `forward` le corresponde exactamente una de `backward`, en orden inverso. El método `backward`, por su parte, devuelve el gradiente respecto de la entrada y acumula, mediante una suma, el gradiente de cada parámetro. Esa acumulación implementa la regla del fan-out de la Ec. 5, según la cual una variable que alimenta a varios nodos recibe la suma de sus gradientes; como contrapartida, `fit` debe poner los gradientes a cero al inicio de cada iteración, porque de lo contrario se sumarían los de varios lotes sin que se produjera ningún error visible.

#tabla(
  [Reglas del contrato de `Module`.],
  columns: (1.2fr, 1.4fr),
  [*Regla*], [*Motivo*],
  [`forward(x)` guarda una caché y a cada `forward` le corresponde un `backward`, en orden inverso], [la propagación hacia atrás necesita las activaciones, preactivaciones o máscaras del paso hacia adelante],
  [`backward(grad)` devuelve dL/dx y acumula en `Parameter.grad`], [fan-out (Ec. 5), pues los gradientes de una variable con varios hijos se suman],
  [cada fila es un ejemplo y el eje 0 es el lote], [la capa densa calcula Z = A Wᵀ + b, con W de forma (n_out, n_in)],
  [los pesos compartidos se modelan con dos instancias que comparten un `Parameter`], [un segundo `forward` sobre la misma instancia sobrescribiría la caché],
) <tab:contrato>

Los submódulos y parámetros se descubren por introspección de los atributos de cada objeto, sin un registro explícito, de modo que `parameters()`, `train()`, `eval()`, `zero_grad()` y `state_dict()` comparten el mismo recorrido. La consecuencia práctica es que una capa guardada dentro de un diccionario queda invisible para todos ellos. El estado que no se entrena, como la media y la varianza acumuladas de BatchNorm, se declara aparte, de manera que el guardado, la carga y la verificación numérica lo tratan correctamente. Asimismo, los sesgos, las incrustaciones y los parámetros γ y β de la normalización se marcan como exentos de decaimiento, y tanto las penalizaciones L1 y L2 como el decaimiento de los optimizadores respetan esa marca. Por último, el tipo numérico y la semilla son globales, lo que permite entrenar en float32, verificar en float64 y reproducir con un único generador la inicialización, las máscaras de _dropout_ y el barajado de los datos.

=== Las pérdidas

Las pérdidas no son módulos, porque constituyen la raíz del grafo y no reciben gradiente desde arriba. Su método `forward(logits, y)` devuelve un escalar, y su método `backward()`, que no recibe argumentos, devuelve el gradiente respecto de los logits, de modo que `fit` las conecta con el modelo mediante `model.backward(loss_fn.backward())`. El factor 1/m del promedio sobre el lote se aplica una sola vez, en la pérdida, y por esa razón la capa densa no divide entre m. Además, la predicción y el objetivo deben tener exactamente la misma forma, pues el _broadcasting_ silencioso producía gradientes erróneos sin ningún aviso (bitácora, caso 6).

== Retropropagación como producto vector–Jacobiano (Ec. 5)

Para una función $bold(y) = f(bold(x))$, el paso hacia atrás calcula $nabla_bold(x) cal(L) = J_f^T nabla_bold(y) cal(L)$ sin formar nunca el Jacobiano $J_f$, ya que cada módulo implementa únicamente esa multiplicación a partir de su caché. El contenedor `Sequential` recorre las capas en orden inverso, lo que corresponde al registro lineal del modo inverso descrito en la Sec. 3.8, mientras que `Residual` implementa $bold(y) = bold(x) + F(bold(x))$ con $nabla_bold(x) cal(L) = bold(g) + J_F^T bold(g)$ (Ec. 30). El atajo residual es, en el fondo, un fan-out de la entrada hacia dos caminos, y por eso sus gradientes se suman.

=== Capa densa (Ec. 12 y 13, Tabla 4)

Con la convención de una fila por ejemplo y $Delta = partial L \/ partial Z$ de forma (m, n_out), los gradientes de la capa densa son los de la @tab:densa. El sesgo se repite sobre todas las filas en el paso hacia adelante, de modo que su gradiente es la suma de Δ sobre el eje del lote. El otro factor de la Ec. 12, $Delta^((l-1)) = (Delta^((l)) W^((l))) dot.o sigma'(Z^((l-1)))$, se reparte entre dos módulos, puesto que la capa densa devuelve ΔW y es la activación anterior la que multiplica por σ′.

#tabla(
  [Gradientes de la capa densa con la convención de una fila por ejemplo.],
  columns: 4,
  [*Cantidad*], [*Fórmula*], [*Código*], [*Forma*],
  [∂L/∂W], [$Delta^T A$], [`dz2.T @ x2`], [(n_out, n_in)],
  [∂L/∂b], [$Delta^T bold(1)$], [`dz2.sum(axis=0)`], [(n_out,)],
  [∂L/∂A], [$Delta W$], [`dz @ self.W.data`], [(m, n_in)],
) <tab:densa>

=== Activaciones (Tabla 3)

Las derivadas de las activaciones son las de la Tabla 3, aunque se escribieron de forma que no se anulen por redondeo (bitácora, casos 10 y 19). Por ejemplo, la expresión directa 1 − tanh²(z) vale exactamente 0 en float64 para z = 20, mientras que la forma equivalente 4q/(1 + q)², con q = e^(−2|z|), da el valor correcto de 1.7·10⁻¹⁷. La @tab:activaciones recoge las formas estables que usa el código.

#tabla(
  [Derivadas de las activaciones en forma numéricamente estable.],
  columns: (auto, auto, 1fr),
  [*Activación*], [*Derivada en el código*], [*Problema que evita*],
  [Sigmoide], [$sigma' = q \/ (1+q)^2$, con $q = e^(-|z|)$], [σ(1 − σ) da 0 en z = 40],
  [tanh], [$tanh' = 4q \/ (1+q)^2$, con $q = e^(-2|z|)$], [1 − tanh² z da 0 en z = 20],
  [ReLU], [$bb(1)[z > 0]$, con `np.maximum` en el paso hacia adelante], [−∞·0 = NaN],
  [GELU], [$Phi(z) + z phi(z)$, con $Phi(z) = 1/2 "erfc"(-z \/ sqrt(2))$], [la cancelación de 1 + erf(·) en la cola negativa],
) <tab:activaciones>

=== Softmax y entropía cruzada fusionadas (Prop. 1)

Con $hat(bold(y)) = "softmax"(bold(z))$ y $ell = -bold(y)^T bold(z) + "LSE"(bold(z))$ (Ec. 2), la Prop. 1 establece que $nabla_bold(z) ell = hat(bold(y)) - bold(y)$. El resultado se mantiene con suavizado de etiquetas, ya que $tilde(bold(y)) = (1 - alpha) bold(y) + alpha \/ C$ sigue sumando 1. Por eso `CrossEntropyLoss` devuelve directamente $(hat(bold(y)) - tilde(bold(y))) \/ m$, una operación de costo O(mC) que evita el Jacobiano de C × C de la softmax. La fusión tiene, además, una ventaja numérica, porque la pérdida se calcula siempre desde los logits y nunca evalúa log(softmax(z)), que vale −∞ cuando la softmax se redondea a cero.

La Ec. 2 evalúa el LSE en su forma estable, restando el máximo dentro de la exponencial, pero eso no impide la cancelación en la diferencia LSE(z) − ỹᵀz. Por ese motivo el código centra los logits antes de cualquier cálculo, lo que no altera la pérdida porque Σỹ = 1. La necesidad de este paso se descubrió con logits iguales a [10¹⁶, 10¹⁶], para los cuales la versión sin centrar devolvía 0 en lugar de ln 2, dado que el espaciado de float64 en 10¹⁶ es 2 y la suma 10¹⁶ + ln 2 se redondea a 10¹⁶ (bitácora, caso 7). Con el centrado, la pérdida vale 0.6931, es decir, ln 2.

=== El bucle de entrenamiento

La función `fit` sigue paso a paso el Algoritmo 1 del avance, como muestra la @tab:alg1. Dos detalles merecen mención. Por un lado, `evaluate` restaura el modo en que se encontraba el modelo antes de evaluarlo (bitácora, caso 16); por otro, cuando los logits tienen forma (m, T, C), divide entre el número de etiquetas y no entre m (caso 15).

#tabla(
  [Correspondencia entre el Algoritmo 1 del avance y la función `fit`.],
  columns: (auto, 1fr),
  [*Algoritmo 1*], [*Implementación en `fit`*],
  [l. 3, barajar y partir en mini-lotes], [el `DataLoader` baraja con el generador global],
  [l. 5 a 7, paso hacia adelante con caché], [`logits = model.forward(xb)`],
  [l. 8, pérdida más λΩ], [`loss_fn.forward` más las penalizaciones L1 y L2],
  [l. 9 a 12, paso hacia atrás más λ∇Ω], [`model.backward(loss_fn.backward())`, y las penalizaciones suman λ∇Ω a cada gradiente],
  [l. 13, recorte si ‖g‖ > c], [`clip_grad_norm`],
  [l. 14, `step()` y `zero_grad()`], [`optimizer.step()`, con `zero_grad()` al inicio de la iteración],
  [l. 15, validación, planificador y parada temprana], [`evaluate`, `scheduler.step()` y `EarlyStopping`],
) <tab:alg1>

== Verificación numérica del gradiente (Ec. 14)

Una propagación hacia atrás escrita a mano puede estar equivocada y, aun así, permitir que la red entrene, por lo que su corrección debe medirse. Para ello, `dlcero/utils/gradcheck.py` compara cada gradiente analítico g con una aproximación numérica ĝ.

=== Procedimiento

Para verificar un módulo aislado se define la pérdida de prueba $L = sum f(X) dot.o G$, con G aleatorio y fijo, de modo que ∂L/∂f = G y la llamada `backward(G)` debe devolver exactamente el producto vector–Jacobiano. Se revisan hasta 200 elementos por tensor, o todos si hay menos, incluida la entrada, y existen variantes del mismo procedimiento para las pérdidas y para modelos completos.

La aproximación numérica usa diferencias centradas con h = 10⁻⁵,
$ hat(g)_j = (L(theta + h bold(e)_j) - L(theta - h bold(e)_j)) / ((theta_j + h) - (theta_j - h)), $
cuyo error de truncamiento es de orden h², ya que los términos pares del desarrollo de Taylor se cancelan. El denominador es el paso efectivamente representado en coma flotante y no 2h, lo que evita un error sistemático cuando θⱼ es grande. Todo el cálculo se hace en float64, porque el error de redondeo de la diferencia es del orden de 2εM/h, y con el ε de float32 (1.2·10⁻⁷) ese ruido supera en varios órdenes al umbral de 10⁻⁷; de hecho, con parámetros en float32 se medían errores relativos de 1.4·10⁻³ (bitácora, caso 14). Por la misma razón, el verificador rechaza cualquier otro tipo numérico y, durante la verificación, congela las máscaras de _dropout_ y restaura el estado de BatchNorm antes de cada evaluación de L.

=== Tres estados de resultado

La Ec. 14 del avance mide el error relativo r = |g − ĝ| / max(|g|, |ĝ|, 10⁻⁸). Cuando el gradiente es diminuto, sin embargo, esa expresión divide ruido de redondeo entre un piso muy pequeño y puede señalar como fallo un gradiente correcto. Por esa razón, el verificador suma a la tolerancia relativa de 10⁻⁷ una tolerancia absoluta de redondeo, atol = 2ε·max(M, 1)/h, donde M = Σ|f(X)·G| para un módulo y M = |L| para una pérdida, y clasifica cada elemento en uno de los tres estados de la @tab:estados. Un tensor falla si alguno de sus elementos falla, es inconcluso si ninguno es concluyente y aprueba en los demás casos. La tabla de H2 añade, además, el margen, definido como el cociente entre el error observado y la tolerancia admitida; un margen menor que 1 significa que el módulo aprueba, y su valor indica cuánta holgura le queda.

#tabla(
  [Clasificación de cada elemento en la verificación numérica.],
  columns: (auto, 1.2fr, 1fr),
  [*Estado*], [*Condición*], [*Interpretación*],
  [Inconcluso], [max(|g|, |ĝ|) < atol, o bien θⱼ + h = θⱼ − h], [el gradiente está por debajo de la resolución numérica],
  [Falla], [|g − ĝ| > 10⁻⁷·max(|g|, |ĝ|) + atol], [el backward no coincide con la derivada del forward],
  [Correcto], [en los demás casos], [coincide dentro de la resolución],
) <tab:estados>

El tercer estado no fue un refinamiento estético, sino la corrección de un fallo del propio verificador. En una prueba con f(x) = x + 10¹² y un backward erróneo que devolvía cero, la primera versión informaba un error de 0.0 y aprobaba (bitácora, caso 12). Lo que ocurría es que el espaciado de float64 en 10¹² es de aproximadamente 1.2·10⁻⁴, mayor que h, de modo que f(x + h) y f(x − h) se redondean al mismo valor y la diferencia centrada no puede ver el error. Contar como exactas las diferencias bajo atol convertía esa ceguera en una aprobación; con el estado inconcluso, en cambio, el caso deja de aprobar, mientras que su contraparte resoluble, un backward que devuelve 0.999·g, se detecta como fallo. Algo parecido sucedió con la definición de M, pues con M = |L| un módulo correcto llegó a fallar, ya que L tiene cancelaciones y |L| subestima el redondeo; con la masa Σ|f·G|, la razón máxima entre el ruido y la tolerancia fue de 0.24 en 40 semillas (caso 13).

=== Controles negativos

Un verificador que siempre aprueba no demuestra nada, de modo que las pruebas incluyen dos errores plantados a propósito. En el primero, una tanh cuya derivada omite el cuadrado, el verificador detecta errores mayores que 10⁻³ en la entrada. En el segundo, una capa lineal cuyo gradiente de entrada está multiplicado por 0.999, lo que equivale a un error de solo 0.1 %, el verificador señala la entrada defectuosa y, al mismo tiempo, deja pasar el gradiente de W, que es correcto.

=== Alcance de la verificación

La verificación detectó el único error de una propagación hacia atrás que apareció en el proyecto, en la LSTM, donde las derivadas de dos compuertas estaban intercambiadas; el caso se analiza en la @sec:lstm. No obstante, la verificación numérica solo comprueba que `backward` es la derivada de `forward` con entradas normales, y no que `forward` calcule la función correcta. Tampoco detecta errores de estado, de formas, de modos de entrenamiento y evaluación ni de estabilidad numérica con valores extremos. Para cubrir esos casos existen las pruebas de casos límite, que encontraron quince de los veinte casos de la bitácora, y las comparaciones con implementaciones de referencia, como la convolución escrita con bucles anidados.

== Resultados de los hitos H1 y H2

=== Verificación de todos los módulos (hito H2) <sec:h2>

Los 25 casos verificados, que comprenden 21 módulos o composiciones, 3 pérdidas y una red convolucional completa con su pérdida, aprueban la verificación, con 83 tensores revisados y ningún fallo (`results/gradcheck.md`; la tabla completa está en el @anexo-a). Los únicos tres tensores inconclusos corresponden al sesgo de la proyección de claves en la atención, cuyo gradiente es exactamente cero por una propiedad de la softmax que se explica en la @sec:atencion.

El margen más alto es 0.35, en BatchNorm2d, seguido de 0.28 en LayerNorm, 0.19 en BatchNorm1d durante el entrenamiento y 0.18 en el bloque Transformer, mientras que todos los demás casos quedan en 0.10 o menos; la LSTM corregida, por ejemplo, tiene un margen de 0.08. Si se aplicara la Ec. 14 sin la tolerancia de redondeo, 22 de los 25 casos seguirían por debajo de 10⁻⁷. Los tres restantes son módulos de normalización con algún elemento de gradiente diminuto, donde domina el redondeo, de modo que su error relativo puro alcanza valores entre 1.5·10⁻⁴ y 2.6·10⁻³ aunque su margen sea menor que 1 y el mayor error absoluto de toda la tabla sea de apenas 1.6·10⁻⁹. Por último, ReLU, Dropout y MaxPool2d tienen elementos individuales bajo la resolución numérica, que corresponden a posiciones cuyo gradiente es exactamente cero, como las unidades ReLU con preactivación negativa o las posiciones de una ventana que no son el máximo.

=== Perceptrón multicapa en MNIST (hito H1) <sec:h1>

Para el hito H1 se entrenó un perceptrón multicapa con capas de 784, 512, 256 y 10 unidades (535,818 parámetros), inicialización He en las capas ocultas y Xavier en la de salida, ReLU y _dropout_ con probabilidad de conservación 0.8 tras cada capa oculta. El entrenamiento usó entropía cruzada fusionada, AdamW con η = 10⁻³ y decaimiento desacoplado de 10⁻⁴, lotes de 128 ejemplos, 15 épocas, un planificador con una época de calentamiento seguida de un coseno hasta cero, parada temprana con paciencia de 5 épocas y semilla 0. Los datos se dividieron en 55,000 imágenes de entrenamiento, 5,000 de validación y 10,000 de prueba.

El modelo alcanzó una exactitud de prueba de 98.39 %, con una pérdida de prueba de 0.0588, de modo que H1 se cumple con 0.39 puntos de holgura (`results/h1_mnist_mlp.json`). La mejor exactitud de validación, de 98.18 %, se obtuvo en la época 12, y el modelo evaluado en prueba es precisamente el de esa época, restaurado por la parada temprana, por lo que el conjunto de prueba no intervino en su elección. La @tab:h1 y la @fig:h1 muestran la evolución del entrenamiento.

#tabla(
  [Evolución de H1 por época. Las métricas de entrenamiento se miden en línea, con _dropout_ activo.],
  columns: 6,
  align: (center, right, right, right, right, right),
  [*Época*], [*Pérdida entren.*], [*Exactitud entren.*], [*Pérdida val.*], [*Exactitud val.*], [*η al final*],
  [1], [0.6415], [80.35 %], [0.1670], [95.16 %], [1.00·10⁻³],
  [2], [0.1484], [95.52 %], [0.1152], [96.34 %], [9.87·10⁻⁴],
  [3], [0.0955], [97.04 %], [0.0804], [97.44 %], [9.50·10⁻⁴],
  [5], [0.0543], [98.27 %], [0.0713], [97.66 %], [8.12·10⁻⁴],
  [8], [0.0249], [99.19 %], [0.0709], [98.06 %], [5.00·10⁻⁴],
  [12], [0.0091], [99.74 %], [0.0674], [98.18 %], [1.09·10⁻⁴],
  [15], [0.0063], [99.85 %], [0.0683], [98.18 %], [0],
) <tab:h1>

#fig("h1_mnist_mlp_curvas.png", [Hito H1. Pérdida y exactitud por época del perceptrón multicapa en MNIST, en entrenamiento y validación.], width: 85%) <fig:h1>

Este resultado no pretende ser el mejor perceptrón posible, sino la comprobación mínima de que el sistema completo funciona, pues recorre la capa densa, ReLU, el _dropout_, la pérdida fusionada, AdamW, el planificador, `fit` y el cargador de datos. Las curvas revelan, además, un sobreajuste moderado. La exactitud de entrenamiento llega a 99.85 % mientras que la de validación se estabiliza en 98.18 %, y desde la quinta época la pérdida de validación oscila entre 0.0661 y 0.0749 aunque la de entrenamiento siga bajando hasta 0.0063. Ni el _dropout_ ni el decaimiento eliminan esa brecha, cuestión que se estudia en la @sec:regularizacion. Con la misma configuración y semilla, el perceptrón obtiene 89.58 % en Fashion-MNIST (`results/h1_fashion_mlp.json`), cifra que sirve de referencia para la red convolucional de la @sec:cnn.
