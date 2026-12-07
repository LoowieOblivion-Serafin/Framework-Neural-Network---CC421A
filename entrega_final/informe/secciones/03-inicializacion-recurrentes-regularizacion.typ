#import "../../comun/estilo.typ": *

= Inicialización, redes recurrentes y regularización <sec:init>

== Inicialización de pesos (Sec. 3.4, Ec. 15–17, Tabla 5)

*La varianza debe conservarse.* Por el Teorema 2 del avance, hacia adelante $"Var"[z^((l))] = n_(l-1) "Var"[W^((l))] EE[(a^((l-1)))^2]$ (Ec. 15), y hacia atrás aparece el fan-out $n_l$ junto con $EE[sigma'^2]$ (Ec. 16). Se propaga el segundo momento $EE[a^2]$ y no $"Var"[a]$, porque la salida de ReLU tiene media positiva (Lema 1). Con ReLU, $EE[a^2] = 1/2 "Var"[z]$ y $EE[sigma'^2] = 1/2$.

*Tres esquemas, una condición.* Exigir que el factor de propagación valga 1 da los esquemas de la Tabla 5, implementados en `dlcero/init.py` en versión normal y uniforme:
- LeCun: Var[W] = 1/n_in, para activaciones lineales o tanh;
- He: Var[W] = 2/n_in, para ReLU @he2015delving;
- Xavier: Var[W] = 2/(n_in + n_out), la media armónica de las condiciones hacia adelante y hacia atrás @glorot2010understanding.

La inicialización ortogonal (`init.orthogonal`) deja todos los valores singulares iguales a la ganancia. Se usa para W_hh en las redes recurrentes.

*Solo sobrevive χ = 1.* Al componer L capas, la Ec. 17 da $"Var"[z^((L))] = "Var"[z^((1))] chi^(L-1)$ con $chi = n "Var"[W] c_sigma$. La varianza crece o decrece de forma geométrica salvo que χ = 1. El experimento `experiments/exp_varianza.py` lo mide con una red ReLU de 50 capas de ancho 512, 512 ejemplos gaussianos y float64. La varianza hacia atrás se propaga con los `backward` del propio framework.

#tabla(
  [Varianza de la preactivación en la capa 50 según la inicialización (red ReLU, ancho 512; `results/exp_varianza.json`).],
  columns: (auto, auto, auto, auto, 1fr),
  align: (left, right, right, right, left),
  [*Inicialización*], [*χ*], [*Medida, capa 50*], [*Teoría, capa 50*], [*Lectura*],
  [$cal(N)(0, 1)$], [256], [3.8·10¹²⁰], [5.2·10¹²⁰], [explota],
  [$cal(N)(0, 0.01^2)$], [0.0256], [1.3·10⁻⁷⁹], [5.2·10⁻⁸⁰], [se desvanece],
  [Xavier], [0.5], [2.3·10⁻¹⁵], [1.8·10⁻¹⁵], [se desvanece (supone activación lineal, no ReLU)],
  [He], [1], [2.3], [2.0], [*estable*],
)

#fig("fig3_varianza_profundidad.png", [Propagación de la varianza con la profundidad para cuatro inicializaciones (Ec. 17).], width: 85%)

La teoría acierta el orden de magnitud en un rango de unos 200 órdenes de magnitud: el cociente entre lo medido y lo predicho en la capa 50 está entre 0.73 y 2.5 en los cuatro esquemas. Hacia atrás pasa lo mismo: con $cal(N)(0, 1)$ la varianza del gradiente en la capa 1 es ≈ 4.3·10¹¹⁷. Xavier se apaga con ReLU porque supone $c_sigma = 1$, mientras que ReLU tiene $c_sigma = 1/2$: χ = 1/2 y la varianza cae como $2^(-L)$. He duplica la varianza para compensarlo. Por eso el MLP de H1 usa He en las capas ocultas.

== Redes recurrentes y BPTT (Sec. 3.7.2, Ec. 25–27) <sec:rnn>

*BPTT* es la retropropagación sobre la red desplegada en el tiempo. Como los pesos se comparten entre pasos, los gradientes de W_xh, W_hh y b se *suman* sobre todos los pasos t (Ec. 25). `RNN` y `LSTM` (`dlcero/nn/recurrent.py`) recorren la secuencia hacia atrás y acumulan esas contribuciones.

*La RNN multiplica.* La Ec. 26 da $norm(partial bold(h)_t \/ partial bold(h)_k) <= (gamma norm(W_(h h)))^(t-k)$: es un producto de Jacobianos, así que la señal del gradiente explota o se desvanece de forma geométrica con la distancia t − k @pascanu2013difficulty. El recorte del gradiente arregla la explosión, pero no el desvanecimiento.

*La LSTM suma.* Con $bold(c)_t = bold(f)_t dot.o bold(c)_(t-1) + bold(i)_t dot.o bold(g)_t$ (Ec. 27), la derivada a lo largo de la celda es $partial bold(c)_t \/ partial bold(c)_(t-1) = bold(f)_t$, sin un producto por W_hh @hochreiter1997long. Si f ≈ 1, el gradiente pasa casi intacto. Por eso el sesgo de la compuerta de olvido se inicializa en 1 (`forget_bias=1.0`).

El experimento `experiments/exp_bptt_gradiente.py` mide esta predicción con el `backward` del framework, sin datos. Con una pérdida que depende solo del último estado, $L = chevron.l bold(h)_T, G chevron.r$, registra ‖∂L/∂x_t‖ en cada paso (T = 60, lote 32, 16 entradas y 64 unidades). En la RNN, W_hh es la ganancia multiplicada por una matriz ortogonal, así que todos sus valores singulares valen esa ganancia.

#tabla(
  [Señal del gradiente que llega a una entrada situada a d pasos del final, relativa a la del último paso (`results/exp_bptt_gradiente.json`).],
  columns: 4,
  align: (left, right, right, right),
  [*Modelo*], [*d = 10*], [*d = 30*], [*d = 59*],
  [RNN, ‖W_hh‖ = 0.5], [3.7·10⁻⁴], [5.6·10⁻¹¹], [6.4·10⁻²¹],
  [RNN, ‖W_hh‖ = 0.9], [7.8·10⁻²], [4.2·10⁻⁴], [2.5·10⁻⁷],
  [RNN, ‖W_hh‖ = 1.0], [0.17], [4.3·10⁻³], [2.8·10⁻⁵],
  [RNN, ‖W_hh‖ = 1.5], [1.4], [2.4], [9.3],
  [RNN, ‖W_hh‖ = 3.0], [17.6], [5.7·10³], [1.1·10⁸],
  [LSTM, sesgo de olvido −2], [1.6·10⁻⁵], [1.9·10⁻¹⁴], [2.6·10⁻²⁷],
  [LSTM, sesgo de olvido 0], [2.3·10⁻²], [4.0·10⁻⁵], [5.8·10⁻⁹],
  [LSTM, sesgo de olvido +1], [0.34], [0.12], [0.040],
  [LSTM, sesgo de olvido +3], [0.39], [0.84], [20.4],
)

#fig("exp_bptt_gradiente.png", [Norma del gradiente que llega a cada paso en función de la distancia al final, para la RNN (según ‖W_hh‖) y la LSTM (según el sesgo de olvido).], width: 95%)

*Lectura.* La caída es geométrica, como predice la Ec. 26. Con ‖W_hh‖ = 0.5, a 59 pasos llega una fracción de 10⁻²⁰ de la señal; con ‖W_hh‖ = 3 la señal se multiplica por 10⁸ y explota. Aun con ‖W_hh‖ = 1 la tanh atenúa (γ < 1) y llega solo 2.8·10⁻⁵. La LSTM con sesgo de olvido +1 conserva el 4 % de la señal a 59 pasos, tres órdenes de magnitud más que la mejor RNN que no explota. El sesgo de olvido controla el camino aditivo: con −2 la LSTM se desvanece más rápido que cualquier RNN estable, y con +3 la señal crece. En la @sec:recorte se compara la RNN entrenada con y sin recorte.

=== El error de la LSTM que encontró el _gradient checking_ <sec:lstm>

En la primera versión del `backward` de la LSTM se escribió `di = dc*i` y `dg = dc*g`. Lo correcto, por la Ec. 27, es ∂c/∂i = *g* y ∂c/∂g = *i*. El _gradient checking_ dio un error relativo ≈ 1.9 en W, b y la entrada, incluso con un solo paso temporal (T = 1). Para aislarlo se usó una sola unidad y un paso, y se comparó ∂h/∂b compuerta por compuerta:

#tabla(
  [Aislamiento del error de la LSTM: ∂h/∂b por compuerta con una unidad, un paso y G = 1 (bitácora, caso 1).],
  columns: 4,
  align: (center, right, right, left),
  [*Compuerta*], [*Analítico*], [*Numérico*], [*Resultado*],
  [f], [0.0000], [0.0000], [coincide (c₋₁ = 0)],
  [i], [0.0303], [−0.0446], [no coincide],
  [g], [−0.1163], [0.0790], [no coincide],
  [o], [−0.0536], [−0.0536], [coincide],
)

El valor 0.0303 = dc·*i*·i(1 − i) confirmó que se multiplicaba por la compuerta equivocada. La corrección es `df, di, dg = dc * c_prev, dc * g, dc * i` (`dlcero/nn/recurrent.py:123`). Después de corregirla, la LSTM aprueba H2 con margen 0.08. *La lección:* con el error la red igual entrenaba. Sin la verificación habría quedado una LSTM degradada en silencio.

== Regularización (Sec. 3.6, Ec. 21–22, Prop. 2) <sec:regularizacion>

Técnicas implementadas:
- *L2* equivale a una estimación MAP con prior gaussiano (Prop. 2); *L1*, a un prior de Laplace, que empuja pesos a 0. Ambas excluyen los parámetros con `decay=False`.
- *Dropout invertido* (Ec. 21): se divide entre p_keep al entrenar, así que $EE[tilde(a)] = a$ y en evaluación es la identidad @srivastava2014dropout.
- *Suavizado de etiquetas*: la Prop. 1 sigue valiendo, con gradiente $hat(bold(y)) - tilde(bold(y))$.
- *Parada temprana*: guarda el mejor modelo en validación y para tras P épocas sin mejora.
- *Weight decay desacoplado* (AdamW, Ec. 19) @loshchilov2019decoupled, *BatchNorm* (Ec. 22) @ioffe2015batch y *aumento de datos*.

*Experimento* (`experiments/exp_regularizacion.py`). Para forzar el sobreajuste se entrena un MLP 784–512–512–10 con solo N = 2,000 ejemplos de MNIST durante 60 épocas (Adam, η = 10⁻³, lote 64, semilla 0). La *brecha* es la exactitud de entrenamiento (en modo evaluación) menos la de prueba. El aumento de datos de este experimento son desplazamientos aleatorios de ±2 píxeles, que preservan la etiqueta.

#tabla(
  [Efecto de cada técnica de regularización con N = 2,000 ejemplos de MNIST (`results/exp_regularizacion.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Técnica*], [*Exactitud entren.*], [*Exactitud de prueba*], [*Brecha*],
  [Sin regularización], [100.00 %], [93.05 %], [6.95],
  [L2 (λ = 10⁻³)], [100.00 %], [93.16 %], [6.84],
  [L1 (λ = 10⁻⁵)], [100.00 %], [94.05 %], [5.95],
  [Dropout (p_keep = 0.5)], [100.00 %], [93.82 %], [6.18],
  [Suavizado de etiquetas (α = 0.1)], [100.00 %], [94.76 %], [5.24],
  [Parada temprana (P = 5; paró en la época 18)], [100.00 %], [93.05 %], [6.95],
  [AdamW (λ = 5·10⁻²)], [100.00 %], [93.13 %], [6.87],
  [BatchNorm], [99.80 %], [91.82 %], [7.98],
  [Aumento de datos], [99.65 %], [96.01 %], [3.64],
  [*Dropout + L2 + aumento*], [98.40 %], [*96.35 %*], [*2.05*],
)

#fig("exp_regularizacion.png", [Exactitud de validación por época de cada variante de regularización (N = 2,000).], width: 85%)

*Interpretación.*
- *Con pocos datos, lo que más ayuda es el aumento de datos*: sube la exactitud de prueba en 3 puntos y reduce la brecha a la mitad. Es la única técnica que añade información (variantes de la imagen que conservan la etiqueta); las demás solo restringen el modelo.
- *La combinación* de _dropout_, L2 y aumento reduce la brecha de 6.95 a 2.05 puntos, menos de un tercio, y da la mejor exactitud de prueba (96.35 %).
- Las penalizaciones solas tienen un efecto pequeño con estos λ: todas las variantes sin aumento siguen memorizando el conjunto de entrenamiento (100 %).
- *BatchNorm por sí solo no regulariza* con 2,000 ejemplos: da la mayor brecha (7.98). Con lotes de 64, la media y la varianza del lote son ruidosas; su función principal es estabilizar y acelerar el entrenamiento.
- *La parada temprana* llegó a la misma exactitud de prueba que el modelo sin regularizar. La validación se estanca desde la época 13 (92.46 %) y el modelo restaurado es el de esa época. El beneficio fue de cómputo: 18 épocas en lugar de 60.
