#import "../../comun/estilo.typ": *

= Inicialización, redes recurrentes y regularización <sec:init>

== Inicialización de pesos (Sec. 3.4, Ec. 15 a 17, Tabla 5)

Según el Teorema 2 del avance, la varianza de la preactivación de una capa satisface $"Var"[z^((l))] = n_(l-1) "Var"[W^((l))] EE[(a^((l-1)))^2]$ en el paso hacia adelante (Ec. 15), mientras que en el paso hacia atrás intervienen el número de salidas $n_l$ y el segundo momento de la derivada de la activación (Ec. 16). Conviene notar que lo que se propaga es el segundo momento $EE[a^2]$ y no la varianza de la activación, porque la salida de ReLU tiene media positiva (Lema 1). En el caso de ReLU se cumple que $EE[a^2] = 1/2 "Var"[z]$ y que $EE[sigma'^2] = 1/2$.

Exigir que el factor de propagación valga 1 conduce a los esquemas de la Tabla 5, que `dlcero/init.py` implementa en versión normal y uniforme. El esquema de LeCun, con Var[W] = 1/n_in, corresponde a activaciones lineales o tanh; el de He, con Var[W] = 2/n_in, compensa el factor 1/2 de ReLU @he2015delving; y el de Xavier, con Var[W] = 2/(n_in + n_out), toma la media armónica de las condiciones hacia adelante y hacia atrás @glorot2010understanding. A ellos se suma la inicialización ortogonal, que deja todos los valores singulares iguales a una ganancia dada y que se usa para la matriz recurrente W_hh.

Al componer L capas, la Ec. 17 predice que $"Var"[z^((L))] = "Var"[z^((1))] chi^(L-1)$, con $chi = n "Var"[W] c_sigma$, de modo que la varianza crece o decrece de forma geométrica salvo que χ valga exactamente 1. Para comprobarlo, el experimento `exp_varianza.py` propaga 512 ejemplos gaussianos por una red ReLU de 50 capas de ancho 512, en float64, y mide la varianza en cada capa en ambos sentidos, usando para el paso hacia atrás las propias funciones `backward` del framework. La @tab:varianza y la @fig:varianza resumen los resultados.

#tabla(
  [Varianza de la preactivación en la capa 50 según la inicialización, en una red ReLU de ancho 512 (`results/exp_varianza.json`).],
  columns: (auto, auto, auto, auto, 1fr),
  align: (left, right, right, right, left),
  [*Inicialización*], [*χ*], [*Medida*], [*Teórica*], [*Comportamiento*],
  [$cal(N)(0, 1)$], [256], [3.8·10¹²⁰], [5.2·10¹²⁰], [explota],
  [$cal(N)(0, 0.01^2)$], [0.0256], [1.3·10⁻⁷⁹], [5.2·10⁻⁸⁰], [se desvanece],
  [Xavier], [0.5], [2.3·10⁻¹⁵], [1.8·10⁻¹⁵], [se desvanece],
  [He], [1], [2.3], [2.0], [estable],
) <tab:varianza>

#fig("fig3_varianza_profundidad.png", [Propagación de la varianza a lo largo de 50 capas para cuatro inicializaciones (Ec. 17).], width: 85%) <fig:varianza>

La teoría acierta el orden de magnitud en un rango de unos 200 órdenes, ya que el cociente entre la varianza medida y la predicha en la capa 50 se mantiene entre 0.73 y 2.5 en los cuatro esquemas. Lo mismo ocurre hacia atrás, donde la inicialización $cal(N)(0, 1)$ lleva la varianza del gradiente en la primera capa a unos 4.3·10¹¹⁷. El caso de Xavier resulta especialmente ilustrativo, porque este esquema supone una activación lineal con $c_sigma = 1$, mientras que ReLU tiene $c_sigma = 1/2$; en consecuencia, χ vale 1/2 y la varianza cae como $2^(-L)$. La inicialización de He duplica la varianza precisamente para compensar ese factor, y por esa razón el perceptrón de H1 la usa en sus capas ocultas.

== Redes recurrentes y retropropagación en el tiempo (Sec. 3.7.2, Ec. 25 a 27) <sec:rnn>

La retropropagación a través del tiempo (BPTT) consiste en aplicar la retropropagación a la red desplegada sobre la secuencia. Dado que los pesos se comparten entre los pasos, sus gradientes se suman sobre todos ellos (Ec. 25), y así lo hacen las clases `RNN` y `LSTM`, que recorren la secuencia en sentido inverso acumulando esas contribuciones.

En una red recurrente simple, la Ec. 26 acota la sensibilidad del estado mediante $norm(partial bold(h)_t \/ partial bold(h)_k) <= (gamma norm(W_(h h)))^(t-k)$. Al tratarse de un producto de Jacobianos, la señal del gradiente explota o se desvanece de forma geométrica con la distancia temporal @pascanu2013difficulty, y aunque el recorte del gradiente remedia la explosión, no resuelve el desvanecimiento. La LSTM, en cambio, actualiza su celda de forma aditiva, $bold(c)_t = bold(f)_t dot.o bold(c)_(t-1) + bold(i)_t dot.o bold(g)_t$ (Ec. 27), de modo que la derivada a lo largo de la celda es $partial bold(c)_t \/ partial bold(c)_(t-1) = bold(f)_t$ y no involucra a W_hh @hochreiter1997long. Si la compuerta de olvido se mantiene cerca de 1, el gradiente atraviesa la celda casi intacto, y por eso su sesgo se inicializa en 1.

El experimento `exp_bptt_gradiente.py` contrasta ambas predicciones sin necesidad de datos. Para ello define una pérdida que depende solo del último estado, $L = chevron.l bold(h)_T, G chevron.r$, y registra con el `backward` del framework la norma del gradiente que llega a la entrada de cada paso, en secuencias de 60 pasos con lotes de 32, 16 entradas y 64 unidades. En la red recurrente simple, W_hh se construye como una matriz ortogonal multiplicada por una ganancia, de modo que todos sus valores singulares son iguales a esa ganancia. Los resultados aparecen en la @tab:bptt y la @fig:bptt.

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
) <tab:bptt>

#fig("exp_bptt_gradiente.png", [Norma del gradiente que llega a cada paso en función de la distancia al final, para la red recurrente simple según ‖W_hh‖ y para la LSTM según el sesgo de olvido.], width: 95%) <fig:bptt>

La caída es geométrica, tal como predice la Ec. 26. Con ‖W_hh‖ = 0.5, a 59 pasos del final llega una fracción de apenas 10⁻²⁰ de la señal, mientras que con ‖W_hh‖ = 3 la señal se multiplica por 10⁸ y explota. Incluso con ‖W_hh‖ = 1 la tanh atenúa, puesto que su derivada es menor que 1, y solo llega una fracción de 2.8·10⁻⁵. La LSTM con sesgo de olvido igual a 1, por el contrario, conserva el 4 % de la señal a 59 pasos, tres órdenes de magnitud más que la mejor red recurrente simple que no explota. El experimento muestra también que ese sesgo gobierna el camino aditivo, ya que con un valor de −2 la LSTM se desvanece más rápido que cualquier red simple estable, y con +3 la señal llega a crecer. La @sec:recorte retoma la cuestión de la explosión al comparar el entrenamiento de la red recurrente con y sin recorte del gradiente.

=== El error de la LSTM detectado por la verificación numérica <sec:lstm>

La primera versión de la propagación hacia atrás de la LSTM contenía las instrucciones `di = dc*i` y `dg = dc*g`, cuando, por la Ec. 27, la derivada de la celda respecto de la compuerta de entrada es g y la derivada respecto del candidato es i. La verificación numérica arrojó un error relativo cercano a 1.9 en los pesos, el sesgo y la entrada, incluso con un único paso temporal. Para aislar el problema se redujo la red a una sola unidad y un solo paso, y se comparó, compuerta por compuerta, el gradiente respecto del sesgo, con el resultado de la @tab:lstm.

#tabla(
  [Gradiente respecto del sesgo de cada compuerta, con una unidad, un paso y G = 1 (bitácora, caso 1).],
  columns: 4,
  align: (center, right, right, left),
  [*Compuerta*], [*Analítico*], [*Numérico*], [*Resultado*],
  [f], [0.0000], [0.0000], [coincide, porque c₋₁ = 0],
  [i], [0.0303], [−0.0446], [no coincide],
  [g], [−0.1163], [0.0790], [no coincide],
  [o], [−0.0536], [−0.0536], [coincide],
) <tab:lstm>

Que la compuerta de salida coincidiera mientras las de entrada y candidato fallaban apuntó directamente a las dos líneas intercambiadas, y el valor analítico 0.0303, igual a dc·i·i(1 − i), confirmó que se multiplicaba por la compuerta equivocada. Tras la corrección, la LSTM aprueba la verificación con un margen de 0.08. Lo más relevante del episodio es que, con el error, la red seguía entrenando, de modo que sin la verificación habría quedado una LSTM degradada sin que nadie lo advirtiera.

== Regularización (Sec. 3.6, Ec. 21 y 22, Prop. 2) <sec:regularizacion>

El framework implementa las técnicas de regularización estudiadas en el avance. La penalización L2 equivale a una estimación de máxima probabilidad a posteriori con una distribución previa gaussiana (Prop. 2), mientras que L1 corresponde a una previa de Laplace y tiende a anular pesos. El _dropout_ invertido divide entre la probabilidad de conservación durante el entrenamiento, de modo que la esperanza de cada activación no cambia y en evaluación la capa se comporta como la identidad (Ec. 21) @srivastava2014dropout. El suavizado de etiquetas conserva la forma del gradiente de la Prop. 1, que pasa a ser $hat(bold(y)) - tilde(bold(y))$, y la parada temprana guarda el mejor modelo según la validación y detiene el entrenamiento tras un número dado de épocas sin mejora. Completan el conjunto el decaimiento desacoplado de AdamW (Ec. 19) @loshchilov2019decoupled, la normalización por lotes (Ec. 22) @ioffe2015batch y el aumento de datos.

Para comparar estas técnicas, el experimento `exp_regularizacion.py` provoca deliberadamente el sobreajuste entrenando un perceptrón con capas de 784, 512, 512 y 10 unidades sobre solo 2,000 ejemplos de MNIST durante 60 épocas, con Adam (η = 10⁻³), lotes de 64 y semilla 0. Definimos la brecha como la diferencia entre la exactitud de entrenamiento, medida en modo de evaluación, y la exactitud de prueba. En este experimento, el aumento de datos consiste en desplazamientos aleatorios de hasta dos píxeles, que preservan la etiqueta. La @tab:regularizacion y la @fig:regularizacion recogen los resultados.

#tabla(
  [Efecto de cada técnica de regularización con 2,000 ejemplos de MNIST (`results/exp_regularizacion.json`). La brecha se expresa en puntos porcentuales.],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Técnica*], [*Exactitud entren.*], [*Exactitud de prueba*], [*Brecha*],
  [Sin regularización], [100.00 %], [93.05 %], [6.95],
  [L2 (λ = 10⁻³)], [100.00 %], [93.16 %], [6.84],
  [L1 (λ = 10⁻⁵)], [100.00 %], [94.05 %], [5.95],
  [_Dropout_ (conservación 0.5)], [100.00 %], [93.82 %], [6.18],
  [Suavizado de etiquetas (α = 0.1)], [100.00 %], [94.76 %], [5.24],
  [Parada temprana (paciencia 5, detenida en la época 18)], [100.00 %], [93.05 %], [6.95],
  [AdamW (λ = 5·10⁻²)], [100.00 %], [93.13 %], [6.87],
  [BatchNorm], [99.80 %], [91.82 %], [7.98],
  [Aumento de datos], [99.65 %], [96.01 %], [3.64],
  [_Dropout_, L2 y aumento combinados], [98.40 %], [*96.35 %*], [*2.05*],
) <tab:regularizacion>

#fig("exp_regularizacion.png", [Exactitud de prueba y brecha de generalización de cada variante de regularización, con 2,000 ejemplos.], width: 85%) <fig:regularizacion>

Con tan pocos datos, la técnica más eficaz es el aumento de datos, que eleva la exactitud de prueba en tres puntos y reduce la brecha a la mitad. La razón es que se trata de la única técnica que aporta información nueva, en forma de variantes de cada imagen que conservan su etiqueta, mientras que las demás se limitan a restringir el modelo. Al combinarlo con _dropout_ y L2, la brecha baja de 6.95 a 2.05 puntos, menos de un tercio del valor original, y se obtiene la mejor exactitud de prueba, de 96.35 %.

Las penalizaciones aisladas, en cambio, tienen un efecto modesto con los valores de λ empleados, y todas las variantes sin aumento siguen memorizando por completo el conjunto de entrenamiento. La normalización por lotes por sí sola tampoco regulariza en este escenario y produce, de hecho, la mayor brecha (7.98 puntos), lo cual es coherente con que, en lotes de 64 ejemplos, la media y la varianza del lote resultan ruidosas y su función principal sea estabilizar y acelerar el entrenamiento. Por último, la parada temprana alcanza la misma exactitud de prueba que el modelo sin regularizar, ya que la validación se estanca desde la época 13, con 92.46 %, y el modelo restaurado es el de esa época; su beneficio fue, por tanto, de cómputo, pues requirió 18 épocas en lugar de 60.
