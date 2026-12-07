#import "../../comun/estilo.typ": *

= Introducción <sec:intro>

== Objetivo y alcance

Las bibliotecas actuales de aprendizaje profundo calculan el gradiente de cualquier función de pérdida con una sola instrucción @baydin2018automatic. Esa comodidad, sin embargo, oculta justamente lo que este proyecto se propuso entender, es decir, por qué una inicialización funciona y otra no, qué hace en realidad un optimizador adaptativo y qué ocurre dentro de la retropropagación. En el avance del proyecto desarrollamos la teoría correspondiente, que abarca la retropropagación vectorial, la inicialización, la optimización, la regularización y las cuatro familias de arquitecturas, y en este informe documentamos su implementación y su comprobación empírica.

El objetivo general se mantiene sin cambios respecto al avance, pues consiste en estudiar la base teórica de las redes neuronales profundas y comprobarla con un framework escrito desde cero, de modo que cada componente del código corresponda a una derivación explícita. El resultado es el paquete `dlcero`, que depende únicamente de NumPy. La única excepción es la función `erfc` de SciPy, que se usa en la activación GELU y cuenta con un respaldo en la biblioteca estándar de Python.

A lo largo del informe, las referencias del tipo «Ec. 5», «Tabla 4», «Prop. 1», «Algoritmo 1» o «Sec. 3.7» remiten a la numeración del avance, cuya teoría implementa este trabajo, mientras que las secciones del presente documento se citan por su número (por ejemplo, la @sec:diseno). Cuando conviene señalar el código, se indica el archivo y, en ocasiones, la línea.

== Componentes implementados

El framework cubre todos los componentes estudiados en el avance, que se agrupan a continuación según su función.

=== Núcleo y entrenamiento

El núcleo del paquete, descrito en la Sec. 3.8 del avance, lo forman las clases `Parameter`, `Module`, `Sequential` y `Residual`, junto con una precisión numérica y una semilla globales. Sobre él se apoya la función `fit`, que implementa el Algoritmo 1 y se complementa con la evaluación de modelos, la parada temprana y un conjunto de registradores desacoplados del bucle de entrenamiento.

=== Capas y activaciones

En cuanto a las capas, el framework incluye la capa densa, la convolucional basada en im2col y col2im, el agrupamiento máximo y promedio, las redes recurrentes RNN y LSTM con retropropagación en el tiempo, la atención multi-cabeza con máscara causal, el bloque Transformer con normalización previa, BatchNorm, LayerNorm y Dropout, es decir, todo lo tratado en las secciones 3.2 a 3.7 del avance. Las activaciones disponibles son las de la Tabla 3, a saber, la sigmoide, tanh, ReLU, LeakyReLU y GELU.

=== Pérdidas, inicialización y optimización

Las pérdidas implementadas son la entropía cruzada fusionada con la softmax, que admite suavizado de etiquetas (Prop. 1), la entropía cruzada binaria y el error cuadrático medio, a las que se suman las penalizaciones L1 y L2 (Sec. 3.6). Para inicializar los pesos se dispone de los esquemas de LeCun, Xavier y He, en sus versiones normal y uniforme, y de la inicialización ortogonal (Tabla 5). La optimización, por último, comprende SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam y AdamW (Tabla 6, Ec. 18 y 19), el recorte del gradiente por norma global y los planificadores de paso fijo, coseno y calentamiento seguido de coseno (Sec. 3.5).

=== Verificación y pruebas

La corrección de cada propagación hacia atrás se comprueba mediante diferencias centradas en float64 con tres estados de resultado, una adaptación de la Ec. 14 que se detalla en la @sec:diseno. Esta verificación forma parte de una suite de 110 pruebas automáticas, que la combina con pruebas de componentes y de casos límite y que se ejecuta completa en unos dos segundos.

== Hitos y cronograma

El avance fijó tres hitos verificables. El primero (H1) exigía que un perceptrón multicapa alcanzara al menos 98 % de exactitud de prueba en MNIST, y se cumplió con 98.39 % (@sec:h1). El segundo (H2) exigía que todas las propagaciones hacia atrás superaran la verificación numérica, lo que ocurrió en los 25 casos evaluados (@sec:h2 y @anexo-a). El tercero (H3) consistía en congelar los resultados de los experimentos, y se cumplió con retraso.

En efecto, el avance programaba H1, H2 y H3 para el 1, el 18 y el 29 de noviembre, respectivamente, pero el framework completo, que incluía las fases 0 a 2, se integró al repositorio del equipo recién el 3 de diciembre. Como cada hito depende del anterior (Sec. 4 del avance), los experimentos de la fase 3 se ejecutaron entre el 3 y el 6 de diciembre. Los de clasificación quedaron congelados el día 4, y los de _tiny Shakespeare_ y optimizadores el día 6, fecha en que también se repitieron H1 y H2. La fecha de entrega del 7 de diciembre, por su parte, no cambió.

== Registro de los experimentos

El avance proponía registrar los experimentos con Weights & Biases (objetivo vii y Sec. 1.3 y 3.8), pero esa herramienta no se usó en las corridas que sustentan este informe. Los dos scripts que admiten la opción, `exp_mnist_mlp.py` y `exp_cnn.py`, se ejecutaron sin ella, como consta en su configuración guardada (`"wandb": false`). El seguimiento se hizo, en cambio, mediante archivos, ya que cada corrida guarda su configuración y su historial completo en `results/*.json`, y todas las cifras de este informe se leen de esos archivos. La integración con W&B está implementada como un registrador desacoplado (`WandbLogger`), aunque no se ejercitó y ningún script invoca el método que enviaría los histogramas de pesos y gradientes.

== Datos y organización del informe

Los experimentos usan cuatro conjuntos de datos. MNIST y Fashion-MNIST contienen 60,000 imágenes de entrenamiento y 10,000 de prueba, de las cuales se separan 5,000 para validación mediante una permutación de semilla fija; CIFAR-10 contiene 50,000 imágenes de entrenamiento y 10,000 de prueba; y _tiny Shakespeare_ es un texto de 1,115,394 caracteres. Cada experimento corresponde a un script de `experiments/` que escribe sus resultados en `results/` y sus figuras en `results/figures/`, y todas las corridas se realizaron en CPU.

El resto del informe se organiza como sigue. La @sec:diseno describe el diseño del framework, la retropropagación como producto vector–Jacobiano y el procedimiento de verificación, junto con los hitos H1 y H2. La @sec:init trata la inicialización de los pesos, las redes recurrentes y la regularización, y la @sec:optim, los optimizadores, la atención, el bloque Transformer y los modelos de lenguaje. La @sec:cnn presenta la convolución, la normalización por lotes y la tabla final de resultados. Por último, la @sec:limitaciones reúne las limitaciones del trabajo y la @sec:conclusiones expone las conclusiones, mientras que los anexos contienen la tabla completa de H2 y la bitácora de depuración.
