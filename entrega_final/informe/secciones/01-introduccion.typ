#import "../../comun/estilo.typ": *

= Introducción <sec:intro>

== Objetivo y alcance

Las bibliotecas actuales de aprendizaje profundo calculan el gradiente de cualquier función de pérdida con una sola instrucción @baydin2018automatic. Esa comodidad, sin embargo, oculta justamente lo que este proyecto se propuso entender, es decir, por qué una inicialización funciona y otra no, qué hace en realidad un optimizador adaptativo y qué ocurre dentro de la retropropagación. En el avance del proyecto desarrollamos la teoría correspondiente, que abarca la retropropagación vectorial, la inicialización, la optimización, la regularización y las cuatro familias de arquitecturas, y en este informe documentamos su implementación y su comprobación empírica.

El objetivo general se mantiene sin cambios respecto al avance, pues consiste en estudiar la base teórica de las redes neuronales profundas y comprobarla con un framework escrito desde cero, de modo que cada componente del código corresponda a una derivación explícita. El resultado es el paquete `dlcero`, que depende únicamente de NumPy. La única excepción es la función `erfc` de SciPy, que se usa en la activación GELU y cuenta con un respaldo en la biblioteca estándar de Python.

A lo largo del informe, las referencias del tipo «Ec. 5», «Tabla 4», «Prop. 1», «Algoritmo 1» o «Sec. 3.7» remiten a la numeración del avance, cuya teoría implementa este trabajo, mientras que las secciones del presente documento se citan por su número (por ejemplo, la @sec:diseno). Cuando conviene señalar el código, se indica el archivo y, en ocasiones, la línea.

== Componentes implementados

La @tab:componentes resume el contenido del framework y la parte del avance que implementa cada componente. Además de las capas y los algoritmos de entrenamiento, el paquete incluye una suite de 110 pruebas automáticas que combina la verificación numérica de cada propagación hacia atrás con pruebas de componentes y de casos límite, y que se ejecuta completa en unos dos segundos.

#tabla(
  [Componentes del framework y su correspondencia con el avance.],
  columns: (auto, 1fr, auto),
  [*Componente*], [*Contenido*], [*Avance*],
      [Núcleo], [`Parameter`, `Module`, `Sequential` y `Residual`, con precisión y semilla globales], [Sec. 3.8],
      [Capas], [Densa, convolucional (im2col y col2im), agrupamiento máximo y promedio, RNN y LSTM con BPTT, atención multi-cabeza con máscara causal, bloque Transformer pre-LN, BatchNorm, LayerNorm y Dropout], [Sec. 3.2 a 3.7],
      [Activaciones], [Sigmoide, tanh, ReLU, LeakyReLU y GELU], [Tabla 3],
      [Pérdidas], [Entropía cruzada fusionada con softmax (con suavizado de etiquetas), BCE y MSE, más las penalizaciones L1 y L2], [Prop. 1, Sec. 3.6],
      [Inicialización], [LeCun, Xavier y He (en versión normal y uniforme) y ortogonal], [Tabla 5],
      [Optimizadores], [SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam y AdamW, con recorte por norma global], [Tabla 6, Ec. 18 y 19],
      [Planificadores], [`StepLR`, `CosineAnnealingLR` y `WarmupCosine`], [Sec. 3.5],
      [Entrenamiento], [`fit`, `evaluate`, parada temprana y registradores desacoplados], [Algoritmo 1],
      [Verificación], [Diferencias centradas en float64 con tres estados de resultado], [Ec. 14],
) <tab:componentes>

== Hitos y cronograma

El avance fijó tres hitos verificables. El primero (H1) exigía que un perceptrón multicapa alcanzara al menos 98 % de exactitud de prueba en MNIST, y se cumplió con 98.39 % (@sec:h1). El segundo (H2) exigía que todas las propagaciones hacia atrás superaran la verificación numérica, lo que ocurrió en los 25 casos evaluados (@sec:h2 y @anexo-a). El tercero (H3) consistía en congelar los resultados de los experimentos, y se cumplió con retraso.

En efecto, el avance programaba H1, H2 y H3 para el 1, el 18 y el 29 de noviembre, respectivamente, pero el framework completo, que incluía las fases 0 a 2, se integró al repositorio del equipo recién el 3 de diciembre. Como cada hito depende del anterior (Sec. 4 del avance), los experimentos de la fase 3 se ejecutaron entre el 3 y el 6 de diciembre. Los de clasificación quedaron congelados el día 4, y los de _tiny Shakespeare_ y optimizadores el día 6, fecha en que también se repitieron H1 y H2. La fecha de entrega del 7 de diciembre, por su parte, no cambió.

== Registro de los experimentos

El avance proponía registrar los experimentos con Weights & Biases (objetivo vii y Sec. 1.3 y 3.8), pero esa herramienta no se usó en las corridas que sustentan este informe. Los dos scripts que admiten la opción, `exp_mnist_mlp.py` y `exp_cnn.py`, se ejecutaron sin ella, como consta en su configuración guardada (`"wandb": false`). El seguimiento se hizo, en cambio, mediante archivos, ya que cada corrida guarda su configuración y su historial completo en `results/*.json`, y todas las cifras de este informe se leen de esos archivos. La integración con W&B está implementada como un registrador desacoplado (`WandbLogger`), aunque no se ejercitó y ningún script invoca el método que enviaría los histogramas de pesos y gradientes.

== Datos y organización del informe

Los experimentos usan cuatro conjuntos de datos. MNIST y Fashion-MNIST contienen 60,000 imágenes de entrenamiento y 10,000 de prueba, de las cuales se separan 5,000 para validación mediante una permutación de semilla fija; CIFAR-10 contiene 50,000 imágenes de entrenamiento y 10,000 de prueba; y _tiny Shakespeare_ es un texto de 1,115,394 caracteres. Cada experimento corresponde a un script de `experiments/` que escribe sus resultados en `results/` y sus figuras en `results/figures/`, y todas las corridas se realizaron en CPU.

El resto del informe se organiza como sigue. La @sec:diseno describe el diseño del framework, la retropropagación como producto vector–Jacobiano y el procedimiento de verificación, junto con los hitos H1 y H2. La @sec:init trata la inicialización de los pesos, las redes recurrentes y la regularización, y la @sec:optim, los optimizadores, la atención, el bloque Transformer y los modelos de lenguaje. La @sec:cnn presenta la convolución, la normalización por lotes y la tabla final de resultados. Por último, la @sec:limitaciones reúne las limitaciones del trabajo y la @sec:conclusiones expone las conclusiones, mientras que los anexos contienen la tabla completa de H2 y la bitácora de depuración.
