#import "../../comun/estilo.typ": *

= Introducción <sec:intro>

== Objetivo y alcance

Las bibliotecas actuales de aprendizaje profundo entregan el gradiente de cualquier pérdida con una sola instrucción @baydin2018automatic. Esa comodidad oculta lo que este proyecto quiere entender: por qué una inicialización funciona y otra no, qué hace de verdad un optimizador adaptativo y qué ocurre dentro de la retropropagación. El avance del proyecto desarrolló esa teoría (retropropagación vectorial, inicialización, optimización, regularización y las cuatro familias de arquitecturas). Este informe documenta su implementación y su comprobación empírica.

El objetivo general se mantiene: estudiar la base teórica de las redes neuronales profundas y comprobarla con un _framework_ escrito desde cero, de modo que cada componente del código corresponda a una derivación explícita. El resultado es el paquete `dlcero`, que usa solo NumPy. SciPy aparece únicamente para la función `erfc` de GELU, con respaldo en `math.erfc`, y como referencia en una prueba.

*Convención de referencias.* Las referencias del tipo «Ec. 5», «Tabla 4», «Prop. 1», «Algoritmo 1» o «Sec. 3.7» remiten a la numeración del avance del proyecto, cuya teoría implementa este trabajo. Las secciones de este informe se citan como «@sec:diseno». Las referencias al código usan la forma `archivo:línea`.

== Qué se implementó

#tabla(
  [Componentes del framework y su correspondencia con el avance.],
  columns: (auto, 1fr, auto),
  [*Componente*], [*Contenido*], [*Avance*],
  [Núcleo], [`Parameter`, `Module`, `Sequential`, `Residual`; precisión y semilla globales], [Sec. 3.8],
  [Capas], [Densa, convolucional (im2col/col2im), MaxPool y AvgPool, RNN y LSTM (BPTT), atención multi-cabeza (con máscara causal), bloque Transformer pre-LN, BatchNorm y LayerNorm, Dropout], [Sec. 3.2–3.7],
  [Activaciones], [Sigmoide, tanh, ReLU, LeakyReLU, GELU], [Tabla 3],
  [Pérdidas], [Entropía cruzada fusionada con softmax (con suavizado de etiquetas), BCE, MSE; penalizaciones L1 y L2], [Prop. 1, Sec. 3.6],
  [Inicialización], [LeCun, Xavier, He (normal y uniforme), ortogonal], [Tabla 5],
  [Optimizadores], [SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW; recorte por norma global], [Tabla 6, Ec. 18–19],
  [Planificadores], [`StepLR`, `CosineAnnealingLR`, `WarmupCosine`], [Sec. 3.5],
  [Entrenamiento], [`fit` (Algoritmo 1), `evaluate`, parada temprana, registradores desacoplados], [Algoritmo 1],
  [Verificación], [_Gradient checking_ con diferencias centradas en float64 y tres estados], [Ec. 14],
)

La suite de pruebas tiene 110 tests: verificación numérica de cada `backward`, pruebas de componentes y pruebas de casos límite (formas, estados, modos y estabilidad numérica). Toda la suite corre en unos 2 s con `uv run pytest -q tests`.

== Hitos

El avance fijó tres hitos verificables:
- *H1*: un perceptrón multicapa con exactitud de prueba ≥ 98 % en MNIST. Se cumple con 98.39 % (@sec:h1).
- *H2*: todos los `backward` superan el _gradient checking_. Se cumple: 25 de 25 (@sec:h2 y @anexo-a).
- *H3*: resultados de los experimentos congelados. Se cumple con retraso (ver el cronograma más abajo).

*Cronograma.* El avance fijaba H1, H2 y H3 para el 1, el 18 y el 29 de noviembre. El framework completo (fases 0 a 2, con H1 y H2) se integró al repositorio del equipo el 3 de diciembre. Como cada hito depende del anterior (Sec. 4 del avance), los experimentos de la fase 3 se ejecutaron entre el 3 y el 6 de diciembre. Los de clasificación quedaron congelados el 4; los de _tiny Shakespeare_ y optimizadores, el 6, cuando también se repitieron H1 y H2. La fecha de entrega del 7 de diciembre no cambió.

*Registro de experimentos.* El avance proponía registrar los experimentos con Weights & Biases (objetivo vii, Sec. 1.3 y 3.8). En las corridas que sustentan este informe no se usó: los dos scripts que aceptan la opción (`exp_mnist_mlp.py` y `exp_cnn.py`) se ejecutaron sin `--wandb`, y su configuración lo deja anotado (`"wandb": false`). El seguimiento se hizo con archivos: cada corrida guarda su configuración y su historial completo en `results/*.json`, y todas las cifras del informe se leen de ahí. La integración con W&B está implementada como un registrador desacoplado (`WandbLogger`, `dlcero/train.py`), pero no se ejercitó, y el método que enviaría los histogramas de pesos y gradientes no lo invoca ningún script.

== Organización del informe

@sec:diseno presenta el diseño del framework, la retropropagación como producto vector–Jacobiano y la verificación numérica, con los hitos H1 y H2. @sec:init trata la inicialización, las redes recurrentes y la regularización. @sec:optim cubre los optimizadores, los planificadores, la atención, el Transformer y los modelos de lenguaje. @sec:cnn presenta la convolución, la normalización por lotes y la tabla final de resultados. @sec:limitaciones reúne las limitaciones y @sec:conclusiones, las conclusiones. Los anexos contienen la tabla completa de H2 y la bitácora de depuración.

*Datos y reproducibilidad.* MNIST y Fashion-MNIST (60,000 imágenes de entrenamiento y 10,000 de prueba; se separan 5,000 para validación con una permutación de semilla fija), CIFAR-10 (50,000 y 10,000) y _tiny Shakespeare_ (1,115,394 caracteres). Cada experimento es un script de `experiments/` que escribe su JSON en `results/` y sus figuras en `results/figures/`; `results/RESULTADOS_FINALES.md` se genera desde esos JSON. Todas las corridas se hicieron en CPU.
