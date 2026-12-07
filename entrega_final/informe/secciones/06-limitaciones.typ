= Limitaciones y desviaciones respecto al avance <sec:limitaciones>

*Estadística y reproducibilidad.*
- *Una sola semilla por configuración.* No se informan barras de error ni intervalos de confianza entre semillas.
- *H1 no es reproducible bit a bit.* Con la misma semilla 0, una corrida anterior (commit `f167d17`) dio 98.45 % y la del 06/12 dio 98.39 %, la cifra que se informa. La causa no se investigó; las CNN, en cambio, salieron idénticas al repetirlas en la misma máquina, lo que es compatible con que las dos corridas de H1 se hicieran en máquinas distintas.
- *Validaciones pequeñas.* La pérdida de validación de los modelos de lenguaje se estima con 5 lotes, así que diferencias menores a ≈ 0.05 nats no son concluyentes. La validación de la CNN usa 2,000 imágenes, con una resolución de 0.05 puntos.
- *Métricas de entrenamiento en línea.* `train_loss` y `train_acc` se miden con _dropout_ (y aumento) activos y con los parámetros cambiando, así que las «brechas» de H1 y de la CNN comparan el entrenamiento en línea con la validación en modo evaluación. En el experimento de regularización, en cambio, la exactitud de entrenamiento se mide en modo evaluación.

*Escala y cómputo.*
- *Solo CPU y NumPy.* Tiempo medio por época de la CNN en un AMD Ryzen 7 5700X (campos `history[i]["time_s"]` y `maquina.cpu`): 71.9 s en MNIST, 70.6 s en Fashion-MNIST y 46.8 s en CIFAR-10 (20,000 imágenes). im2col copia cada píxel hasta 9 veces y guarda esa copia para el backward; no hay núcleos fusionados ni GPU, y quedan bucles de Python en im2col/col2im y en el aumento de datos. Los tiempos dependen de la máquina y de su carga.
- *Escala reducida en CIFAR-10.* 20,000 de las 45,000 imágenes de entrenamiento, 10 épocas y un modelo de ancho 16. El 65.87 % no es comparable con resultados publicados con el conjunto completo y redes profundas.
- *Presupuestos cortos.* Los modelos de lenguaje se entrenaron 600 iteraciones y los optimizadores en MNIST, 5 épocas: comparan la velocidad inicial, no el resultado final. El orden RNN, Transformer, LSTM puede cambiar con entrenamientos más largos.
- *Comparaciones no controladas.* Entre la CNN y el MLP cambian la arquitectura y también los hiperparámetros.

*Desviaciones respecto al avance.*
- *Criterio de H2.* El avance fija r < 10⁻⁷. El código aplica 10⁻⁷ relativo más una tolerancia absoluta de redondeo, con tres estados y el paso efectivo en lugar de 2h. Con la Ec. 14 pura, tres módulos de normalización superan 10⁻⁷, aunque su margen es menor que 1.
- *Alcance del verificador.* Cada módulo se verifica en una entrada pequeña, con semilla fija y a lo sumo 200 elementos por tensor. Los elementos con gradiente exactamente 0 (ReLU con z < 0, _dropout_, MaxPool) son inconclusos por construcción.
- *Centrado de logits.* La Ec. 2 solo prescribe el LSE estable; el centrado completo es una extensión que surgió de la bitácora (caso 7).
- *Algoritmo 1.* La Ec. 13 incluye λ∂Ω/∂W en el gradiente de la capa densa; el código lo suma en `fit` y no en `Linear.backward`, lo que es equivalente y respeta `decay=False`. Además, `zero_grad()` está al inicio de cada iteración (la l. 14 lo pone al final) y el planificador avanza por iteración, no por época.
- *Weights & Biases.* No se usó en las corridas finales (@sec:intro); el seguimiento se hizo con los JSON de `results/`.
- *Cronograma.* El hito H3 se cumplió entre el 4 y el 6 de diciembre en lugar del 29 de noviembre (@sec:intro).
- *Dependencias.* `dlcero` usa solo NumPy, salvo `scipy.special.erfc` en GELU, con respaldo en `math.erfc`.
