= Conclusiones <sec:conclusiones>

+ *Se construyó el framework propuesto y cada `backward` está verificado.* `dlcero` implementa con NumPy las capas, pérdidas, optimizadores y regularizadores del avance. Los 25 casos de H2 aprueban el _gradient checking_ con margen máximo 0.35 y ningún fallo, y los controles negativos muestran que el verificador detecta errores de hasta 0.1 %. H1 se cumple: el MLP alcanza 98.39 % en MNIST.

+ *La verificación numérica es imprescindible, y también tiene límites.* El _gradient checking_ encontró un error real (las derivadas de dos compuertas de la LSTM, intercambiadas) que no impedía entrenar. A la vez, el propio verificador tuvo que corregirse: sin el estado «inconcluso», un `backward` nulo llegó a aprobar. Los errores de estado, formas, modos y estabilidad numérica los encontraron pruebas de casos límite, no el _gradient checking_ (bitácora, casos 6–20).

+ *Predicciones de la teoría que se confirmaron:*
  - *Inicialización (Ec. 17).* Solo χ = 1 conserva la varianza: con He se mantiene en ≈ 2 durante 50 capas; con $cal(N)(0, 1)$ llega a 10¹²⁰ y con Xavier, a 10⁻¹⁵, porque supone una activación lineal. La teoría acierta el orden de magnitud en todos los casos.
  - *Gradiente en el tiempo (Ec. 26–27).* En la RNN la señal decae de forma geométrica con la distancia (10⁻²⁰ a 59 pasos con ‖W_hh‖ = 0.5) o explota (10⁸ con ‖W_hh‖ = 3). La LSTM con sesgo de olvido 1 conserva el 4 % de la señal.
  - *Optimizadores.* Momentum acelera en un problema mal condicionado (44 pasos frente a 110 de SGD). RMSProp sin planificador oscila y converge con coseno. El primer paso de Adam es η·sign(g).
  - *L2 frente a weight decay (Ec. 18–19).* Con el mismo λ = 10⁻², Adam + L2 pierde 3 puntos (94.73 %) y AdamW no pierde nada (97.69 %).
  - *Regularización.* Con 2,000 ejemplos, el aumento de datos es lo que más reduce la brecha, y la combinación con _dropout_ y L2 la lleva de 6.95 a 2.05 puntos.
  - *Convolución.* Con el 39 % de los parámetros del MLP, la CNN reduce los errores de prueba un 31 % en MNIST (98.89 %) y un 16 % en Fashion-MNIST (91.20 %).

+ *Lo que no se observó, y por qué:*
  - *La explosión del gradiente en el entrenamiento real.* El recorte actuó en 17 iteraciones al inicio, pero con AdamW y calentamiento la norma del gradiente nunca pasó de ≈ 3, y la RNN con y sin recorte terminó casi igual (1.952 frente a 1.965). La Ec. 26 indica cuándo _puede_ explotar, no que explote siempre.
  - *La ventaja de la LSTM sobre la RNN en _tiny Shakespeare_.* Con 600 iteraciones, la LSTM quedó atrás (2.112 frente a 1.952 de la RNN y 1.967 del Transformer). Su ventaja teórica aparece con dependencias largas y entrenamientos más largos que el presupuesto usado.
  - *BatchNorm como regularizador.* Con 2,000 ejemplos dio la mayor brecha; su función principal es estabilizar el entrenamiento.

+ *Trabajo futuro.* Entrenar los modelos de lenguaje con más iteraciones y varias semillas, para separar la RNN del Transformer; usar el conjunto completo de CIFAR-10 con una red más ancha; repetir H1 en una máquina fija para aislar la falta de reproducibilidad; y conectar el registro de histogramas de W&B que ya está implementado.
