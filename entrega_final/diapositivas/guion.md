# Guion de la exposición final de _dlcero_

Tres expositores, unos 13 a 14 minutos en total. El número entre corchetes es el contador de la
diapositiva (esquina inferior derecha, de 1 a 20). Cada bloque dura unos 40 segundos; leer
en voz alta toma un poco más que leer en silencio, así que conviene ensayarlo una vez con
cronómetro. Las cifras salen de `results/` y de `exposicion_dlcero.ipynb`.

| Expositor | Secciones | Diapositivas | Tiempo |
|---|---|---|---|
| 1 | Introducción, objetivos, forward, backward y verificación | portada a [5] | ~4 min |
| 2 | Convolución, redes recurrentes y atención | [6] a [12] | ~5 min |
| 3 | Experimentación y conclusiones | [13] a [20] y preguntas | ~4.5 min |

---

## Expositor 1. Introducción, objetivos y fundamentos

**Portada.**
Buenos días. Somos el grupo de _dlcero_, un framework de redes neuronales que construimos
desde cero para el curso de Inteligencia Artificial. Lo voy a presentar en tres partes con
mis compañeros.

**[1] dlcero entrena redes neuronales usando solo NumPy.**
La idea del proyecto es sencilla. No usamos PyTorch, TensorFlow ni ninguna herramienta que
calcule derivadas por nosotros. Todo está escrito con NumPy. En la figura se ve una red
pequeña aprendiendo a separar una espiral de tres brazos. En la primera época acierta el
54.7 % y en la época 150 llega al 100 %. Que entrene bien no garantiza que el código sea
correcto. Una derivada mal escrita no siempre rompe el entrenamiento, solo hace que la red
aprenda peor. Por eso todo el proyecto gira alrededor de comprobar cada derivada.

**[2] Objetivos del proyecto.**
Nos pusimos tres objetivos. Primero, implementar capas densas, convolucionales, recurrentes
y de atención sin diferenciación automática. Segundo, verificar cada gradiente comparándolo
con diferencias finitas en doble precisión. Tercero, comprobar con experimentos lo que
predice la teoría del avance. Además había una meta mínima, que un perceptrón multicapa
superara el 98 % de exactitud en MNIST.

**[3] En el forward cada capa calcula su salida y guarda una caché.**
Todas las capas siguen el mismo contrato, heredan de una clase `Module` con dos métodos,
`forward` y `backward`. En el forward cada capa recibe un lote, donde cada fila es un
ejemplo, calcula su salida y guarda en una caché lo que necesitará después. La capa lineal
guarda su entrada, la ReLU guarda qué posiciones eran positivas y la pérdida guarda la
predicción y la etiqueta. Usamos la notación por capa del informe: Z⁽ˡ⁾ es la
preactivación, A⁽ˡ⁾ = ReLU(Z⁽ˡ⁾) la activación, con A⁽⁰⁾ = X, y W⁽ˡ⁾, b⁽ˡ⁾ los pesos de
la capa l, así que Z⁽ˡ⁾ = A⁽ˡ⁻¹⁾W⁽ˡ⁾ᵀ + b⁽ˡ⁾. A cada forward le corresponde exactamente un
backward.

**[4] En el backward cada capa devuelve el gradiente de su entrada.**
El backward recorre la misma cadena en sentido contrario. Cada capa recibe el gradiente de
su salida, lo multiplica por su Jacobiano transpuesto y devuelve el gradiente de su
entrada. Llamamos δ⁽ˡ⁾ al gradiente de la pérdida respecto de Z⁽ˡ⁾. Con softmax y
entropía cruzada, δ⁽²⁾ es simplemente Ŷ menos Y, dividido entre el tamaño del lote. En la
capa lineal son dos productos de matrices: δ⁽ˡ⁾ transpuesta por A⁽ˡ⁻¹⁾ para los pesos, y
δ⁽ˡ⁾ por W⁽ˡ⁾ para la entrada. La ReLU multiplica ese gradiente por la máscara de
posiciones positivas, y así se obtiene el δ de la capa anterior. El gradiente de los pesos se acumula con `+=`, así un peso que se usa en varios
caminos recibe la suma de todos sus aportes.

**[5] Los 25 módulos pasan la verificación numérica.**
Cada backward lo comparamos con diferencias centradas, con un paso de 10⁻⁵ en doble
precisión. Verificamos 25 módulos y 83 tensores, sin ningún fallo. El margen más alto fue
0.35 en BatchNorm2d, y se aprueba por debajo de 1. Agregamos un tercer resultado,
inconcluso, para cuando el gradiente es tan pequeño que no se puede medir; sin él, un
backward que devuelve cero habría aprobado. Esta verificación encontró un error real. En la
LSTM teníamos intercambiadas las derivadas de la compuerta de entrada y del candidato, y la
red seguía entrenando. Mi compañero va a explicar ahora cómo funcionan las capas más
complejas.

---

## Expositor 2. Convolución, redes recurrentes y atención

**[6] La red convolucional reduce el tamaño y aumenta los canales.**
Antes de entrar a la implementación, esta es la red convolucional que usamos. La entrada es
una imagen de 28 × 28. Un kernel de 3 × 3, el que se ve en rojo, recorre la imagen con
stride 1, y cada posición produce un valor en el feature map siguiente. Con 16 filtros
salen 16 feature maps del mismo tamaño, porque usamos padding 1. Después de cada
convolución van BatchNorm y ReLU, y luego un max pooling de 2 × 2 con stride 2, que se queda
con el máximo de cada ventana y reduce el mapa a la mitad. Repetimos el bloque con 32
filtros y llegamos a 7 × 7 × 32. Al final hacemos flatten y pasamos por dos capas fully
connected, de 128 y de 10 neuronas. El tamaño baja mientras los canales suben.

**[7] Con im2col la convolución se vuelve un producto de matrices.**
En el código, una convolución directa necesita varios bucles anidados, y en Python eso es
muy lento. Lo que hacemos es tomar cada ventana de 3 × 3 de la imagen, es decir, cada
parche que cubre el kernel, y desenrollarla como una columna de una matriz que llamamos
X col. Con eso la convolución completa es un solo producto de matrices, el kernel por X col
más el bias, y el resultado se reordena con un reshape a la forma de la salida. Así no
recorremos ejemplos ni posiciones uno por uno. El max pooling usa el mismo im2col, pero en
vez de multiplicar toma el máximo de cada columna.

**[8] En el backward col2im suma el gradiente de las ventanas solapadas.**
En el backward, la capa recibe G, que es el gradiente de la pérdida respecto de su salida
Y, es decir, G igual a dL entre dY, con la misma forma que el producto K por X col. Con G,
el gradiente del kernel es G por X col transpuesta, el de X col es K transpuesta por G, y el
del bias es la suma de G sobre todas las posiciones. Falta devolver ese gradiente a la imagen, y de eso se encarga col2im.
Como las ventanas se solapan, un mismo píxel aparece en varias columnas. La cuadrícula lo
muestra. Con un kernel de 3 × 3 y stride 1, la esquina está en una sola ventana y el centro
en nueve, así que el centro debe recibir nueve aportes. Si col2im asignara en vez de sumar,
perderíamos gradiente.

**[9] La RNN aplica los mismos pesos en cada paso de tiempo.**
Para datos secuenciales usamos redes recurrentes. A la izquierda está la celda con su bucle,
y a la derecha la misma red desenrollada en cuatro time steps. En cada paso el hidden state
nuevo es la tangente hiperbólica de la entrada y el hidden state anterior, siempre con los
mismos pesos. Para entrenarla usamos backpropagation through time, o BPTT, que recorre la
secuencia al revés y suma el gradiente de W h de todos los pasos. El problema está en las
flechas rojas, porque en cada paso hacia atrás el gradiente vuelve a multiplicarse por W h
transpuesta, y eso produce el vanishing gradient.

**[10] La LSTM guarda su memoria en una celda que se actualiza sumando.**
La LSTM resuelve ese problema con un cell state, que es la línea roja de arriba. Hay cuatro
gates, y las cuatro reciben lo mismo, el hidden state anterior junto con la entrada, cada
una con sus propios pesos. Tres usan sigmoide, que da valores entre 0 y 1 y funciona como un
interruptor. La forget gate f decide cuánto conservar de la memoria anterior, la input gate
i decide cuánto escribir y la output gate o decide cuánto de la memoria mostrar en h t. El
candidato g usa tangente hiperbólica, entre menos 1 y 1, porque es el contenido que se
escribe. La clave es que el cell state se actualiza sumando, f por la celda anterior más i
por g. Por eso la derivada de una celda respecto de la anterior es solo f y no pasa por W h.
Si f está cerca de 1, el gradiente cruza muchos pasos casi intacto. Por eso inicializamos el
bias de la forget gate en 1.

**[11] En la atención cada posición mira hacia atrás con pesos aprendidos.**
La atención trabaja distinto. Cada posición genera una query y la compara con las keys de
todas las posiciones. En el ejemplo, la query marcada reparte su atención entre las seis
posiciones anteriores, y el grosor de cada línea es el attention weight que le da. Esos
pesos salen de una softmax y suman uno, y con ellos se promedian los values. Dividimos
entre la raíz de d k para que la softmax no se sature y siga dando gradiente. La causal
mask pone menos infinito en las posiciones futuras, así su peso es cero y el modelo no puede
ver lo que todavía no ocurre. Los pesos de la figura son ilustrativos.

**[12] El Transformer usa cuatro cabezas de atención en paralelo.**
En lugar de una sola atención, el Transformer usa multi-head attention. Nosotros usamos
cuatro heads. Cada head trabaja en un subespacio de dimensión 128 entre 4, es decir 32, y
puede aprender un patrón distinto, como mirar el token anterior o el primero. Los patrones
de la figura son ilustrativos. Las salidas se concatenan y pasan por una proyección W O. A
la derecha está el bloque completo. Primero LayerNorm, luego la atención, después otro
LayerNorm y un feed-forward de dos capas con GELU. Las residual connections en rojo dejan
pasar el gradiente sin atenuarlo. Ahora mi compañero presenta los experimentos.

---

## Expositor 3. Experimentación y conclusiones

**[13] Configuración de los modelos de imágenes.**
Empiezo por cómo entrenamos. Para MNIST usamos un perceptrón de 784 a 512, a 256 y a 10
neuronas, con ReLU, Dropout que conserva el 80 % de las neuronas e inicialización He. La
pérdida es softmax con entropía cruzada, la misma de la diapositiva del backward. Lo
entrenamos con AdamW, tasa de aprendizaje de 10⁻³, lotes de 128 y 15 épocas. Tiene 535,818
parámetros. La red convolucional es la que vimos antes, con dos bloques de 16 y 32 canales, y
usa la misma pérdida que el perceptrón. Usamos AdamW con tasa de 2 por 10⁻³ y planificador coseno. Entrenamos 3 épocas en MNIST, 5
en Fashion-MNIST y 10 en CIFAR-10, este último con 20,000 imágenes y aumento de datos.

**[14] La CNN supera al perceptrón con el 39 % de sus parámetros.**
El perceptrón llegó a 98.39 % en MNIST, por encima de la meta del 98 %. La red
convolucional llegó a 98.89 % con solo el 39 % de los parámetros y tres épocas. El error
baja de 1.61 % a 1.11 %, un 31 % menos. En Fashion-MNIST llegó a 91.20 %. En las matrices de
confusión, la diagonal son los aciertos y el rojo marca los errores, que en la red
convolucional son menos. La comparación no está del todo controlada, porque también cambian otros
hiperparámetros, pero coincide con lo que predice la teoría sobre la conectividad local y
los pesos compartidos.

**[15] Configuración de los modelos secuenciales.**
Para secuencias hicimos dos experimentos. El primero es una serie de tiempo sintética con
dos ondas y ruido. Cada modelo ve una ventana de 30 valores y predice el siguiente.
Comparamos una RNN, una LSTM y un Transformer de un bloque con 4 cabezas, que tienen 2,177,
8,417 y 12,865 parámetros respectivamente. Como aquí se predice un número, la pérdida es el
error cuadrático medio. El segundo es un modelo de lenguaje por
caracteres sobre _tiny Shakespeare_, con dos capas de dimensión 128 y 600 iteraciones. Ahí
volvemos a la entropía cruzada de las imágenes, pero promediada sobre cada carácter
predicho, porque en cada posición el modelo clasifica el carácter siguiente. En
los dos usamos AdamW y recortamos la norma del gradiente en 1.

**[16] A 59 pasos la RNN casi no recibe gradiente y la LSTM conserva el 4 %.**
Antes de entrenar medimos cuánto gradiente llega a cada paso. En la RNN la caída es
geométrica, como predice la teoría. Con norma 0.5 en W h, a 59 pasos llega solo 10⁻²⁰ de la
señal, prácticamente nada. Con norma 3 pasa lo contrario y la señal crece. La LSTM con sesgo
de olvido igual a 1 conserva el 4 % a 59 pasos. Su camino aditivo hace justo lo que
esperábamos.

**[17] En un pronóstico de 150 pasos la RNN se desvía de la serie.**
Aquí cada modelo recibe 30 valores reales y después se alimenta de sus propias predicciones
durante 150 pasos, así que los errores se acumulan. La RNN, en azul, pierde la forma de la
serie, con un error cuadrático medio de 0.830. La LSTM baja a 0.177 y el Transformer a
0.037, siguiendo la serie casi todo el tramo. En este problema la memoria de la LSTM y la
atención sí marcan la diferencia.

**[18] En tiny Shakespeare los tres modelos quedan cerca tras 600 iteraciones.**
En el modelo de lenguaje el resultado fue distinto. La RNN terminó con 2.82 bits por
carácter, el Transformer con 2.84 y la LSTM con 3.05. La diferencia entre la RNN y el
Transformer es menor que el ruido de la validación. La LSTM quedó atrás porque 600
iteraciones no le alcanzan para aprovechar su memoria. Lo reportamos tal como salió.

**[19] Otros resultados también coinciden con la teoría.**
Tres resultados más, muy rápido. Al apilar 50 capas, solo la inicialización He, con χ igual
a 1, mantiene estable la varianza de las activaciones. Con el mismo λ, Adam con L2 llega a
94.73 % y AdamW a 97.69 %, porque en Adam la penalización L2 se divide entre la varianza
estimada y pierde su efecto. Y con solo 2,000 ejemplos de MNIST, el aumento de datos junto
con la regularización bajó la brecha entre entrenamiento y prueba de 6.95 a 2.05 puntos.

**[20] Conclusiones.**
Para cerrar. Implementamos 25 módulos usando solo NumPy y todos pasan la verificación
numérica. Esa verificación encontró un error en la LSTM que el entrenamiento no dejaba ver.
Los experimentos reproducen el desvanecimiento del gradiente en la RNN, la diferencia entre
L2 y AdamW y la ventaja de la convolución. También hubo cosas que no observamos. En el
entrenamiento real no apareció la explosión del gradiente, y en _tiny Shakespeare_ la LSTM no
superó a la RNN en 600 iteraciones.

**¿Preguntas?**
Muchas gracias. Quedamos atentos a sus preguntas.

---

## Preguntas probables

- **¿Por qué el sesgo de las claves sale inconcluso en la verificación?** Porque la softmax no
  cambia si se suma una constante a toda una fila, así que ese sesgo no afecta a la pérdida y
  su gradiente es exactamente cero. Una prueba aparte confirma que es menor que 10⁻¹².
- **¿Por qué la comparación CNN y perceptrón no es justa?** Cambian también la tasa de
  aprendizaje, el tamaño del lote, el planificador y el Dropout. Lo presentamos como
  ilustración, no como experimento controlado.
- **¿De dónde salen las cifras del pronóstico?** Del cuaderno `exposicion_dlcero.ipynb`, con
  semilla fija. El resto sale de los JSON en `results/`.
- **¿Los pesos de la atención y de las cabezas son reales?** No, las figuras de las
  diapositivas [11] y [12] son ilustrativas y lo indican en la esquina.
