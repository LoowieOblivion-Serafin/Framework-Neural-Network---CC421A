// Diapositivas de la exposición final (20 min + 5 de preguntas). Compilar desde entrega_final/:
//   typst compile --root .. diapositivas/diapositivas.typ diapositivas/diapositivas.pdf
// Toda cifra sale de results/ (ver informe). Orden: Amir 0–5, Álvaro 5–10, Aarón 10–15, Jarem 15–20.
#import "@preview/touying:0.6.1": *
#import themes.metropolis: *
#import "../comun/meta.typ": autores, curso, profesor

#let granate = rgb("#8c1d18")
#let gris = rgb("#2b3035")

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  footer: self => self.info.institution,
  header-right: none,
  config-info(
    title: [_dlcero_: redes neuronales desde cero, con cada gradiente verificado],
    subtitle: [Informe final del proyecto · #curso (CC421A)],
    author: autores.map(a => a.name).join(" · "),
    date: [7 de diciembre del 2026],
    institution: [UNI · Facultad de Ciencias · Escuela de Ciencias de la Computación],
    logo: image("../comun/fc_logo.png", height: 1.1em),
  ),
  config-colors(
    primary: granate,
    primary-light: rgb("#e2c9c7"),
    secondary: gris,
    neutral-lightest: rgb("#fbfbfb"),
    neutral-dark: gris,
    neutral-darkest: gris,
  ),
)

#set text(font: ("Noto Sans", "Liberation Sans"), size: 20pt, lang: "es")
#show math.equation: set text(font: "New Computer Modern Math")
#show raw: set text(font: "DejaVu Sans Mono", size: 0.85em)

// Tabla compacta de tres filetes.
#let tab(columns: 2, align: left, size: 16pt, ..celdas) = {
  let n = if type(columns) == int { columns } else { columns.len() }
  let c = celdas.pos()
  set text(size: size)
  table(
    columns: columns,
    align: align,
    stroke: none,
    inset: (x: 7pt, y: 4.5pt),
    table.hline(stroke: 1pt + gris),
    table.header(..c.slice(0, n).map(x => text(weight: "bold", x))),
    table.hline(stroke: 0.6pt + gris),
    ..c.slice(n),
    table.hline(stroke: 1pt + gris),
  )
}
#let img(f, ..a) = image("/results/figures/" + f, ..a)
#let quien(nombre, min) = place(top + right, dy: -0.6em, text(size: 12pt, fill: granate)[#nombre · #min])
#let fuente(t) = place(bottom + left, dy: -0.2em, text(size: 11pt, fill: luma(110))[Fuente: #t])

#title-slide()

// ───────────────────────────── Bloque 1: Amir (0:00–5:00) ─────────────────────────────
= Núcleo y verificación — Amir Canto (0:00–5:00)

== Construirlo desde cero obliga a entender cada gradiente

#quien[Amir][0:00]
- Las bibliotecas dan el gradiente con una instrucción y esconden *por qué* funciona.
- _dlcero_: framework de redes neuronales *solo con NumPy*, sin bibliotecas de _deep learning_ ni de diferenciación automática.
- Cada `backward` está *derivado a mano* (modo inverso, capa por capa) y *verificado numéricamente*.
- 110 pruebas automáticas; la suite completa corre en ≈ 2 s.

== Todo es un `Module` con dos métodos

#quien[Amir][0:40]
#grid(
  columns: (1.15fr, 1fr),
  gutter: 1em,
  [
    - `forward(x)`: calcula y guarda *una* caché.
    - `backward(g)`: devuelve $J^T g$ y *acumula* (`+=`) en `Parameter.grad` (fan-out, Ec. 5).
    - `Sequential`: backward en orden inverso.
    - Las pérdidas no son módulos: escalar y dL/dlogits.
    - `fit` = Algoritmo 1 del avance.
  ],
  block(fill: luma(244), inset: 12pt, radius: 4pt, text(size: 14pt, raw(block: true, "x ──forward──► capa ──► y\n   (guarda la caché)\n\nx ◄─backward── capa ◄── dL/dy\n   dL/dx = Jᵀ·dL/dy   (VJP)\n          └─► θ.grad += dL/dθ"))),
)

== El backward es un producto vector–Jacobiano, nunca el Jacobiano

#quien[Amir][1:40]
#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    *Capa densa* (fila = ejemplo):
    $ (partial L) / (partial W) = Delta^T A, quad (partial L) / (partial bold(b)) = Delta^T bold(1), quad (partial L) / (partial A) = Delta W $
    Dos productos de matrices: el backward cuesta ≈ 2 forwards.
  ],
  [
    *Softmax + entropía cruzada fusionadas* (Prop. 1):
    $ nabla_bold(z) ell = hat(bold(y)) - bold(y) $
    Con logits centrados: con $[10^16, 10^16]$ la pérdida daba 0 en lugar de $ln 2$.
  ],
)

== El _gradient checking_ tiene tres estados, no dos

#quien[Amir][2:30]
- Diferencias centradas (error $O(h^2)$), *float64*, $h = 10^(-5)$ (Ec. 14).
- Tolerancia relativa $10^(-7)$ *más* tolerancia absoluta de redondeo.
- *PASS · FAIL · INCONCLUSIVE*: «inconcluso» si el gradiente está bajo la resolución numérica.
- ¿Por qué? Con $f(x) = x + 10^12$, un backward *nulo* aprobaba con error 0.0.
- Controles negativos: una tanh con la derivada mal escrita y una lineal con *0.1 %* de error → ambos FAIL.

== Hito H2: los 25 módulos pasan, ninguno falla

#quien[Amir][3:40]
#grid(
  columns: (1.3fr, 1fr),
  gutter: 1em,
  tab(
    columns: 4,
    align: (left, left, center, right),
    size: 14pt,
    [Módulo], [Derivación], [Estado], [Margen],
    [Linear], [Ec. 13], [PASS], [0.01],
    [BatchNorm2d], [Ec. 22], [PASS], [*0.35*],
    [LSTM (BPTT)], [Ec. 27], [PASS], [0.08],
    [MHA causal], [Ec. 28–29], [PASS], [0.06],
    [TransformerBlock], [Sec. 3.7.4], [PASS], [0.18],
    [Softmax + CE], [Prop. 1], [PASS], [0.00],
    [CNN completa + CE], [Alg. 1], [PASS], [0.01],
  ),
  [
    - 83 tensores, *0 FAIL*.
    - Margen < 1 aprueba; el peor es 0.35.
    - 3 inconclusos: el sesgo $b_K$ de la atención, con gradiente 0 por estructura.
    - Encontró un error real en la LSTM (lo cuenta Álvaro).
  ],
)
#fuente[`results/gradcheck.md`]

== Hito H1: un MLP llega a 98.39 % en MNIST

#quien[Amir][4:20]
#grid(
  columns: (1fr, 1.25fr),
  gutter: 1em,
  [
    - MLP 784–512–256–10, 535,818 parámetros.
    - AdamW + calentamiento y coseno, 15 épocas.
    - *98.39 %* de exactitud de prueba (se exigía 98 %).
    - Arranca bien gracias a la inicialización He → Álvaro.
  ],
  img("h1_mnist_mlp_curvas.png", width: 100%),
)
#fuente[`results/h1_mnist_mlp.json`]

// ───────────────────────────── Bloque 2: Álvaro (5:00–10:00) ─────────────────────────────
= Inicialización, recurrentes y regularización — Álvaro Taipe (5:00–10:00)

== La varianza debe conservarse capa a capa

#quien[Álvaro][5:20]
- Hacia adelante (Ec. 15): $"Var"[z^((l))] = n_(l-1) "Var"[W^((l))] EE[(a^((l-1)))^2]$
- Hacia atrás (Ec. 16): aparecen el fan-out $n_l$ y $EE[sigma'^2]$.
- Se propaga $EE[a^2]$, no $"Var"[a]$: la ReLU tiene media positiva.
- Con ReLU: $EE[a^2] = 1/2 "Var"[z]$ y $EE[sigma'^2] = 1/2$.

== Tres esquemas, una sola condición: factor = 1

#quien[Álvaro][6:25]
#tab(
  columns: (auto, auto, 1fr),
  size: 17pt,
  [Esquema], [Var[W]], [Para qué],
  [LeCun], [$1 \/ n_"in"$], [lineal o tanh],
  [He], [$2 \/ n_"in"$], [ReLU (compensa $c_sigma = 1/2$)],
  [Xavier], [$2 \/ (n_"in" + n_"out")$], [media armónica adelante/atrás],
  [Ortogonal], [valores singulares = ganancia], [$W_(h h)$ de las recurrentes],
)

== Solo sobrevive χ = 1: N(0, 1) explota a 10¹²⁰

#quien[Álvaro][7:15]
#grid(
  columns: (1fr, 1.5fr),
  gutter: 1em,
  [
    Red ReLU, 50 capas, ancho 512 (Ec. 17: $chi^(L-1)$):
    - $cal(N)(0, 1)$, χ = 256: *3.8·10¹²⁰*
    - Xavier, χ = 0.5: *2.3·10⁻¹⁵*
    - He, χ = 1: *2.3* (estable)
    La teoría acierta el orden de magnitud.
  ],
  img("fig3_varianza_profundidad.png", width: 100%),
)
#fuente[`results/exp_varianza.json`]

== La RNN multiplica, la LSTM suma

#quien[Álvaro][8:05]
#grid(
  columns: (1fr, 1.45fr),
  gutter: 1em,
  [
    - Ec. 26: producto de Jacobianos → caída geométrica.
    - A 59 pasos: *10⁻²⁰* (RNN, ‖W_hh‖ = 0.5) frente a *4 %* (LSTM, sesgo de olvido = 1).
    - El _gradient checking_ halló `di`/`dg` intercambiados en la LSTM, que *igual entrenaba*.
  ],
  img("exp_bptt_gradiente.png", width: 100%),
)
#fuente[`results/exp_bptt_gradiente.json`; bitácora, caso 1]

== Regularizar es cerrar la brecha: de 6.95 a 2.05 puntos

#quien[Álvaro][9:10]
#grid(
  columns: (1.2fr, 1fr),
  gutter: 1em,
  tab(
    columns: 3,
    align: (left, right, right),
    size: 14pt,
    [MNIST, N = 2,000], [Prueba], [Brecha],
    [Sin regularización], [93.05 %], [6.95],
    [L2 (λ = 10⁻³)], [93.16 %], [6.84],
    [Dropout (p = 0.5)], [93.82 %], [6.18],
    [Suavizado de etiquetas], [94.76 %], [5.24],
    [BatchNorm], [91.82 %], [7.98],
    [Aumento de datos], [96.01 %], [3.64],
    [*Dropout + L2 + aumento*], [*96.35 %*], [*2.05*],
  ),
  [
    - Con pocos datos, lo que más ayuda es *añadir información* (aumento).
    - BatchNorm solo no regulariza con 2,000 ejemplos.
    - ¿Cómo se llega rápido al mínimo? → Aarón.
  ],
)
#fuente[`results/exp_regularizacion.json`]

// ───────────────────────────── Bloque 3: Aarón (10:00–15:00) ─────────────────────────────
= Optimizadores, atención y Transformer — Aarón Flores (10:00–15:00)

== Momentum es el más rápido; RMSProp necesita el coseno para converger

#quien[Aarón][10:00]
#grid(
  columns: (1fr, 1.5fr),
  gutter: 1em,
  [
    Cuadrática con κ = 25. Pasos hasta $10^(-6)$:
    - Momentum: *44* · SGD: 110 · Adam: 157
    - RMSProp sin planificador: a 300 pasos le queda *8.1·10⁻³* (oscila).
    - RMSProp + coseno: *10⁻³¹*.
  ],
  img("fig4_optimizadores_cuadratica.png", width: 100%),
)
#fuente[`results/exp_optim_cuadratica.json`]

== Con el mismo λ, Adam + L2 pierde 3 puntos y AdamW no pierde nada

#quien[Aarón][11:00]
#grid(
  columns: (1fr, 1fr),
  gutter: 1em,
  [
    #tab(
      columns: 3,
      align: (left, right, right),
      size: 15pt,
      [MNIST, 5 épocas], [Prueba], [‖W‖],
      [Adam], [97.73 %], [37.0],
      [Adam + L2 (λ = 10⁻²)], [*94.73 %*], [*7.8*],
      [AdamW (λ = 10⁻²)], [*97.69 %*], [36.4],
    )
    #v(0.4em)
    #text(size: 16pt)[L2: λθ entra en m y v y se divide entre $sqrt(hat(v))$. AdamW lo aplica *fuera* (Ec. 19): igual para todos los pesos.]
  ],
  img("exp_optimizadores_mnist.png", width: 100%),
)
#fuente[`results/exp_optimizadores_mnist.json`]

== El primer paso de Adam vale η·sign(g); el coseno apaga la oscilación

#quien[Aarón][12:00]
#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    *Corrección de sesgo*
    $ hat(m) = m / (1 - beta_1^t), quad hat(v) = v / (1 - beta_2^t) $
    En $t = 1$: $hat(m) = g$, $hat(v) = g^2$ → paso $= eta dot "sign"(g)$.
  ],
  [
    *Planificadores*
    - `StepLR`: $eta_0 gamma^(floor(t \/ s))$
    - Coseno: η → 0 suavemente.
    - Calentamiento + coseno: pasos pequeños mientras m y v son ruidosos.
  ],
)

== La atención escala por √d_k, y ∂L/∂b_K es exactamente 0

#quien[Aarón][12:45]
$ S = (Q K^T) / sqrt(d_k) + M, quad A = "softmax"_"filas"(S), quad O = A V $
- *√d_k*: qᵀk tiene varianza d_k; sin escalar, la softmax se satura y su gradiente → 0.
- *Máscara causal*: −∞ sobre la diagonal → la posición i solo ve j ≤ i.
- *b_K*: suma una constante a cada fila de S y la softmax es invariante → gradiente 0. En H2 sale «inconcluso» y se verifica aparte (|g| < 10⁻¹²).

== Transformer pre-LN: el atajo residual deja pasar el gradiente intacto

#quien[Aarón][13:30]
$ bold(x) <- bold(x) + "MHA"("LN"(bold(x))), quad bold(x) <- bold(x) + "FFN"("LN"(bold(x))) $
- Residual (Ec. 30): $nabla_bold(x) L = bold(g) + J_F^T bold(g)$ → la identidad no atenúa.
- LayerNorm *antes* de cada subcapa: el camino directo queda limpio.
- LayerNorm normaliza por ejemplo: igual en entrenamiento y en evaluación.
- `TransformerBlock` = `Residual` + `_PreLN`; aprueba H2 (margen 0.18).

== En 600 iteraciones, la RNN y el Transformer empatan; la LSTM queda atrás

#quien[Aarón][14:00]
#grid(
  columns: (1fr, 1.3fr),
  gutter: 1em,
  [
    #tab(
      columns: 3,
      align: (left, right, right),
      size: 15pt,
      [tiny Shakespeare], [Parám.], [Val. (nats)],
      [RNN], [82,497], [*1.952*],
      [LSTM], [279,873], [2.112],
      [Transformer], [413,505], [1.967],
    )
    #v(0.3em)
    #text(size: 15pt)[Diferencia RNN–Transformer (0.016) < ruido de la validación. La LSTM necesita más entrenamiento para aprovechar su memoria.]
  ],
  grid(
    columns: 1,
    gutter: 4pt,
    img("exp_char_transformer.png", width: 100%),
  ),
)
#fuente[`results/exp_char_*.json` (parámetros calculados a partir de la arquitectura)]

== El recorte actuó, pero con AdamW el gradiente no explotó

#quien[Aarón][14:35]
#grid(
  columns: (1fr, 1.3fr),
  gutter: 1em,
  [
    - Recorte en 17 iteraciones, todas durante el calentamiento.
    - ‖g‖ máximo ≈ 3; con recorte 1.952, sin recorte 1.965.
    - La Ec. 26 dice cuándo *puede* explotar, no que explote siempre.
    - Ahora, las convoluciones → Jarem.
  ],
  img("exp_char_rnn_recorte.png", width: 100%),
)
#fuente[`results/exp_char_rnn_recorte.json`]

// ───────────────────────────── Bloque 4: Jarem (15:00–20:00) ─────────────────────────────
= Convolución y resultados — Jarem Villalobos (15:00–20:00)

== im2col convierte la convolución en un solo producto de matrices

#quien[Jarem][15:00]
- Cada ventana $C times k_h times k_w$ se desenrolla en una columna: `Y = K_mat @ X_col + b`.
- Backward (Ec. 24): $partial L \/ partial K = G X_"col"^T$, $partial L \/ partial X_"col" = K^T G$.
- *col2im es el adjunto* de im2col: im2col copia cada píxel a varias ventanas ($X_"col" = P bold(x)$), así que el VJP *suma* ($P^T$, `+=`).
- Prueba contra la definición: cuatro bucles anidados de la Ec. 23.

== BatchNorm: estadísticas del lote al entrenar, acumuladas al evaluar

#quien[Jarem][16:15]
- Entrenamiento: μ y s² del lote, que entran en el gradiente (Ec. 22).
- Evaluación: `running_mean` y `running_var` como constantes.
- El modo se guarda en la caché del forward; con un solo ejemplo en entrenamiento → `ValueError` (bitácora, caso 8).
- *CIFAR-10 sin fuga*: la validación se separa *antes* de calcular la media y la desviación (caso 18).

== La CNN supera al MLP con el 39 % de los parámetros

#quien[Jarem][17:15]
#grid(
  columns: (1fr, 1.45fr),
  gutter: 1em,
  [
    #tab(
      columns: 3,
      align: (left, right, right),
      size: 15pt,
      [Conjunto], [CNN], [MLP],
      [MNIST], [*98.89 %*], [98.39 %],
      [Fashion-MNIST], [*91.20 %*], [89.58 %],
      [CIFAR-10#super[\*]], [65.87 %], [—],
    )
    #v(0.3em)
    #text(size: 14pt)[#super[\*] 20,000 imágenes, 10 épocas: subajustado (entrenamiento < validación por el aumento y el _dropout_).]
  ],
  img("exp_cnn_curvas.png", width: 100%),
)
#fuente[`results/exp_cnn_*.json`, `results/h1_*.json`]

== Todas las cifras salen de un JSON, y el código es lento por ser NumPy puro

#quien[Jarem][18:30]
- `RESULTADOS_FINALES.md` se genera desde los JSON de `results/`: nada se copia a mano.
- CPU, sin GPU: 71.9 s por época en MNIST, 46.8 s en CIFAR-10 (20,000 imágenes).
- im2col copia cada píxel hasta 9 veces y la guarda para el backward.
- Limitaciones: una sola semilla, presupuestos cortos, CIFAR-10 reducido.

== Demo: 110 pruebas en 2 segundos

#quien[Jarem][19:15]
#align(center)[
  #block(fill: gris, inset: 16pt, radius: 4pt, text(fill: white, size: 22pt, font: "DejaVu Sans Mono")[\$ uv run pytest -q tests \ ........................ 110 passed])
]
- Gradientes de cada módulo, componentes y casos límite.

// ───────────────────────────── Cierre ─────────────────────────────
= Cierre

== Conclusiones

- *Cada backward está verificado*: H2 25/25 y H1 98.39 %.
- *La verificación encontró un error real* (LSTM) y también obligó a corregir el propio verificador.
- *Se confirmó*: χ = 1, la caída geométrica en la RNN, Momentum frente a SGD, L2 ≠ weight decay en Adam, aumento de datos y ventaja de la CNN.
- *No se observó, con explicación*: la explosión del gradiente con AdamW y la ventaja de la LSTM en 600 iteraciones.

#focus-slide[
  ¿Preguntas?
]
