// Diapositivas de la exposición final (20 minutos como máximo). Compilar desde entrega_final/:
//   typst compile --root .. diapositivas/diapositivas.typ diapositivas/diapositivas.pdf
// Toda cifra sale de results/ (ver informe). El contenido se centra con align(horizon).
#import "@preview/touying:0.6.1": *
#import themes.metropolis: *
#import "../comun/meta.typ": autores, curso

#let granate = rgb("#8c1d18")
#let gris = rgb("#2b3035")
#let suave = luma(110)

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  align: horizon,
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

#set text(font: ("Noto Sans", "Liberation Sans"), size: 21pt, lang: "es")
#set list(spacing: 0.9em)
#show math.equation: set text(font: "New Computer Modern Math")
#show raw: set text(font: "DejaVu Sans Mono", size: 0.85em)

// Tabla compacta de tres filetes, siempre centrada.
#let tab(columns: 2, align: left, size: 17pt, ..celdas) = {
  let n = if type(columns) == int { columns } else { columns.len() }
  let c = celdas.pos()
  set text(size: size)
  std.align(center, table(
    columns: columns,
    align: align,
    stroke: none,
    inset: (x: 9pt, y: 5pt),
    table.hline(stroke: 1pt + gris),
    table.header(..c.slice(0, n).map(x => text(weight: "bold", x))),
    table.hline(stroke: 0.6pt + gris),
    ..c.slice(n),
    table.hline(stroke: 1pt + gris),
  ))
}

// Figura centrada de results/figures/.
#let img(f, width: 72%) = std.align(center, image("/results/figures/" + f, width: width))

// Fila de cifras clave: cada par es (cifra, etiqueta).
#let cifras(..pares) = {
  let p = pares.pos()
  std.align(center, grid(
    columns: p.len() * (1fr,),
    column-gutter: 1em,
    ..p.map(((num, et)) => std.align(center)[
      #text(size: 26pt, weight: "bold", fill: granate, num) \
      #text(size: 14pt, fill: suave, et)
    ]),
  ))
}

// Dos columnas alineadas al centro vertical.
#let dos(a, b, cols: (1fr, 1fr)) = grid(columns: cols, column-gutter: 1.4em, align: horizon, a, b)

// Bloque de texto centrado en la diapositiva, con el texto alineado a la izquierda.
#let centro(body) = std.align(center, block(std.align(left, body)))

#let fuente(t) = place(bottom + right, dy: -0.2em, text(size: 11pt, fill: suave)[Fuente: #t])

#title-slide()

// ─────────────────────────────────────────────────────────────────────
= Diseño y verificación

== Cada gradiente se deriva a mano y se comprueba numéricamente

#dos(
  [
    - Solo NumPy: sin bibliotecas de _deep learning_ ni diferenciación automática.
    - Todo es un `Module` con `forward` y `backward`.
    - `backward` devuelve $J^T g$ y *acumula* en los gradientes de los parámetros.
  ],
  block(fill: luma(244), inset: 14pt, radius: 4pt, text(size: 21pt, raw(block: true, "x ──forward──► capa ──► y\n   (guarda la caché)\n\nx ◄─backward── capa ◄── dL/dy\n   dL/dx = Jᵀ·dL/dy\n          └─► θ.grad += dL/dθ"))),
)

== La retropropagación es un producto vector–Jacobiano

#dos(
  std.align(center)[
    *Capa densa*
    $ (partial L) / (partial W) = Delta^T A, quad (partial L) / (partial A) = Delta W $
    #text(size: 17pt, fill: suave)[Dos productos de matrices: \ el backward cuesta lo mismo que dos forwards.]
  ],
  std.align(center)[
    *Softmax con entropía cruzada*
    $ nabla_bold(z) ell = hat(bold(y)) - bold(y) $
    #text(size: 17pt, fill: suave)[Con logits centrados para que \ valores extremos no anulen la pérdida.]
  ],
)

== La verificación distingue tres estados: aprueba, falla o es inconclusa

#centro[
  - Diferencias centradas en float64 con $h = 10^(-5)$ (Ec. 14).
  - Tolerancia relativa más una tolerancia absoluta de redondeo.
  - *Inconcluso*: el gradiente está por debajo de lo que se puede medir.
  - Sin este tercer estado, un backward que devolvía cero aprobaba.
  - Un error de solo 0.1 % en una capa se detecta como fallo.
]

== Los 25 módulos aprueban la verificación numérica

#dos(
  cols: (1.3fr, 1fr),
  tab(
    columns: 3,
    align: (left, center, right),
    size: 16pt,
    [Módulo], [Estado], [Margen],
    [Linear], [aprueba], [0.01],
    [LSTM (BPTT)], [aprueba], [0.08],
    [Atención causal], [aprueba], [0.06],
    [Bloque Transformer], [aprueba], [0.18],
    [BatchNorm2d], [aprueba], [0.35],
    [CNN completa], [aprueba], [0.01],
  ),
  cifras(([0], [fallos en 83 tensores]), ([0.35], [peor margen (< 1 aprueba)])),
)
#fuente[`results/gradcheck.md`]

== Un perceptrón multicapa alcanza 98.39 % en MNIST

#img("h1_mnist_mlp_curvas.png", width: 68%)
#cifras(([98.39 %], [exactitud de prueba]), ([98 %], [mínimo exigido]), ([535,818], [parámetros]))
#fuente[`results/h1_mnist_mlp.json`]

// ─────────────────────────────────────────────────────────────────────
= Inicialización y redes recurrentes

== Solo la inicialización con χ = 1 conserva la varianza en 50 capas

#img("fig3_varianza_profundidad.png", width: 66%)
#cifras(([10¹²⁰], [$cal(N)(0, 1)$, χ = 256]), ([10⁻¹⁵], [Xavier, χ = 0.5]), ([2.3], [He, χ = 1]))
#fuente[`results/exp_varianza.json`]

== En la RNN la señal del gradiente se desvanece; en la LSTM se conserva

#img("exp_bptt_gradiente.png", width: 70%)
#cifras(([10⁻²⁰], [RNN a 59 pasos]), ([4 %], [LSTM a 59 pasos]))
#text(size: 16pt, fill: suave)[#std.align(center)[La verificación encontró dos derivadas intercambiadas en la LSTM, que aun así entrenaba.]]
#fuente[`results/exp_bptt_gradiente.json`]

// ─────────────────────────────────────────────────────────────────────
= Regularización y optimización

== Con pocos datos, el aumento de datos es lo que más reduce la brecha

#dos(
  cols: (1.3fr, 1fr),
  tab(
    columns: 3,
    align: (left, right, right),
    size: 16pt,
    [MNIST con 2,000 ejemplos], [Prueba], [Brecha],
    [Sin regularización], [93.05 %], [6.95],
    [L2], [93.16 %], [6.84],
    [_Dropout_], [93.82 %], [6.18],
    [Suavizado de etiquetas], [94.76 %], [5.24],
    [Aumento de datos], [96.01 %], [3.64],
    [*Combinación*], [*96.35 %*], [*2.05*],
  ),
  cifras(([6.95 → 2.05], [puntos de brecha])),
)
#fuente[`results/exp_regularizacion.json`]

== Momentum converge primero; RMSProp necesita un planificador

#img("fig4_optimizadores_cuadratica.png", width: 66%)
#cifras(([44], [pasos con Momentum]), ([110], [pasos con SGD]), ([10⁻³¹], [RMSProp con coseno]))
#fuente[`results/exp_optim_cuadratica.json`]

== Con el mismo λ, Adam con L2 pierde tres puntos y AdamW ninguno

#dos(
  [
    #tab(
      columns: 2,
      align: (left, right),
      size: 17pt,
      [MNIST, 5 épocas], [Prueba],
      [Adam], [97.73 %],
      [Adam + L2], [*94.73 %*],
      [AdamW], [*97.69 %*],
    )
    #v(0.5em)
    #text(size: 16pt)[Con L2, el término λθ se divide entre $sqrt(hat(v))$; AdamW lo aplica fuera de esa división.]
  ],
  image("/results/figures/exp_optimizadores_mnist.png", width: 100%),
)
#fuente[`results/exp_optimizadores_mnist.json`]

// ─────────────────────────────────────────────────────────────────────
= Atención y Transformer

== La atención escala por √d#sub[k] y oculta el futuro con una máscara

$ S = (Q K^T) / sqrt(d_k) + M, quad A = "softmax"(S), quad O = A V $
#v(0.4em)
#centro[
  - *Escala √d#sub[k]*: evita que la softmax se sature y anule el gradiente.
  - *Máscara causal*: cada posición solo ve las anteriores.
  - *Sesgo de las claves*: su gradiente es exactamente cero, porque la softmax no cambia al sumar una constante por fila.
]

== El bloque Transformer normaliza antes de cada subcapa

$ bold(x) <- bold(x) + "MHA"("LN"(bold(x))), quad bold(x) <- bold(x) + "FFN"("LN"(bold(x))) $
#v(0.4em)
#centro[
  - El atajo residual deja pasar el gradiente sin atenuarlo: $nabla_bold(x) L = bold(g) + J_F^T bold(g)$.
  - LayerNorm normaliza cada ejemplo, igual al entrenar y al evaluar.
  - El bloque completo aprueba la verificación con margen 0.18.
]

== En _tiny Shakespeare_, la RNN y el Transformer empatan

#dos(
  cols: (1fr, 1.25fr),
  [
    #tab(
      columns: 2,
      align: (left, right),
      size: 17pt,
      [Modelo], [Validación (nats)],
      [RNN], [*1.952*],
      [Transformer], [1.967],
      [LSTM], [2.112],
    )
    #v(0.5em)
    #text(size: 16pt)[La diferencia RNN–Transformer es menor que el ruido de la validación. Con 600 iteraciones, la LSTM no llega a aprovechar su memoria.]
  ],
  image("/results/figures/exp_char_transformer.png", width: 100%),
)
#fuente[`results/exp_char_*.json`]

// ─────────────────────────────────────────────────────────────────────
= Convolución y resultados

== im2col convierte la convolución en un producto de matrices

#centro[
  - Cada ventana se desenrolla en una columna: $Y = K X_"col" + b$.
  - Hacia atrás: $partial L \/ partial K = G X_"col"^T$ y $partial L \/ partial X_"col" = K^T G$.
  - col2im *suma* las contribuciones, porque cada píxel aparece en varias ventanas.
  - BatchNorm usa la estadística del lote al entrenar y la acumulada al evaluar.
]

== La red convolucional supera al perceptrón con el 39 % de los parámetros

#dos(
  cols: (1fr, 1.4fr),
  [
    #tab(
      columns: 3,
      align: (left, right, right),
      size: 17pt,
      [Conjunto], [CNN], [MLP],
      [MNIST], [*98.89 %*], [98.39 %],
      [Fashion-MNIST], [*91.20 %*], [89.58 %],
      [CIFAR-10], [65.87 %], [—],
    )
    #v(0.5em)
    #text(size: 15pt, fill: suave)[CIFAR-10 con 20,000 imágenes y 10 épocas.]
  ],
  image("/results/figures/exp_cnn_curvas.png", width: 100%),
)
#fuente[`results/exp_cnn_*.json`, `results/h1_mnist_mlp.json`]

// ─────────────────────────────────────────────────────────────────────
= Conclusiones

== Verificar cada gradiente hace visible lo que las bibliotecas ocultan

#centro[
  - Todos los módulos aprueban la verificación; el perceptrón llega a 98.39 %.
  - La verificación halló un error real en la LSTM; los errores de formas y estabilidad requieren pruebas de casos límite.
  - Se confirmaron χ = 1, el desvanecimiento en la RNN, la diferencia entre L2 y AdamW y la ventaja de la convolución.
  - No se observaron la explosión del gradiente ni la ventaja de la LSTM.
]

#focus-slide[
  ¿Preguntas?
]
