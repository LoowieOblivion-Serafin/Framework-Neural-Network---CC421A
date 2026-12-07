// Diapositivas de la exposición final. Tres expositores, unos 13 minutos (~40 s por diapositiva).
// El guion está en diapositivas/guion.md.
// Compilar desde entrega_final/
//   typst compile --root .. diapositivas/diapositivas.typ diapositivas/diapositivas.pdf
// Toda cifra sale de results/ (ver informe) o de las salidas de exposicion_dlcero.ipynb,
// cuyas figuras se exportaron a diapositivas/figuras/. Los diagramas se dibujan con CeTZ.
// Estilo del texto visible sin dos puntos ni guiones largos.
#import "@preview/touying:0.6.1": *
#import themes.metropolis: *
#import "@preview/cetz:0.5.3": canvas, draw
#import "../comun/meta.typ": autores, curso

#let granate = rgb("#8c1d18")
#let rosa = rgb("#e2c9c7")
#let gris = rgb("#2b3035")
#let suave = luma(110)

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  align: horizon,
  footer: self => utils.display-current-heading(level: 1),
  header-right: none,
  config-common(new-section-slide-fn: none),
  config-info(
    title: [_dlcero_, redes neuronales desde cero con cada gradiente verificado],
    subtitle: [Informe final del proyecto · #curso (CC421A)],
    author: autores.map(a => a.name).join(" · "),
    date: [7 de diciembre del 2026],
    institution: [UNI · Facultad de Ciencias · Escuela de Ciencias de la Computación],
    logo: image("../comun/fc_logo.png", height: 1.1em),
  ),
  config-colors(
    primary: granate,
    primary-light: rosa,
    secondary: gris,
    neutral-lightest: rgb("#fbfbfb"),
    neutral-dark: gris,
    neutral-darkest: gris,
  ),
)

#set text(font: ("Noto Sans", "Liberation Sans"), size: 21pt, lang: "es")
#show math.equation: set text(font: "New Computer Modern Math")
#show raw: set text(font: "DejaVu Sans Mono", size: 0.85em)

// Figura de results/figures/.
#let img(f, width: 100%) = std.align(center, image("/results/figures/" + f, width: width))

// Figura exportada de exposicion_dlcero.ipynb (diapositivas/figuras/).
#let nb(f, width: 100%) = std.align(center, image("figuras/" + f, width: width))

// Cifra grande con su etiqueta debajo.
#let cifra(num, et, size: 30pt) = std.align(center)[
  #text(size: size, weight: "bold", fill: granate, num) \
  #text(size: 15pt, fill: suave, et)
]

// Fila de cifras clave, cada par es (cifra, etiqueta).
#let cifras(..pares) = grid(
  columns: pares.pos().len() * (1fr,),
  column-gutter: 1em,
  ..pares.pos().map(((n, e)) => cifra(n, e)),
)

// Tarjeta con título corto arriba y contenido debajo.
#let tarjeta(titulo, cuerpo, alto: 6.2cm) = block(
  width: 100%,
  height: alto,
  fill: luma(244),
  inset: 14pt,
  radius: 6pt,
  std.align(center + horizon)[
    #text(size: 16pt, weight: "bold", fill: gris, titulo)
    #v(0.3em)
    #cuerpo
  ],
)

// Frase de apoyo, pequeña y centrada.
#let nota(t) = std.align(center, text(size: 17pt, fill: suave, t))

#let fuente(t) = place(bottom + right, dy: -0.2em, text(size: 11pt, fill: suave)[Datos de #t])

// ── Ayudas de dibujo (CeTZ) ─────────────────────────────────────────

// Lienzo centrado con texto más pequeño.
#let lienzo(cuerpo, tam: 16pt, escala: 1cm) = std.align(center, {
  set text(size: tam)
  canvas(length: escala, cuerpo)
})

// Caja con nombre, esquina inferior izquierda (x, y), ancho w y alto h.
#let caja(x, y, nombre, cuerpo, w: 2.6, h: 1.1, relleno: luma(238), borde: gris) = {
  import draw: *
  rect((x, y), (x + w, y + h), name: nombre, fill: relleno, stroke: 0.9pt + borde, radius: 0.12)
  content(nombre, cuerpo)
}

// Operador circular (suma, producto elemento a elemento).
#let opc(pos, nombre, cuerpo) = {
  import draw: *
  circle(pos, radius: 0.36, name: nombre, fill: white, stroke: 0.9pt + gris)
  content(nombre, cuerpo)
}

// Flecha simple.
#let flecha(a, b, color: gris, grosor: 1pt, ..extra) = {
  import draw: *
  line(a, b, stroke: grosor + color, mark: (end: ">", fill: color, scale: 0.8), ..extra)
}

// Cuadrícula de celdas de lado t desde la esquina superior izquierda (x, y).
// color(i, j) da el relleno y texto(i, j) el contenido de cada celda.
#let cuadricula(x, y, filas, cols, t: 0.5, color: (i, j) => white, texto: (i, j) => none) = {
  import draw: *
  for i in range(filas) {
    for j in range(cols) {
      rect((x + j * t, y - i * t), (rel: (t, -t)), fill: color(i, j), stroke: 0.5pt + luma(150))
      let c = texto(i, j)
      if c != none { content((x + j * t + t / 2, y - i * t - t / 2), c) }
    }
  }
}

// Red de dos capas X → Linear 1 → ReLU → Linear 2 → softmax y entropía cruzada,
// en modo "forward" o "backward". Notación por capa del informe: Z^(l) preactivación,
// A^(l) activación (A^(0) = X), W^(l) pesos y delta^(l) = dL/dZ^(l).
#let cadena(modo) = {
  import draw: *
  let nombres = (
    [Linear 1 \ #text(size: 13pt)[$W^((1)), bold(b)^((1))$]],
    [ReLU],
    [Linear 2 \ #text(size: 13pt)[$W^((2)), bold(b)^((2))$]],
    [Softmax \ #text(size: 13pt)[y pérdida]],
  )
  let w = 2.8
  let x0(k) = 1.6 + k * 5.2
  let medio(k) = x0(k) + w + (5.2 - w) / 2
  let fin = x0(3) + w
  for k in range(4) {
    caja(x0(k), 0, "c" + str(k), nombres.at(k), w: w, h: 1.5,
      relleno: if modo == "backward" and (k == 0 or k == 2) { rosa } else { luma(238) })
  }
  if modo == "forward" {
    let vars = ($Z^((1))$, $A^((1))$, $Z^((2))$)
    let cache = ($A^((0)) = X$, $bold(1)[Z^((1)) > 0]$, $A^((1))$, $hat(Y), Y$)
    content((0.4, 0.75), $X$)
    flecha((0.75, 0.75), "c0.west")
    for k in range(3) {
      flecha("c" + str(k) + ".east", "c" + str(k + 1) + ".west")
      content((medio(k), 1.15), vars.at(k))
    }
    flecha("c3.east", (fin + 1.0, 0.75))
    content((fin + 1.35, 0.75), $L$)
    for k in range(4) {
      rect((x0(k) + 0.1, -1.9), (x0(k) + w - 0.1, -0.9), name: "m" + str(k),
        stroke: (paint: suave, dash: "dashed", thickness: 0.8pt), radius: 0.12)
      content("m" + str(k), text(fill: suave, cache.at(k)))
      line("c" + str(k) + ".south", "m" + str(k) + ".north", stroke: (paint: suave, dash: "dotted"))
    }
    content((x0(0) - 0.2, -1.4), text(size: 13pt, fill: suave)[caché], anchor: "east")
  } else {
    let grads = ($delta^((1))$, $partial L \/ partial A^((1))$, $delta^((2))$)
    content((0.3, 0.75), text(fill: granate, $partial L \/ partial X$), anchor: "east")
    flecha("c0.west", (0.45, 0.75), color: granate, grosor: 1.4pt)
    for k in range(3) {
      flecha("c" + str(k + 1) + ".west", "c" + str(k) + ".east", color: granate, grosor: 1.4pt)
      content((medio(k), 0.2), text(size: 15pt, fill: granate, grads.at(k)))
    }
    content((fin + 1.35, 0.75), $L$)
    flecha((fin + 1.0, 0.75), "c3.east", color: granate, grosor: 1.4pt)
    for k in (0, 2) {
      flecha("c" + str(k) + ".north", (rel: (0, 0.9)), color: granate)
      let g = if k == 0 { $partial L \/ partial W^((1)) = delta^((1)T) A^((0))$ } else { $partial L \/ partial W^((2)) = delta^((2)T) A^((1))$ }
      content((rel: (0, 0.55)), text(size: 16pt, fill: granate, g))
    }
  }
}

// Arquitectura como fila de fichas unidas por flechas.
#let pila(capas, w: none, sep: none, h: none) = {
  set text(size: 12pt)
  let n = capas.len()
  let ficha-capa(k, c) = box(
    fill: if k == 0 or k == n - 1 { luma(232) } else { rosa },
    stroke: 0.7pt + gris, inset: (x: 4pt, y: 4pt), radius: 4pt,
    std.align(center, c),
  )
  std.align(center, capas.enumerate().map(((k, c)) => ficha-capa(k, c)).join(box(inset: (x: 1.5pt), text(fill: gris)[→])))
}

// Tabla de hiperparámetros sin dos puntos, etiqueta en gris y valor en negro.
#let hiper(..pares) = {
  set text(size: 13pt)
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.8em,
    row-gutter: 0.5em,
    align: (right + top, left + top),
    ..pares.pos().map(((e, v)) => (text(fill: suave, e), v)).flatten(),
  )
}

// Ficha de configuración de un experimento.
#let ficha(titulo, arq, tabla) = block(width: 100%, fill: luma(246), inset: 12pt, radius: 6pt)[
  #std.align(center, text(size: 16pt, weight: "bold", titulo))
  #v(0.2em)
  #arq
  #v(0.3em)
  #tabla
]

#title-slide()

// ─────────────────────────────────────────────────────────────────────
= Introducción

== _dlcero_ entrena redes neuronales usando solo NumPy

#nb("nb_espiral_frontera.png", width: 92%)
#v(0.4em)
#nota[
  Escribimos a mano la derivada de cada capa y la comprobamos numéricamente, \
  porque una derivada equivocada no impide entrenar, solo hace que la red aprenda peor.
]
#fuente[`exposicion_dlcero.ipynb`, espiral de tres brazos]

// ─────────────────────────────────────────────────────────────────────
= Objetivos

== Objetivos del proyecto

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 1em,
  tarjeta([Implementar], text(size: 18pt)[Capas densas, convolucionales, recurrentes y de atención, sin autodiferenciación]),
  tarjeta([Verificar], text(size: 18pt)[Comparar cada gradiente con diferencias finitas en doble precisión]),
  tarjeta([Contrastar], text(size: 18pt)[Comprobar con experimentos las predicciones teóricas del avance]),
)
#v(0.6em)
#nota[Como meta mínima, un perceptrón multicapa debe superar el 98 % de exactitud en MNIST.]

// ─────────────────────────────────────────────────────────────────────
= Desarrollo

== En el forward cada capa calcula su salida y guarda una caché

#lienzo(cadena("forward"), escala: 1.1cm)
#v(0.6em)
#std.align(center)[$ Z^((l)) = A^((l-1)) W^((l)T) + bold(b)^((l)), quad A^((l)) = "ReLU"(Z^((l))), quad hat(Y) = "softmax"(Z^((2))) $]
#v(0.2em)
#nota[
  Cada fila de $A^((l))$ es un ejemplo del lote y $W^((l))$ tiene forma $(n_l, n_(l-1))$. \
  Todas las capas heredan de `Module` y cada forward espera exactamente un backward.
]

== En el backward cada capa devuelve el gradiente de su entrada

#lienzo(cadena("backward"), escala: 1.1cm)
#v(0.4em)
#std.align(center)[#set text(size: 19pt)
  $ delta^((2)) = 1/m (hat(Y) - Y), quad (partial L) / (partial A^((l-1))) = delta^((l)) W^((l)), quad delta^((l)) = (partial L) / (partial A^((l))) dot.o bold(1)[Z^((l)) > 0] $
]
#nota[
  $delta^((l)) = partial L \/ partial Z^((l))$. El gradiente de $W^((l))$ se acumula con `+=` \
  para que un mismo peso reciba aportes de varios caminos.
]

== Los 25 módulos pasan la verificación numérica

#cifras(
  ([25], [módulos verificados]),
  ([83], [tensores comparados]),
  ([0], [fallos]),
  ([0.35], [margen más alto, \ se aprueba por debajo de 1]),
)
#v(1.2em)
#nota[
  Usamos _gradient checking_, con diferencias centradas y $epsilon = 10^(-5)$.
]
#fuente[`results/gradcheck.md`]

== La red convolucional reduce el tamaño y aumenta los canales

#lienzo(escala: 1.22cm, tam: 13pt, {
  import draw: *
  // Prisma con cara frontal (grosor t por alto s) y cara oblicua de ancho sw.
  let cubo(x, s, t, sw, color) = {
    let yb = -s / 2
    let ox = 0.5 * sw
    let oy = 0.4 * sw
    let st = 0.6pt + gris
    line((x, yb + s), (x + t, yb + s), (x + t + ox, yb + s + oy), (x + ox, yb + s + oy),
      close: true, fill: color.lighten(35%), stroke: st)
    line((x + t, yb), (x + t + ox, yb + oy), (x + t + ox, yb + s + oy), (x + t, yb + s),
      close: true, fill: color.darken(8%), stroke: st)
    rect((x, yb), (x + t, yb + s), fill: color, stroke: st)
  }
  // Punto (u, v) de la cara oblicua, que representa el mapa de alto por ancho.
  let cara(x, s, t, sw, u, v) = (x + t + u * 0.5 * sw, -s / 2 + v * s + u * 0.4 * sw)
  let capas = (
    (0, 3.6, 0.12, 3.6, luma(250), [entrada \ 28×28×1]),
    (3.0, 3.6, 0.9, 3.6, rosa, [Conv 3×3 \ 28×28×16]),
    (6.8, 2.0, 0.9, 2.0, luma(215), [MaxPool 2×2 \ 14×14×16]),
    (9.6, 2.0, 1.6, 2.0, rosa, [Conv 3×3 \ 14×14×32]),
    (13.2, 1.1, 1.6, 1.1, luma(215), [MaxPool 2×2 \ 7×7×32]),
    (16.8, 3.0, 0.35, 0.4, granate.lighten(55%), [Linear \ 128]),
    (18.2, 1.2, 0.35, 0.4, granate.lighten(30%), [Linear \ 10]),
  )
  for (x, s, t, sw, c, et) in capas {
    cubo(x, s, t, sw, c)
    content((x + (t + 0.5 * sw) / 2, -2.7), std.align(center, et))
  }
  // Ventana de una capa que se proyecta a un punto de la siguiente.
  let proyeccion(a, b, u0, v0, d, ub, vb, color) = {
    let (xa, sa, ta, swa, ..r) = capas.at(a)
    let (xb, sb, tb, swb, ..r2) = capas.at(b)
    let esquinas = ((u0, v0), (u0 + d, v0), (u0 + d, v0 + d), (u0, v0 + d)).map(((u, v)) => cara(xa, sa, ta, swa, u, v))
    line(..esquinas, close: true, fill: color.transparentize(40%), stroke: 1pt + color)
    let destino = cara(xb, sb, tb, swb, ub, vb)
    for e in esquinas { line(e, destino, stroke: 0.6pt + color) }
    circle(destino, radius: 0.06, fill: color, stroke: none)
  }
  proyeccion(0, 1, 0.35, 0.5, 0.2, 0.5, 0.55, granate)
  proyeccion(1, 2, 0.55, 0.3, 0.14, 0.5, 0.45, gris)
  proyeccion(2, 3, 0.3, 0.5, 0.3, 0.45, 0.55, granate)
  proyeccion(3, 4, 0.55, 0.35, 0.22, 0.5, 0.5, gris)
  // Aplanado hacia las capas densas.
  flecha((15.5, 0), (16.75, 0))
  content((16.1, 0.4), text(size: 11pt, fill: suave)[flatten])
  flecha((17.35, 0), (18.15, 0))
  // Leyenda de colores.
  rect((5.0, 3.75), (5.3, 4.05), fill: granate.transparentize(40%), stroke: 1pt + granate)
  content((5.45, 3.9), text(size: 12pt)[kernel 3×3 de la convolución], anchor: "west")
  rect((11.0, 3.75), (11.3, 4.05), fill: gris.transparentize(40%), stroke: 1pt + gris)
  content((11.45, 3.9), text(size: 12pt)[ventana 2×2 del max pooling], anchor: "west")
})
#v(0.3em)
#nota[
  Cada convolución usa padding 1 y stride 1, y va seguida de BatchNorm y ReLU. \
  El max pooling 2×2 con stride 2 reduce el feature map a la mitad.
]
#fuente[`experiments/exp_cnn.py`]

== Con im2col la convolución se vuelve un producto de matrices

#lienzo(escala: 1.35cm, {
  import draw: *
  let t = 0.55
  // Imagen 5 × 5 con la primera ventana 3 × 3 resaltada.
  content((1.375, 1.0), text(size: 14pt, fill: suave)[imagen 5 × 5])
  cuadricula(0, 0.5, 5, 5, t: t, color: (i, j) => if i <= 2 and j <= 2 { rosa } else { white })
  rect((0, 0.5), (3 * t, 0.5 - 3 * t), stroke: 2pt + granate)
  flecha((3.2, -0.9), (5.4, -0.9))
  content((4.3, -0.55), text(size: 13pt, fill: suave)[desenrollar])
  // Núcleo como fila de 9.
  content((6.7, -0.4), $K$)
  cuadricula(5.8, -0.8, 1, 9, t: 0.2, color: (i, j) => luma(190))
  content((8.0, -0.9), $times$)
  // X_col de 9 filas y 9 columnas, la primera columna es la ventana resaltada.
  let s = 0.36
  content((8.5 + 4.5 * s, 1.0), $X_"col"$)
  cuadricula(8.5, 0.5, 9, 9, t: s, color: (i, j) => if j == 0 { rosa } else { white })
  rect((8.5, 0.5), (8.5 + s, 0.5 - 9 * s), stroke: 2pt + granate)
  flecha((12.2, -0.9), (14.4, -0.9))
  content((13.3, -0.55), text(size: 13pt, fill: suave)[reordenar])
  // Salida 3 × 3.
  content((14.8 + 1.5 * t, 1.0), text(size: 14pt, fill: suave)[salida 3 × 3])
  cuadricula(14.8, 0.5, 3, 3, t: t, color: (i, j) => if i == 0 and j == 0 { granate } else { white })
})
#v(0.8em)
#std.align(center)[$ Y = K X_"col" + b $]
#nota[
  Cada parche pasa a ser una columna, sin bucles sobre ejemplos ni posiciones. \
  El max pooling usa el mismo im2col y toma el máximo de cada columna.
]

== En el backward col2im suma el gradiente de las ventanas solapadas

#grid(
  columns: (1fr, 1.2fr),
  align: horizon,
  lienzo({
    import draw: *
    let n = (1, 2, 3, 2, 1)
    let t = 1.15
    cuadricula(0, 0, 5, 5, t: t,
      color: (i, j) => granate.lighten(100% - n.at(i) * n.at(j) * 10%),
      texto: (i, j) => text(size: 17pt, fill: if n.at(i) * n.at(j) >= 6 { white } else { gris }, str(n.at(i) * n.at(j))))
  }),
  [
    #std.align(center)[
      $ G = (partial L) / (partial Y), quad Y = K X_"col" + b $
      #text(size: 14pt, fill: suave)[gradiente que llega de la capa siguiente]
      $ (partial L) / (partial K) = G X_"col"^T, quad (partial L) / (partial X_"col") = K^T G, quad (partial L) / (partial b) = G bold(1) $
    ]
    #v(0.4em)
    #nota[
      Con un kernel 3 × 3 y stride 1, el píxel central \
      está en nueve ventanas y recibe nueve aportes. \
      Si col2im asignara en lugar de sumar, \
      se perdería gradiente.
    ]
  ],
)

== La RNN aplica los mismos pesos en cada paso de tiempo

#lienzo(escala: 1.25cm, {
  import draw: *
  // Celda plegada.
  caja(0, 0, "r", [RNN], w: 1.8, h: 1.2)
  flecha((0.9, -1.2), "r.south")
  content((0.9, -1.55), $x_t$)
  flecha("r.north", (0.9, 2.2))
  content((0.9, 2.55), $h_t$)
  bezier("r.east", "r.north-east", (rel: (1.4, -0.2), to: "r.east"), (rel: (0.8, 1.2), to: "r.north-east"),
    stroke: 1pt + gris, mark: (end: ">", fill: gris, scale: 0.8))
  content((3.0, 1.6), $W_h$)
  content((4.2, 0.6), text(size: 26pt)[=])
  // Celda desplegada en cuatro pasos.
  let x0(k) = 5.6 + k * 3.4
  content((5.0, 0.6), $h_0$)
  for k in range(4) {
    caja(x0(k), 0, "u" + str(k), [RNN], w: 1.8, h: 1.2)
    flecha((x0(k) + 0.9, -1.2), "u" + str(k) + ".south")
    content((x0(k) + 0.9, -1.55), $x_#(k + 1)$)
    flecha("u" + str(k) + ".north", (x0(k) + 0.9, 2.2))
    content((x0(k) + 0.9, 2.55), $h_#(k + 1)$)
  }
  flecha((5.3, 0.6), "u0.west")
  for k in range(3) {
    flecha("u" + str(k) + ".east", "u" + str(k + 1) + ".west")
    // Gradiente que regresa en el tiempo.
    let a = (x0(k + 1), -0.35)
    let b = (x0(k) + 1.8, -0.35)
    flecha(a, b, color: granate, grosor: 1.4pt)
    content((a, 50%, b), text(size: 14pt, fill: granate, $W_h^T$), anchor: "north", padding: 0.15)
  }
})
#v(0.6em)
#std.align(center)[$ h_t = tanh(W_x x_t + W_h h_(t-1) + b) $]
#nota[
  BPTT recorre la secuencia al revés y suma el gradiente de $W_h$ de todos los time steps. \
  En cada paso hacia atrás el gradiente se multiplica otra vez por $W_h^T$.
]

== La LSTM guarda su memoria en una celda que se actualiza sumando

#grid(
  columns: (1.3fr, 1fr),
  align: horizon,
  lienzo(escala: 0.92cm, {
    import draw: *
    // Carril de la celda.
    line((0, 4), (10.4, 4), stroke: 2.4pt + granate, mark: (end: ">", fill: granate))
    content((-0.7, 4), $c_(t-1)$)
    content((11.1, 4), $c_t$)
    opc((2, 4), "m1", $dot.o$)
    opc((5, 4), "s1", $+$)
    // Compuertas.
    let g(x, n, c) = caja(x - 0.45, 0, n, c, w: 0.9, h: 0.8, relleno: rosa)
    g(2, "f", $f$)
    g(4.2, "i", $i$)
    g(5.8, "g", $g$)
    g(7.8, "o", $o$)
    line((-0.2, -0.7), (7.8, -0.7), stroke: 1pt + gris)
    content((-0.5, -0.7), $[h_(t-1), x_t]$, anchor: "east")
    for x in (2, 4.2, 5.8, 7.8) { flecha((x, -0.7), (x, 0)) }
    flecha("f.north", "m1.south")
    opc((5, 2.2), "m2", $dot.o$)
    flecha("i.north", "m2.south-west")
    flecha("g.north", "m2.south-east")
    flecha("m2.north", "s1.south")
    // Salida.
    caja(8.3, 2.55, "th", $tanh$, w: 1.4, h: 0.8)
    line((9, 4), "th.north", stroke: 1pt + gris)
    opc((9, 1.5), "m3", $dot.o$)
    flecha("th.south", "m3.north")
    line("o.north", (7.8, 1.5), stroke: 1pt + gris)
    flecha((7.8, 1.5), "m3.west")
    flecha("m3.east", (10.4, 1.5))
    content((10.9, 1.5), $h_t$)
  }),
  [
    $ c_t = f dot.o c_(t-1) + i dot.o g $
    $ h_t = o dot.o tanh(c_t) $
    #std.align(center, text(fill: granate, weight: "bold")[$ (partial c_t) / (partial c_(t-1)) = f $])
    #nota[No pasa por $W_h$. Con $f$ cerca de 1 \ el gradiente cruza casi intacto.]
  ],
)
#v(0.2em)
#let compuerta(eq, nombre, papel) = block(width: 100%, fill: luma(244), inset: 6pt, radius: 5pt,
  std.align(center)[#text(size: 17pt, eq) \ #text(size: 12pt, weight: "bold", nombre) \ #text(size: 12pt, fill: suave, papel)])
#grid(
  columns: 4 * (1fr,),
  column-gutter: 0.6em,
  compuerta($f = sigma(z_f)$, [forget gate], [cuánto conservar de $c_(t-1)$]),
  compuerta($i = sigma(z_i)$, [input gate], [cuánto escribir]),
  compuerta($g = tanh(z_g)$, [candidato], [qué escribir]),
  compuerta($o = sigma(z_o)$, [output gate], [cuánto mostrar en $h_t$]),
)
#v(0.2em)
#std.align(center, text(size: 13pt, fill: suave)[
  $z_k = W_k [h_(t-1), x_t] + b_k$ con pesos propios por compuerta, y $b_f = 1$ al iniciar. \
  $sigma(z) = 1 \/ (1 + e^(-z)) in (0, 1)$ actúa como interruptor y $tanh in (-1, 1)$ da el contenido.
])

== En la atención cada posición mira hacia atrás con pesos aprendidos

#grid(
  columns: (1.7fr, 1fr),
  align: horizon,
  lienzo(escala: 1.25cm, {
    import draw: *
    let fichas = ("s", "e", "r", "␣", "o", "␣", "n", "o")
    let q = 5
    let w = (0.05, 0.12, 0.08, 0.15, 0.25, 0.35)
    let x(j) = j * 1.35
    // Consultas arriba, claves abajo.
    content((-0.7, 3.2), text(size: 13pt, fill: suave)[query], anchor: "east")
    content((-0.7, 0.4), text(size: 13pt, fill: suave)[keys], anchor: "east")
    for j in range(8) {
      let futuro = j > q
      let relleno = if j == q { granate } else if futuro { luma(225) } else { luma(245) }
      rect((x(j) - 0.45, 2.8), (x(j) + 0.45, 3.6), fill: if j == q { rosa } else { luma(245) },
        stroke: 0.8pt + if j == q { granate } else { luma(160) }, radius: 0.1)
      content((x(j), 3.2), raw(fichas.at(j)))
      rect((x(j) - 0.45, 0), (x(j) + 0.45, 0.8), fill: if futuro { luma(220) } else { white },
        stroke: 0.8pt + luma(160), radius: 0.1)
      content((x(j), 0.4), text(fill: if futuro { luma(160) } else { gris }, raw(fichas.at(j))))
    }
    for j in range(q + 1) {
      line((x(q), 2.8), (x(j), 0.8), stroke: (w.at(j) * 22pt) + granate.transparentize(25%))
      content((x(j), -0.45), text(size: 13pt, fill: granate, str(w.at(j))))
    }
    for j in (6, 7) {
      content((x(j), -0.45), text(size: 13pt, fill: luma(150))[0])
    }
    content((x(6.5), 1.75), text(size: 13pt, fill: luma(140))[futuro \ oculto])
  }),
  [
    #std.align(center)[$ S = (Q K^T) / sqrt(d_k) + M $]
    #std.align(center)[$ A = "softmax"(S), quad O = A V $]
    #v(0.4em)
    #nota[El grosor de cada línea es el peso \ que la query da a esa key. \ Los pesos de una fila suman 1.]
  ],
)
#v(0.3em)
#nota[
  Dividir entre $sqrt(d_k)$ evita que la softmax se sature. \
  La causal mask $M$ vale $-infinity$ en las posiciones futuras, por eso su peso es 0.
]
#place(bottom + right, dy: -0.2em, text(size: 11pt, fill: suave)[Pesos ilustrativos])

== El Transformer usa cuatro cabezas de atención en paralelo

#grid(
  columns: (1.6fr, 1fr),
  column-gutter: 1em,
  align: horizon,
  lienzo(escala: 1.05cm, tam: 14pt, {
    import draw: *
    caja(0, 2.1, "x", [$X$ \ $n times 128$], w: 1.7, h: 1.6)
    let pesos = (
      (i, j) => if i == j { 0.9 } else { 0.1 / calc.max(i, 1) },
      (i, j) => if j == calc.max(i - 1, 0) { 0.9 } else { 0.1 / calc.max(i, 1) },
      (i, j) => if j == 0 { 0.85 } else { 0.15 / calc.max(i, 1) },
      (i, j) => 1 / (i + 1),
    )
    let nombres = ([diagonal], [anterior], [primera], [uniforme])
    caja(7.6, 2.3, "cat", [concatenar], w: 2.6, h: 1.2)
    for k in range(4) {
      let y0 = 5.4 - k * 1.8
      cuadricula(3.0, y0, 5, 5, t: 0.3,
        color: (i, j) => if j > i { luma(215) } else { granate.lighten(100% - (pesos.at(k))(i, j) * 95%) })
      content((4.75, y0 - 0.75), text(size: 13pt)[head #(k + 1)], anchor: "west")
      content((4.75, y0 - 1.15), text(size: 11pt, fill: suave, nombres.at(k)), anchor: "west")
      flecha("x.east", (2.95, y0 - 0.75))
      flecha((6.7, y0 - 0.75), "cat.west")
    }
    caja(10.8, 2.3, "wo", $W_O$, w: 1.2, h: 1.2, relleno: rosa)
    flecha("cat.east", "wo.west")
    content((5.3, -2.4), text(size: 13pt, fill: suave)[cada head usa $d_k = 128 \/ 4 = 32$])
  }),
  lienzo(escala: 1.0cm, tam: 14pt, {
    import draw: *
    let bloque(y, n, c, r) = caja(0, y, n, c, w: 3.6, h: if n == "mha" { 1.3 } else { 1.0 }, relleno: r)
    let cx = 1.8
    bloque(0, "ln1", [LayerNorm], luma(238))
    bloque(1.5, "mha", [Multi-head \ attention], rosa)
    opc((cx, 3.4), "s1", $+$)
    bloque(4.3, "ln2", [LayerNorm], luma(238))
    bloque(5.8, "ffn", [FFN con GELU], luma(238))
    opc((cx, 7.7), "s2", $+$)
    flecha((cx, -0.9), "ln1.south")
    flecha("ln1.north", "mha.south")
    flecha("mha.north", "s1.south")
    flecha("s1.north", "ln2.south")
    flecha("ln2.north", "ffn.south")
    flecha("ffn.north", "s2.south")
    flecha("s2.north", (cx, 8.8))
    // Atajos residuales.
    line((cx, -0.5), (4.3, -0.5), (4.3, 3.4), stroke: 1.2pt + granate)
    flecha((4.3, 3.4), "s1.east", color: granate, grosor: 1.2pt)
    line((cx, 3.9), (-0.7, 3.9), (-0.7, 7.7), stroke: 1.2pt + granate)
    flecha((-0.7, 7.7), "s2.west", color: granate, grosor: 1.2pt)
  }),
)
#nota[Las residual connections en granate dejan pasar el gradiente sin atenuarlo.]
#place(bottom + right, dy: -0.2em, text(size: 11pt, fill: suave)[Patrones de las heads ilustrativos])

// ─────────────────────────────────────────────────────────────────────
= Experimentación

== Configuración de los modelos de imágenes

#grid(
  columns: (1fr, 1fr),
  column-gutter: 0.8em,
  ficha([Perceptrón multicapa en MNIST],
    {
      pila(([$X$ \ 784], [Linear 512 \ ReLU], [Linear 256 \ ReLU], [Linear 10 \ softmax]))
      v(0.1em)
      std.align(center, text(size: 12pt, fill: suave)[$W^((1)), W^((2)), W^((3))$ de formas $(512, 784)$, $(256, 512)$ y $(10, 256)$])
    },
    hiper(
      ([Pérdida], [softmax y entropía cruzada, \ $L = -(1 \/ m) sum_i log hat(y)_(i, y_i)$]),
      ([Regularización], [Dropout con $p_"keep" = 0.8$ e inicialización He]),
      ([Optimizador], [AdamW, $eta = 10^(-3)$, $lambda = 10^(-4)$]),
      ([Planificador], [una época de calentamiento y coseno]),
      ([Entrenamiento], [lotes de 128, 15 épocas]),
      ([Parámetros], [535,818]),
    )),
  ficha([Red convolucional],
    pila(([imagen], [Conv 3×3 \ 16 canales], [Conv 3×3 \ 32 canales], [Linear \ 128], [Linear \ 10])),
    hiper(
      ([Pérdida], [la misma del perceptrón]),
      ([Cada bloque], [Conv, BatchNorm, ReLU y MaxPool]),
      ([Regularización], [Dropout con $p_"keep" = 0.7$]),
      ([Optimizador], [AdamW, $eta = 2 dot 10^(-3)$, $lambda = 10^(-4)$]),
      ([Planificador], [coseno, lotes de 64]),
      ([Épocas], [3 MNIST, 5 Fashion-MNIST, 10 CIFAR-10]),
      ([CIFAR-10], [20,000 imágenes con recorte y volteo]),
    )),
)
#fuente[`experiments/exp_mnist_mlp.py`, `experiments/exp_cnn.py`, `results/*.json`]

== La CNN supera al perceptrón con el 39 % de sus parámetros

#grid(
  columns: (1fr, 2.4fr),
  column-gutter: 1em,
  align: horizon,
  [
    #cifra([98.39 %], [perceptrón en MNIST \ con meta de 98 %])
    #v(0.8em)
    #cifra([98.89 %], [red convolucional \ en MNIST])
    #v(0.8em)
    #cifra([91.20 %], [red convolucional \ en Fashion-MNIST], size: 24pt)
  ],
  nb("nb_confusion_mlp_cnn.png"),
)
#fuente[`results/h1_mnist_mlp.json`, `results/exp_cnn_*.json`, `exposicion_dlcero.ipynb`]

== Configuración de los modelos secuenciales

#grid(
  columns: (1fr, 1fr),
  column-gutter: 0.8em,
  ficha([Serie de tiempo sintética],
    pila(([ventana \ de 30], [Linear \ 1 a 32], [RNN, LSTM \ o Transformer], [último \ paso], [Linear \ 32 a 1])),
    hiper(
      ([Datos], [dos ondas y ruido, 900 pasos de entrenamiento]),
      ([Transformer], [un bloque, 4 cabezas]),
      ([Optimizador], [AdamW, $eta = 3 dot 10^(-3)$, $lambda = 10^(-4)$]),
      ([Pérdida], [MSE, $L = (1 \/ 2m) sum_i (hat(y)_i - y_i)^2$]),
      ([Entrenamiento], [lotes de 32, 30 épocas]),
      ([Recorte], [norma máxima 1.0]),
      ([Parámetros], [2,177, 8,417 y 12,865]),
    )),
  ficha([Lenguaje por caracteres],
    pila(([carácter], [Embedding \ 128], [2 capas \ $d = 128$], [Linear al \ vocabulario])),
    hiper(
      ([Corpus], [_tiny Shakespeare_]),
      ([Modelos], [RNN, LSTM o Transformer]),
      ([Pérdida], [entropía cruzada, promedio por carácter]),
      ([Transformer], [4 cabezas por capa, FFN de $4d$]),
      ([Optimizador], [AdamW, $eta = 3 dot 10^(-3)$, $lambda = 10^(-2)$]),
      ([Planificador], [calentamiento de 50 pasos y coseno]),
      ([Entrenamiento], [lotes de 32 × 64 caracteres, 600 iteraciones]),
      ([Recorte], [norma máxima 1.0]),
    )),
)
#fuente[`exposicion_dlcero.ipynb`, `experiments/exp_char_lm.py`, `results/exp_char_*.json`]

== A 59 pasos la RNN casi no recibe gradiente y la LSTM conserva el 4 %

#grid(
  columns: (2.6fr, 1fr),
  column-gutter: 1em,
  align: horizon,
  img("exp_bptt_gradiente.png"),
  [
    #cifra([10⁻²⁰], [fracción del gradiente \ que llega en la RNN])
    #v(1em)
    #cifra([4 %], [fracción del gradiente \ que llega en la LSTM])
  ],
)
#fuente[`results/exp_bptt_gradiente.json`]

== En un pronóstico de 150 pasos la RNN se desvía de la serie

#grid(
  columns: (2.6fr, 1fr),
  column-gutter: 1em,
  align: horizon,
  nb("nb_pronostico_150.png"),
  [
    #cifra([0.830], [MSE de la RNN], size: 26pt)
    #v(0.5em)
    #cifra([0.177], [MSE de la LSTM], size: 26pt)
    #v(0.5em)
    #cifra([0.037], [MSE del Transformer], size: 26pt)
  ],
)
#v(0.4em)
#nota[Tras 30 valores reales, cada modelo usa sus propias predicciones.]
#fuente[`exposicion_dlcero.ipynb`, serie sintética]

== En _tiny Shakespeare_ los tres modelos quedan cerca tras 600 iteraciones

#nb("nb_char_lm.png", width: 88%)
#cifras(
  ([2.82], [bits por carácter, RNN]),
  ([3.05], [bits por carácter, LSTM]),
  ([2.84], [bits por carácter, Transformer]),
)
#nota[Con un entrenamiento tan corto la LSTM todavía no aprovecha su memoria.]
#fuente[`results/exp_char_*.json`]

== Otros resultados también coinciden con la teoría

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 0.8em,
  tarjeta([Inicialización en 50 capas], [#text(size: 24pt, weight: "bold", fill: granate)[χ = 1] \ #text(size: 15pt, fill: suave)[solo con la inicialización de He \ la varianza se mantiene]]),
  tarjeta([Adam con el mismo λ], [#text(size: 24pt, weight: "bold", fill: granate)[94.73 % \ y 97.69 %] \ #text(size: 15pt, fill: suave)[con L2 acoplado y con AdamW]]),
  tarjeta([MNIST con 2,000 ejemplos], [#text(size: 24pt, weight: "bold", fill: granate)[6.95 → 2.05] \ #text(size: 15pt, fill: suave)[puntos de brecha al sumar \ aumento de datos y regularización]]),
)
#fuente[`results/exp_varianza.json`, `exp_optimizadores_mnist.json`, `exp_regularizacion.json`]

// ─────────────────────────────────────────────────────────────────────
= Conclusiones

== Conclusiones

#std.align(center, block(width: 85%, std.align(left)[
  #set par(spacing: 1.1em)
  Implementamos 25 módulos en NumPy y todos pasan la verificación numérica.

  La verificación encontró un error en la LSTM que el entrenamiento no dejaba ver.

  Los experimentos reproducen el desvanecimiento del gradiente en la RNN, la diferencia entre L2 y AdamW y la ventaja de la convolución.

  #text(fill: suave)[No llegamos a observar la explosión del gradiente, y en _tiny Shakespeare_ la LSTM no superó a la RNN en 600 iteraciones.]
]))

#focus-slide[
  ¿Preguntas?
]
