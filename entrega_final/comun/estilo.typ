// Utilidades compartidas por el informe y las notas.

// Tabla de tres filetes (estilo libro) dentro de una figura numerada.
// Uso: #tabla([Pie], columns: 3, align: (left, right, right), [*A*], [*B*], [*C*], ..celdas)
// `encabezado` indica cuántas celdas forman la fila de cabecera (= número de columnas).
#let tabla(caption, columns: 2, align: left, size: 9.5pt, ..celdas) = {
  let n = if type(columns) == int { columns } else { columns.len() }
  let todas = celdas.pos()
  let cab = todas.slice(0, n)
  let cuerpo = todas.slice(n)
  figure(
    kind: table,
    caption: caption,
    {
      set text(size: size)
      set par(justify: false)
      table(
        columns: columns,
        align: align,
        stroke: none,
        inset: (x: 5pt, y: 3.5pt),
        table.hline(stroke: 0.8pt),
        table.header(..cab),
        table.hline(stroke: 0.5pt),
        ..cuerpo,
        table.hline(stroke: 0.8pt),
      )
    },
  )
}

// Figura desde results/figures (rutas relativas a la raíz del repositorio: compilar con --root ..).
#let fig(archivo, caption, width: 90%) = figure(
  image("/results/figures/" + archivo, width: width),
  caption: caption,
)

// Recuadro para notas o advertencias.
#let nota(body) = block(
  width: 100%,
  inset: 8pt,
  radius: 3pt,
  fill: luma(245),
  stroke: (left: 2pt + luma(140)),
  body,
)
