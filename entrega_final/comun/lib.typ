// Pie de figura con versión corta para los índices de figuras y de tablas:
// `caption: flex-caption[Pie corto][Pie completo]`.
#let in-outline = state("in-outline", false)
#let flex-caption(short, long) = context if in-outline.get() { short } else { long }

#let report(
  title: "A Report Template",
  subtitle: "",
  authors: (
    (
      name: "Ángel Aarón Flores Alberca",
      student-code: "20221346A",
      email: "a.flores.a@uni.pe",
    ),
  ),
  font: "",
  footer-note: "",
  font-size: 11pt,
  lang: "es",
  date: "",
  curso: "Nombre del curso (Código del curso)",
  profesor: "Nombre del profesor y grado",
  sans: true,
  cover-image: none,
  paper: "a4",
  line-spacing: 1,
  table-of-contents: true,
  table-of-figures: false,
  table-of-tables: true,
  // Sección de notación (contenido) que se coloca tras los índices, sin numerar.
  notation: none,
  notation-title: "Notación",
  doc,
) = {
  // metadata
  set document(title: title, author: authors.map(a => a.name))

  set text(
    font: if (font != "") {
      font
    } else {
      if sans { "Liberation Sans" } else { "Libertinus Serif" }
    },
    size: font-size,
    lang: lang,

    ligatures: false,
  )

  // COVER

  set page(
    numbering: none,
    paper: paper,
  )

  set par(
    //first-line-indent: (amount: 0.5in, all: true),
    justify: true,
    leading: line-spacing * 0.65em,
    spacing: 0.65em,
    linebreaks: "optimized",
  )

  set block(spacing: 1.2em)

  set heading(numbering: "1.")
  set math.equation(numbering: "(1)")
  set figure(numbering: "(1)")

  show heading: set block(below: 1em)

  // Paginación: figuras, tablas y bloques de código nunca se parten entre páginas;
  // los títulos quedan pegados al contenido que los sigue.
  show figure: set block(breakable: false)
  show table: set block(breakable: false)
  show raw.where(block: true): set block(breakable: false)
  show heading: set block(sticky: true)

  if cover-image != none {
    align(top + left)[
      #cover-image
    ]
  }

  align(horizon + center)[
    #text(24pt, title, weight: "bold")
    #v(0.3em)
    #text(16pt, subtitle, weight: "regular")
  ]

  v(6em, weak: true)
  align(horizon + center)[
    #text(size: 15pt, weight: "bold")[
      #curso\
    ]
    #text(size: 13pt)[
      Escuela de Ciencias de la Computación\
      #profesor
    ]
  ]

  v(10em, weak: true)
  align(horizon + center)[
    #text(weight: "semibold")[
      #grid(
        columns: (7cm, 2cm, 5cm),
        column-gutter: 0.5cm,
        row-gutter: 0.6em,
        ..authors
          .map(a => if a.student-code != none {
            (
              align(left, a.name),
              align(center, a.student-code),
              align(right, a.email),
            )
          } else {
            (grid.cell(colspan: 3, align: center, a.name),)
          })
          .flatten()
      )
    ]
  ]

  if date != "" [#align(center + bottom)[#text(date)]]

  pagebreak()

  // OTHER PAGES

  set footnote.entry(separator: none)
  show footnote.entry: set text(size: 0.8em, fill: rgb(0, 0, 0, 80%))

  let footer = context [
    #line(length: 100%)
    #set text(0.8em)

    #grid(
      columns: (1fr, auto),
      align: (horizon + left, horizon + right),

      text(fill: rgb(0, 0, 0, 60%))[#footer-note], counter(page).display(),
    )

  ]

  set page(
    footer: footer,
  )

  // TABLE OF CONTENTS
  if table-of-contents == true {
    {
      set par(first-line-indent: 0pt)

      show outline.entry.where(level: 1): it => {
        v(1em, weak: true)
        strong(it)
      }

      outline(title: [Índice #v(1em)], indent: auto)

      pagebreak()
    }
  }

  // ÍNDICES DE FIGURAS Y DE TABLAS
  // Versión compacta: letra más pequeña, entradas juntas y ambos índices
  // en la misma página (si caben).
  if table-of-figures or table-of-tables {
    {
      in-outline.update(true)
      set par(first-line-indent: 0pt, spacing: 0.5em)
      set text(size: 0.9em)
      show outline.entry: set block(spacing: 0.5em)
      show heading: set text(size: 1.15em)

      if table-of-figures {
        outline(
          title: [Índice de figuras #v(0.4em)],
          target: figure.where(kind: image),
          indent: auto,
        )
      }
      if table-of-figures and table-of-tables { v(1.5em) }
      if table-of-tables {
        outline(
          title: [Índice de tablas #v(0.4em)],
          target: figure.where(kind: table),
          indent: auto,
        )
      }
      in-outline.update(false)
    }

    pagebreak()
  }

  // NOTACIÓN
  if notation != none {
    {
      set heading(numbering: none)
      set math.equation(numbering: none)
      heading(level: 1, notation-title)
      notation
    }

    pagebreak()
  }

  doc
}
