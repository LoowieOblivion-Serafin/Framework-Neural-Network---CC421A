// Informe final del proyecto (CC421A). Compilar desde entrega_final/:
//   typst compile --root .. informe/informe.typ informe/informe.pdf
#import "../comun/lib.typ": report
#import "../comun/meta.typ": *

#show: doc => report(
  title: "Informe Final del Proyecto",
  subtitle: [_dlcero_: un framework de redes neuronales desde cero en NumPy, con verificación numérica de cada retropropagación],
  authors: autores,
  curso: curso,
  profesor: profesor,
  lang: "es",
  font: "Libertinus Serif",
  font-size: 11pt,
  table-of-contents: true,
  table-of-figures: true,
  table-of-tables: true,
  footer-note: curso,
  cover-image: image("../comun/fc_logo.png", width: 50%),
  date: fecha,
  doc,
)

#set enum(numbering: "(i.)")
#set heading(numbering: "1.1.1. ")
#show raw.where(block: false): set text(size: 0.92em)
#set par(first-line-indent: 1.5em, spacing: 0.9em)
#show figure.where(kind: table): set figure.caption(position: top)

#include "secciones/00-resumen.typ"
#include "secciones/01-introduccion.typ"
#include "secciones/02-diseno-verificacion.typ"
#include "secciones/03-inicializacion-recurrentes-regularizacion.typ"
#include "secciones/04-optimizadores-atencion.typ"
#include "secciones/05-convolucion-resultados.typ"
#include "secciones/06-limitaciones.typ"
#include "secciones/07-conclusiones.typ"

#bibliography("../comun/refs.bib", title: "Referencias", style: "ieee")

#include "secciones/08-anexos.typ"
