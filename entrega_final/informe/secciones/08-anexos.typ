#import "../../comun/estilo.typ": *

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: (..n) => if n.pos().len() == 1 { "Anexo " + numbering("A", ..n) } else { numbering("A.1.", ..n) }, supplement: none)

= Verificación numérica de los módulos (hito H2) <anexo-a>

La tabla de este anexo se construye al compilar el documento a partir de `results/gradcheck.md`, archivo que genera el script `reporte_gradcheck.py` en float64, con h = 10⁻⁵ y semilla fija (Ec. 14), de modo que el informe no contiene ninguna cifra de H2 copiada a mano. Cada fila corresponde a un módulo, una pérdida o una red completa, y la columna de tensores cuenta los parámetros y entradas verificados, 83 en total.

#{
  // Filas de la tabla Markdown generada: se omiten la cabecera y el separador.
  let lineas = read("/results/gradcheck.md").split("\n").filter(l => l.starts-with("| ") and not l.starts-with("| Módulo"))
  let filas = lineas.map(l => {
    let c = l.split("|").slice(1, -1).map(s => s.trim())
    // c: módulo, derivación, tensores, estado, margen, r, abs, nota
    let estado = c.at(3).replace("✔ ", "")
    let nota = c.at(7).replace("block.layers.0.fn.sub.layers.0.", "…").replace("bajo resolución", "bajo resol.")
    (c.at(0), c.at(1), c.at(2), estado, c.at(4), c.at(5), c.at(6), nota)
  })
  tabla(
    [Hito H2. Verificación numérica de cada módulo en float64 con h = 10⁻⁵ (Ec. 14), leída de `results/gradcheck.md`.],
    columns: (auto, auto, auto, auto, auto, auto, auto, 1fr),
    align: (left, left, right, center, right, right, right, left),
    size: 8pt,
    [*Módulo*], [*Derivación*], [*Tens.*], [*Estado*], [*Margen máx.*], [*Máx. r (Ec. 14 pura)*], [*Máx. |g − ĝ|*], [*Nota*],
    ..filas.flatten().map(x => [#x]),
  )
}

Para cada elemento, el margen se define como |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol), es decir, como el error observado dividido entre la tolerancia admitida, que suma la tolerancia relativa de la Ec. 14 y una tolerancia absoluta de redondeo, atol = 2ε·max(M, 1)/h, con M = Σ|f(X)·G| para los módulos y M = |L| para las pérdidas. La columna correspondiente informa el máximo sobre los elementos concluyentes de cada módulo, de modo que un valor menor que 1 indica que el módulo aprueba y, cuanto más se acerca a 1, menor es su holgura. La columna del error relativo puro, en cambio, no incluye la tolerancia de redondeo y por eso puede superar 10⁻⁷ en elementos con gradientes muy pequeños.

Los tres tensores inconclusos corresponden al sesgo de la proyección de claves de la atención (`Wk.b`), cuyo gradiente es exactamente cero porque la softmax es invariante a sumar una constante por fila. Como no hay nada que medir, una prueba aparte verifica que ese gradiente es menor que 10⁻¹². La columna de notas señala, además, los elementos individuales que quedan bajo la resolución numérica en ReLU, Dropout y MaxPool2d, aunque esos tensores aprueban porque el resto de sus elementos es concluyente.

La tabla puede regenerarse con `uv run python experiments/reporte_gradcheck.py`, cuya salida es determinista.

= Bitácora de depuración (resumen) <anexo-b>

El registro completo, disponible en `docs/BITACORA_DEPURACION.md`, documenta los errores que aparecieron al pasar de la teoría al código, junto con la forma en que se detectaron y se corrigieron. Los cinco primeros casos surgieron de la propia verificación numérica o de su uso, mientras que los quince restantes los encontraron las pruebas de casos límite, dado que la verificación numérica solo comprueba que el paso hacia atrás es la derivada del paso hacia adelante con entradas normales.

Los casos se agrupan a continuación según su naturaleza, conservando la numeración del registro original.

== Error en una propagación hacia atrás (caso 1)

En la LSTM, la verificación numérica arrojó un error relativo cercano a 1.9 en los pesos, el sesgo y la entrada, incluso con un único paso temporal. La causa era que las derivadas de la celda respecto de la compuerta de entrada y del candidato estaban intercambiadas, pues el código calculaba `di = dc*i` y `dg = dc*g` cuando, por la Ec. 27, debía calcular `di = dc*g` y `dg = dc*i`. El análisis completo se presenta en la @sec:lstm.

== Correcciones del propio verificador (casos 2 a 4 y 12 a 14)

En el caso 2, el sesgo de la proyección de claves de la atención parecía fallar con un error relativo de 4·10⁻³, aunque la diferencia absoluta era de apenas 4·10⁻¹¹. No se trataba de un error, sino de un gradiente exactamente nulo por la invariancia de la softmax, de modo que la Ec. 14 dividía ruido entre su piso de 10⁻⁸; desde entonces, ese tensor se informa como inconcluso y se verifica aparte. En el caso 3, BatchNorm y LayerNorm mostraban un error relativo cercano a 10⁻³ en un elemento cuyo gradiente valía 7·10⁻⁷, para el cual el redondeo de la diferencia centrada (unos 4·10⁻⁹) superaba la discrepancia observada (1.1·10⁻⁹), lo que llevó a introducir una tolerancia absoluta de redondeo. El primer intento de esa tolerancia, sin embargo, usaba un piso fijo de 10⁻⁹ que ocultaba diferencias medibles y daba un error nulo en todos los módulos, por lo que se eliminó (caso 4).

Más adelante se descubrió que esa tolerancia permitía aprobar una propagación hacia atrás nula para f(x) = x + 10¹², porque contaba como exacta cualquier diferencia inferior a atol; la solución fue introducir los tres estados de resultado (caso 12). Tras ese cambio, el sesgo de las claves llegó a fallar, porque calcular atol con |L| subestima el redondeo cuando la pérdida de prueba tiene cancelaciones, y por ello se pasó a usar la masa Σ|f·G| y a informar el margen (caso 13). Por último, la verificación del _dropout_ sin congelar su máscara daba errores cercanos a 1, BatchNorm modificaba su varianza acumulada durante la verificación y los parámetros en float32 producían errores de 1.4·10⁻³, problemas que se resolvieron con un contexto que congela las máscaras, restaura el estado y exige float64 (caso 14).

== Errores de las pruebas (casos 5 y 11)

Dos de los casos fueron errores de las propias pruebas y no del framework. En el caso 5, la prueba de una red convolucional de extremo a extremo fallaba porque suponía una salida de 2 × 2 cuando las dimensiones daban 1 × 1, y bastó con corregir el tamaño de la capa densa. En el caso 11, una prueba con un desplazamiento de 10¹⁶ fallaba con cualquier implementación, ya que 10¹⁶ + 1 no es representable en float64, y se limitó el desplazamiento a 10¹².

== Errores de formas y de estado (casos 6, 8, 9 y 15 a 18 y 20)

Varios errores se debían al _broadcasting_ silencioso de NumPy. La entropía cruzada binaria con predicciones de forma (4, 1) y etiquetas de forma (4) producía un gradiente de 4 × 4 sin ningún aviso (caso 6), la carga de parámetros aceptaba un sesgo de forma incorrecta y lo replicaba (caso 9), y la conexión residual sumaba tensores de formas distintas (caso 20); en los tres casos, la solución fue exigir formas idénticas. Otros errores tenían que ver con el estado y los modos. BatchNorm leía el modo en el paso hacia atrás y anulaba su varianza acumulada con lotes de un solo ejemplo (caso 8), y la función de evaluación dejaba el modelo en modo de entrenamiento y la parada temprana vigilaba una métrica fija (caso 16). Completan el grupo una exactitud del 400 % en la clasificación por tokens, causada por dividir los aciertos de m·T tokens entre m secuencias (caso 15), un generador de secuencias de caracteres que nunca elegía el último inicio válido (caso 17) y una normalización de CIFAR-10 que incluía las imágenes de validación (caso 18).

== Errores de estabilidad numérica (casos 7, 10 y 19)

El último grupo reúne errores que solo aparecen con valores extremos. La entropía cruzada devolvía una pérdida nula para logits iguales a [10¹⁶, 10¹⁶] por la cancelación en LSE(z) − yᵀz, lo que se resolvió centrando los logits (caso 7). La sigmoide, calculada a través de tanh, se anulaba en z = −40 y pasó a evaluarse por ramas (caso 10). Por último, las derivadas de la sigmoide y de tanh se redondeaban a cero para argumentos grandes, la GELU devolvía −0 en z = −10 y ReLU producía NaN con −∞, errores que se corrigieron con las formas estables descritas en la @sec:diseno (caso 19).

En síntesis, de los veinte casos solo el primero es un error en la propagación hacia atrás de una capa detectado por la verificación numérica, mientras que los demás corrigen el verificador, las pruebas o errores que la verificación numérica no puede detectar. Cabe advertir que las cifras de los casos 2 y 12 provienen de la primera versión del verificador, y aunque con la versión vigente los valores cambian (por ejemplo, el error relativo del sesgo de las claves pasa a 8.9·10⁻³), la conclusión se mantiene.
