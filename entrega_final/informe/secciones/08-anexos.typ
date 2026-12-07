#import "../../comun/estilo.typ": *

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: (..n) => if n.pos().len() == 1 { "Anexo " + numbering("A", ..n) } else { numbering("A.1.", ..n) }, supplement: none)

= Verificación numérica de los módulos (hito H2) <anexo-a>

La tabla se construye al compilar a partir de `results/gradcheck.md`, que genera `experiments/reporte_gradcheck.py` con `manual_seed(1234)`, en float64 y con h = 10⁻⁵ (Ec. 14). Así, el informe no contiene ninguna cifra de H2 copiada a mano. Cada fila es un módulo, una pérdida o una red completa; «Tensores» cuenta los tensores verificados (parámetros y entrada), 83 en total.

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
    [Hito H2: _gradient checking_ de cada módulo (float64, h = 10⁻⁵, Ec. 14), leído de `results/gradcheck.md`.],
    columns: (auto, auto, auto, auto, auto, auto, auto, 1fr),
    align: (left, left, right, center, right, right, right, left),
    size: 8pt,
    [*Módulo*], [*Derivación*], [*Tens.*], [*Estado*], [*Margen máx*], [*Máx r (Ec. 14 pura)*], [*Máx |g − ĝ|*], [*Nota*],
    ..filas.flatten().map(x => [#x]),
  )
}

*Cómo leer la columna «margen máx».* Para cada elemento, el margen es |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol): el error observado dividido entre la tolerancia admitida, que es la relativa de la Ec. 14 más una tolerancia absoluta de redondeo, atol = 2ε·max(M, 1)/h, con M = Σ|f(X)·G| (o |L| para las pérdidas). La columna da el máximo sobre los elementos concluyentes del módulo. *Menor que 1 aprueba*; cuanto más cerca de 1, menos holgura. La columna «máx r» es el error relativo sin ajuste: puede superar 10⁻⁷ en elementos con |g| pequeño, donde domina el redondeo.

*Tensores inconclusos.* Los tres son el sesgo de W_K de la atención (`Wk.b`), cuyo gradiente es exactamente 0 porque la softmax es invariante a sumar una constante por fila: no hay nada que medir, y un test aparte verifica |g| < 10⁻¹² (`tests/test_gradcheck.py`). La columna «Nota» lista además los elementos sueltos bajo resolución (g = ĝ ≈ 0) de ReLU, Dropout y MaxPool2d; esos tensores quedan en PASS porque el resto de sus elementos es concluyente.

*Reproducción.* `uv run python experiments/reporte_gradcheck.py` regenera la tabla, y la salida es determinista.

= Bitácora de depuración (resumen) <anexo-b>

El registro completo está en `docs/BITACORA_DEPURACION.md`. Documenta los errores que aparecieron al pasar de la teoría al código, cómo se detectaron y cómo se corrigieron. Los casos 1–5 salieron del propio _gradient checking_ o de su uso. Los casos 6–20 los encontraron las pruebas de casos límite (`tests/test_casos_limite.py` y `tests/test_casos_limite_2.py`), porque el _gradient checking_ solo prueba que `backward` es la derivada de `forward` con entradas normales.

#tabla(
  [Los 20 casos de la bitácora de depuración.],
  columns: (auto, auto, 1fr, 1fr, 1fr),
  align: (right, left, left, left, left),
  size: 8pt,
  [*\#*], [*Módulo*], [*Síntoma*], [*Causa*], [*Corrección*],
  [1], [LSTM], [Error relativo ≈ 1.9 en W, b y la entrada, incluso con T = 1], [Derivadas de la celda intercambiadas: `di = dc*i`, `dg = dc*g` (por la Ec. 27, ∂c/∂i = g y ∂c/∂g = i)], [`di, dg = dc*g, dc*i`],
  [2], [gradcheck], [`Wk.b` de la atención falla con r ≈ 4·10⁻³, pero |g − ĝ| ≈ 4·10⁻¹¹], [No era un error: ∂L/∂b_K = 0 por la invariancia de la softmax; la Ec. 14 divide ruido entre el piso 10⁻⁸], [Se informa como inconcluso y se verifica aparte],
  [3], [gradcheck], [BatchNorm/LayerNorm: r ≈ 10⁻³ en un elemento], [g ≈ 7·10⁻⁷: el redondeo (≈ 4·10⁻⁹) supera |g − ĝ| = 1.1·10⁻⁹], [Tolerancia absoluta de redondeo],
  [4], [gradcheck], [El primer ajuste daba 0.0 en todos los módulos], [Un piso fijo atol = 10⁻⁹ ocultaba diferencias medibles], [Se eliminó el piso fijo],
  [5], [tests], [`ValueError` en la CNN de extremo a extremo], [Error del test: la salida era 1×1, no 2×2], [`Linear(4·1·1, 3)`],
  [6], [BCE], [z (4,1) e y (4,) dan un gradiente (4,4), sin error], [_Broadcasting_ silencioso], [Formas iguales obligatorias (también en MSE)],
  [7], [CE], [Logits [10¹⁶, 10¹⁶] dan pérdida 0 en vez de ln 2], [Cancelación catastrófica en LSE(z) − yᵀz], [Centrar los logits],
  [8], [BatchNorm], [dx distinto si se llama `eval()` entre forward y backward; con m = 1, `running_var` → 0], [Modo leído en el backward; varianza de un solo valor], [Modo en la caché; `ValueError` con m = 1],
  [9], [`core.py`], [`b` de forma (1,) cargado como [7, 7]], [_Broadcasting_ en `load_state_dict`], [Forma exacta obligatoria],
  [10], [LSTM/BCE], [σ(−40) = 0], [Sigmoide calculada vía tanh], [Sigmoide estable por ramas],
  [11], [tests], [Una prueba con desplazamiento de 10¹⁶ fallaba siempre], [`1e16 + 1` no es representable en float64], [Desplazamiento ≤ 10¹²],
  [12], [gradcheck], [Aprobaba un backward nulo de f(x) = x + 10¹²], [Contaba como exacta toda diferencia bajo atol], [Tres estados: PASS, FAIL e INCONCLUSIVE],
  [13], [gradcheck], [`Wk.b` daba FAIL tras el cambio 12], [atol = 2ε|L|/h subestima el redondeo si L tiene cancelaciones], [atol con M = Σ|f·G|; se informa el margen],
  [14], [gradcheck], [Dropout sin congelar daba error ≈ 1; BN cambiaba `running_var`; float32 daba r ≈ 1.4·10⁻³], [Máscara nueva en cada forward; buffers no restaurados; precisión mezclada], [Contexto `_Frozen`; `TypeError` si no es float64],
  [15], [`train.py`], [Exactitud de 400 % en clasificación por tokens], [Aciertos de m·T tokens divididos entre m], [Dividir entre el número de etiquetas],
  [16], [`train.py`], [`evaluate()` dejaba el modelo en `train()`; la parada temprana vigilaba la métrica equivocada], [Modo no restaurado; métrica fija], [`try/finally`; parámetro `monitor`],
  [17], [`data.py`], [`char_batches` nunca elegía el último inicio válido], [Extremo exclusivo N − T − 1 en vez de N − T], [`integers(0, N − T)`],
  [18], [CIFAR-10], [La normalización incluía las imágenes de validación], [Normalización antes de separar], [Separar antes de estimar],
  [19], [Activaciones], [σ′(40) = 0, tanh′(20) = 0, GELU(−10) = −0, ReLU(−∞) = NaN], [Cancelaciones y −∞·0], [Formas estables (@sec:diseno)],
  [20], [`Residual`], [`Residual(Linear(4,1))` sumaba (3,1) a (3,4) sin error], [_Broadcasting_ en el atajo], [Formas iguales obligatorias],
)

*Lectura.* Solo el caso 1 es un error del `backward` de una capa hallado por el _gradient checking_. Los casos 2–4 y 12–14 corrigen o precisan el propio verificador; los casos 5 y 11 son errores de los tests; y los casos 6–10 y 15–20 son errores de formas, estado, modos, estabilidad numérica o datos, que el _gradient checking_ no puede ver. Las cifras de los casos 2 y 12 son de la primera versión del verificador; con la versión vigente cambian los valores (por ejemplo, r = 8.9·10⁻³ para `Wk.b`), pero no la conclusión.
