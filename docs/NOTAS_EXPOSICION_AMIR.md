# Notas para la exposición (Amir): núcleo, verificación, H1 y H2, y moderación

Apuntes para el bloque **0:00–5:00** y para moderar las preguntas. Las referencias son `archivo:línea` del código actual (verificadas el 6 de diciembre). Toda cifra lleva su fuente; las que salen de una ejecución mía (sección 3) llevan el comando para repetirla.

Comandos: se ejecutan desde la raíz del repo con `uv run ...`. Todos los bloques `uv run python -c "..."` de este archivo funcionan igual en zsh y en fish (probados en ambos; no usan `$` ni heredocs).

## 0. Cifras que vas a decir en voz alta

| Cifra | Valor | Fuente |
|---|---|---|
| Tests | 110 (39 gradcheck + 25 componentes + 17 + 29 casos límite) | `uv run pytest --collect-only -q tests` |
| H1: exactitud de test, MLP en MNIST | 98.39 % (≥ 98 % exigido) | `results/h1_mnist_mlp.json`, campo `test_acc` |
| H1: parámetros del MLP | 535 818 (784-512-256-10) | mismo JSON, campo `n_params` |
| H2: módulos / tensores / FAIL | 25 módulos PASS, 83 tensores, 0 FAIL | `results/gradcheck.md` y `results/gradcheck.json` |
| H2: tensores inconclusos | 3, todos `Wk.b` de atención (gradiente 0 por estructura) | `results/gradcheck.json` |
| H2: margen máximo | 0.35 (`BatchNorm2d`, entrada); debe ser < 1 | `results/gradcheck.json`, campo `margin` |
| Controles negativos | `BuggyTanh` margen 8.5·10⁶; `BuggyLinear` margen 1.0·10⁴ | sección 3 (b) |
| Cross-entropy con logits [10¹⁶, 10¹⁶] | fusionada: 0.6931 = ln 2; sin centrar: 0.0; softmax ingenuo: nan | sección 3 (a) |
| Bug de la LSTM | error relativo 1.91 en la entrada con T = 1 | sección 3 (d) |

Aviso sobre H1: `results/h1_mnist_mlp.json` se volvió a generar hoy y la exactitud cambió respecto al commit (98.45 % en HEAD, 98.39 % en la corrida actual, misma semilla 0). H1 no es reproducible bit a bit entre corridas; la Tarea ya lo prevé ("usa la tuya"). Di la cifra del JSON que se entregue, y si alguien pregunta: "varía en la tercera cifra entre corridas; el criterio es ≥ 98 %". Causa probable: orden de las reducciones paralelas de BLAS (no lo verifiqué).

---

## 1. Guion cronometrado 0:00–5:00

### 1.1 Resumen

| Min | Diap. | Título | Figura / tabla de `results/` |
|---|---|---|---|
| 0:00–0:40 | 1 | Por qué construirlo desde cero | Tabla 2 del avance (cuatro maneras de obtener el gradiente), captura de la p. 13 |
| 0:40–1:40 | 2 | Diseño: `Module`, `Parameter`, `Sequential`, pérdidas, `fit` | Diagrama del contrato (sección 1.2) + tabla "de la teoría al código" del `README.md` |
| 1:40–2:30 | 3 | Backward = VJP; capa densa; softmax + CE fusionada | Ec. 5, Tabla 4 y Prop. 1, junto a `dlcero/nn/linear.py:31-38` |
| 2:30–3:40 | 4 | Gradient checking (Ec. 14) | Fórmula, los tres estados y (opcional) la mini-demo |
| 3:40–4:20 | 5 | H2: 25 de 25 módulos | `results/gradcheck.md` (filas clave) |
| 4:20–5:00 | 6 | H1: MLP en MNIST y puente a Álvaro | `results/figures/h1_mnist_mlp_curvas.png` |

Filas de `gradcheck.md` que conviene recortar para la diapositiva 5: Linear, BatchNorm2d (margen más alto, 0.35), LSTM (BPTT), MHA causal (con su nota de `Wk.b` inconcluso), TransformerBlock pre-LN, Softmax + CE y CNN completa + CE. Toda la tabla no cabe legible.

Diagrama para la diapositiva 2 (dibújalo con cajas):

```
x ──forward──► capa ──► y          forward: calcula y GUARDA UNA caché
x ◄─backward── capa ◄── dL/dy      backward: devuelve dL/dx = Jᵀ·dL/dy   (VJP, Ec. 5)
                  └─► Parameter.grad += dL/dθ                          (fan-out: +=)
Sequential: forward en orden; backward en orden inverso
```

### 1.2 Texto por diapositiva

El texto está pensado para ~135 palabras por minuto. Es un guion para hablar, no para leer.

Presupuesto medido (palabras por diapositiva; tiempo a 135 palabras por minuto): D1 94 (42 s), D2 113 (50 s), D3 117 (52 s), D4 145 (65 s), D5 90 (40 s), D6 94 (42 s). Total 653 palabras, unos 4:50 **sin demo**: te quedan ~10 s de holgura. **Con demo de 35 s no cabe entero.** Versión con demo: en la D4 quita la última oración (los controles negativos los muestra la demo; la D4 baja a ~48 s) y en la D5 di solo: "Hito H2: los 25 módulos pasan, 83 tensores y ninguno falla; el peor margen es 0.35, y los tres inconclusos son los sesgos de la clave en atención, con gradiente cero por estructura. Este verificador encontró el error de la LSTM que cuenta Álvaro." (≈ 45 palabras, 20 s). Con eso el bloque queda en ≈ 4:50; si en el ensayo pasa de 5:00, la demo es lo primero que se va.

**Diapositiva 1 (0:00–0:40). Por qué construirlo desde cero.**

> Hoy las bibliotecas de aprendizaje profundo nos dan el gradiente de cualquier pérdida con una sola instrucción. Esa comodidad oculta justo lo que queremos entender: por qué una inicialización funciona y otra no, qué hace de verdad un optimizador, qué ocurre dentro de un backward. Por eso construimos *dlcero*: un framework de redes neuronales desde cero, solo con NumPy, sin bibliotecas de deep learning ni de diferenciación automática. Cada backward está derivado a mano y verificado numéricamente. Yo les cuento el núcleo y cómo sabemos que es correcto; mis compañeros, lo que construimos encima.

Muestra: la Tabla 2 del avance. De las cuatro maneras de obtener derivadas, el proyecto combina tres: derivación manual, organizada como el modo inverso de la diferenciación automática (la capa es la unidad), y verificada con diferencias finitas (avance, Sec. 1.3). La simbólica no se usa.

**Diapositiva 2 (0:40–1:40). Diseño.**

> El diseño cabe en una idea: todo es un `Module` con dos métodos. `forward` calcula y guarda en caché lo que el backward va a necesitar. `backward` recibe el gradiente de la salida, devuelve el gradiente de la entrada y acumula con más-igual el gradiente de cada parámetro. Los parámetros viven en `Parameter`, con su `grad`. `Sequential` encadena capas y recorre el backward en orden inverso. Las pérdidas no son módulos: devuelven un escalar y su backward da el gradiente respecto de los logits. Y `fit` es el Algoritmo 1 del avance: cero gradientes, forward, pérdida, backward, penalización, recorte, paso del optimizador. Convención: cada fila es un ejemplo. Todo respaldado por 110 pruebas.

Muestra: el diagrama y la tabla de archivos (`core.py`, `nn/`, `losses.py`, `optim.py`, `train.py`, `utils/gradcheck.py`).

**Diapositiva 3 (1:40–2:30). Backward, capa densa y pérdida fusionada.**

> La regla de la cadena en modo inverso es la Ecuación 5: el gradiente de la entrada es Jacobiano transpuesto por el gradiente de la salida, y nunca formamos el Jacobiano. En la capa densa, con filas como ejemplos, dW es Delta transpuesta por A, db es la suma de Delta sobre el lote y dA es Delta por W. Son dos productos de matrices, por eso el backward cuesta casi el doble que el forward. Y para clasificar fusionamos softmax con entropía cruzada: la Proposición 1 dice que el gradiente es softmax de z menos y. Además centramos los logits: con logits de diez a la dieciséis, la pérdida daba cero en lugar de ln 2.

Muestra: la Tabla 4 del avance (p. 17) al lado de las líneas de `linear.py`, y la Prop. 1.

**Diapositiva 4 (2:30–3:40). Gradient checking.**

> ¿Cómo sabemos que un backward escrito a mano es correcto? Un error de signo o de índice no impide que la red entrene, así que hay que medirlo. Es el gradient checking, Ecuación 14: comparamos el gradiente analítico con la diferencia centrada, cuyo error es de orden h al cuadrado, en float64 y con h igual a diez a la menos cinco. Cada elemento queda en uno de tres estados: PASS, FAIL, o INCONCLUSIVE cuando el gradiente es menor que lo que el redondeo permite medir. Ese tercer estado existe porque descubrimos que con f de x igual a x más diez a la doce, un backward nulo pasaba con error cero. Y para confiar en el verificador comprobamos que detecta errores puestos a propósito: una tanh con la derivada mal escrita y una capa lineal con 0.1 % de error. *[demo opcional, 35 s]*

Muestra: Ec. 14, los tres estados y la demo (sección 1.3).

**Diapositiva 5 (3:40–4:20). Hito H2.**

> Hito H2: los 25 módulos pasan, 83 tensores en total y ninguno falla. La columna margen mide cuánto falta para el umbral: menor que 1 aprueba, y el peor caso es 0.35. Tres tensores salen inconclusos: son los sesgos de la clave en atención, cuyo gradiente es exactamente cero por estructura, y se verifican aparte. Este verificador encontró un error real: en la LSTM, las derivadas de las compuertas i y g estaban intercambiadas, con error relativo cercano a 2 desde un solo paso de tiempo. Eso lo cuenta Álvaro.

Muestra: filas clave de `results/gradcheck.md`.

**Diapositiva 6 (4:20–5:00). Hito H1 y puente.**

> Con los backward verificados, entrenamos. Hito H1: un MLP de 784, 512, 256 y 10 unidades, 535 mil parámetros, entrenado 15 épocas con AdamW y coseno con calentamiento, llega a 98.39 % de exactitud en las 10 000 imágenes de prueba; el criterio era 98 %. Las curvas muestran la brecha: entrenamiento casi en 100 %, validación estable cerca de 98 %. Que este MLP arranque bien depende de que la señal no explote ni se apague: usamos inicialización He en las capas ocultas y Xavier en la salida. Por qué, lo explica Álvaro.

Muestra: `results/figures/h1_mnist_mlp_curvas.png`. Detalle que te pueden preguntar: la exactitud de test es del modelo de la **mejor época en validación** (la 12), porque `fit` restaura el mejor estado al final (`dlcero/train.py:223-224`) y el script evalúa después (`experiments/exp_mnist_mlp.py:54-56`). No saltó la parada temprana (paciencia 5): solo hubo 3 épocas sin mejora al llegar a la 15.

### 1.3 Mini-demo opcional de gradcheck (35 s, dentro de la diapositiva 4)

Comando (desde la raíz; tarda ~2 s con la CPU libre):

```
uv run python -c "
import numpy as np, dlcero as dl
from dlcero import nn
from dlcero.utils import gradcheck_module
from tests.test_components import BuggyLinear, BuggyTanh
dl.set_default_dtype(np.float64)
x = np.random.default_rng(0).standard_normal((3, 4))
for nombre, capa in [('Linear', nn.Linear(4, 3)), ('BuggyLinear', BuggyLinear(4, 3)), ('Tanh', nn.Tanh()), ('BuggyTanh', BuggyTanh())]:
    for tensor, r in gradcheck_module(capa, x, detailed=True).items():
        estado, margen = r['status'], r['margin']
        print(f'{nombre:12s} {tensor:6s} {estado:6s} margen = {margen:.3g}')
"
```

Salida real (ejecutada hoy):

```
Linear       input  PASS   margen = 0.00701
Linear       W      PASS   margen = 0.000605
Linear       b      PASS   margen = 0.000128
BuggyLinear  input  FAIL   margen = 9.99e+03
BuggyLinear  W      PASS   margen = 0.000684
BuggyLinear  b      PASS   margen = 0.000128
Tanh         input  PASS   margen = 0.00202
BuggyTanh    input  FAIL   margen = 8.52e+06
```

Cómo narrarla (3 frases): "Las capas correctas quedan con margen de milésimas, muy por debajo de 1. `BuggyLinear` tiene un 0.1 % de error en `dx` y se dispara a 10⁴, mientras que su `W` y su `b` siguen en PASS: el verificador además localiza dónde está el error. `BuggyTanh` olvidó el cuadrado de la derivada y llega a 10⁷."

Plan B si falla el terminal: pegar esta salida como captura en la diapositiva 4 (ya está arriba). No dejes que la demo consuma más de 35 s: la diapositiva 5 se recorta antes que la 6.

Demo alternativa de H1 (8 s con la CPU ocupada, ~4 s libre; solo si sobra tiempo, evalúa el modelo guardado sin reentrenar):

```
uv run python -c "
import sys; sys.path.insert(0, 'experiments')
import dlcero as dl
from dlcero.data import load_mnist
from dlcero.losses import CrossEntropyLoss
from dlcero.train import evaluate
from exp_mnist_mlp import build
(_, _), _, (Xte, yte) = load_mnist()
modelo = build(); modelo.load('results/mnist_mlp.npz')
perdida, exactitud = evaluate(modelo, CrossEntropyLoss(), Xte, yte)
print(f'MLP {modelo.num_parameters():,} parametros | test: exactitud = {exactitud:.4f}, perdida = {perdida:.4f}')
"
```

Salida al momento de escribir esto: `MLP 535,818 parametros | test: exactitud = 0.9839, perdida = 0.0588` (coincide con el JSON actual). Requiere `data/mnist.npz` (ya está en el repo local; `data/` no se sube a git).

### 1.4 Si te pasas del tiempo (recortes en este orden)

1. Quitar la demo (queda la captura).
2. Diapositiva 5: decir solo "25 de 25, margen máximo 0.35, tres inconclusos por estructura" (15 s).
3. Diapositiva 1: una sola frase de motivación.
4. Nunca recortes el puente a Álvaro (diapositiva 6, última frase) ni los tres estados PASS / FAIL / INCONCLUSIVE.

Marcas en el reloj: 1:40 empiezas la diapositiva 3; 2:30 empiezas gradcheck; 3:40 tabla H2; 4:20 H1; 5:00 pasas la palabra.

---

## 2. Explicaciones "sin mirar el código" (sección 3 de Tarea-Amir.md)

### 2.1 `backward` = producto vector–Jacobiano (Ec. 5)

**Lo que dices.**
- Para una capa `y = f(x)`, el gradiente de la pérdida respecto de `x` es `Jᵀ` por el gradiente respecto de `y` (Ec. 5). Eso es un producto vector–Jacobiano; **nunca construimos el Jacobiano**: para la capa densa el VJP es simplemente `dz @ W`, y para una activación es una multiplicación elemento a elemento.
- Por eso cada módulo guarda en caché en `forward` lo que su `backward` necesita (la entrada, la máscara, etc.). Hay **una** caché por forward: se llama un backward por forward, en orden inverso. Para pesos compartidos se usan dos instancias que comparten el mismo `Parameter`.
- `Sequential` recorre las capas al revés. Cuando una variable alimenta a varios nodos (fan-out), sus gradientes se suman: en código, `+=` sobre `Parameter.grad`. Por eso hay que llamar `zero_grad()` antes de cada paso. Ejemplo: `Residual`, donde `dL/dx = g + J_Fᵀ g` (Ec. 30).
- Los submódulos y parámetros se descubren por introspección de `__dict__` (atributos o listas/tuplas): una capa guardada en un dict es invisible para `parameters()`, `train()/eval()` y `state_dict()`.

**Dónde está.**
- Contrato: `dlcero/core.py:1-11` (docstring); `Parameter`: `core.py:45-68`; `Module` y `__call__`: `core.py:74-88`.
- Descubrimiento por `__dict__`: `core.py:91-115`.
- Acumulación con `+=`: `dlcero/nn/linear.py:35` y `:37`; embedding con `np.add.at`: `linear.py:60`.
- Orden inverso: `dlcero/nn/container.py:17-20` (`reversed(self.layers)` en la línea 18).
- Fan-out del atajo residual: `container.py:51-52`.

Comprobado hoy (script en el scratchpad, `uv run python -I`): con `Spy` en tres capas el orden fue `['F1','F2','F3','B3','B2','B1']`; llamar `backward` dos veces sin `zero_grad` duplicó `W.grad`; `Residual.backward` dio `g + g @ W`; una capa en un dict dio 0 parámetros y en una lista dio 2.

### 2.2 Capa densa (Ec. 12–13), con fila = ejemplo

**Lo que dices.**
- Con lote de `m` filas: `A` es (m, n_in), `W` es (n_out, n_in), `Z = A Wᵀ + 1 bᵀ` es (m, n_out).
- Sea Δ el gradiente respecto de `Z`, de forma (m, n_out). Entonces `dW = Δᵀ A` (n_out, n_in), `db = Δᵀ 1`, o sea la **suma de Δ sobre el lote** (n_out,), y `dA = Δ W` (m, n_in) (Ec. 13, Tabla 4).
- El gradiente tiene siempre la forma de su parámetro. El sesgo se repitió sobre las filas en el forward, así que en el backward recibe la suma.
- El factor 1/m de la media entra **una sola vez**, en la capa de salida (Ec. 12: `Δ⁽ᴸ⁾ = (Ŷ − Y)/m`), no en cada capa. El término de regularización `λ ∂Ω/∂W` de la Ec. 13 no está en `Linear`: lo suma `fit` después del backward.
- Son dos productos de matrices por capa en el backward contra uno en el forward: cuesta ≈ el doble (avance, p. 17).
- La parte `⊙ σ′(Z)` de la Ec. 12 está en el `backward` de la activación, que es un módulo aparte.

**Dónde está.**
- `dlcero/nn/linear.py:24-29` (forward, guarda `self._x`), `:31-38` (backward: `dW` en la línea 35, `db` en la 37, `dA` en la 38).
- Activaciones: `dlcero/nn/activation.py:49-55` (ReLU, `g * mask`) y `:35-46` (Tanh).
- 1/m en la pérdida: `dlcero/losses.py:54`; penalizaciones L1/L2: `losses.py:94-115` y su suma en `dlcero/train.py:196`.

Comprobado hoy: con m = 5, n_in = 7, n_out = 3, `dW == Δᵀ A`, `db == Δ.sum(0)` y `dA == Δ W` (los tres `True`), con formas (3,7), (3,) y (5,7).

### 2.3 Softmax + entropía cruzada fusionadas (Prop. 1)

**Lo que dices.**
- La pérdida es `ℓ = −yᵀz + LSE(z)`. Su gradiente respecto de `z` es `−y + softmax(z) = ŷ − y` (Prop. 1). Se obtiene sin pasar por el Jacobiano de softmax, `diag(ŷ) − ŷŷᵀ`, que sería una matriz C × C por ejemplo.
- Tres razones para fusionar: (1) el gradiente es una resta; (2) estabilidad numérica, porque se trabaja con `LSE(z)` y no con `log(softmax(z))`; (3) se evita el producto por el Jacobiano.
- Detalle importante: `LSE` ya resta el máximo internamente, pero la **diferencia** `LSE(z) − yᵀz` sufre cancelación catastrófica cuando los logits son enormes. Con logits [10¹⁶, 10¹⁶] el espaciado de `float64` es 2: `LSE = 10¹⁶ + ln 2` se redondea a `10¹⁶`, y al restar `yᵀz = 10¹⁶` queda 0. Se resuelve **centrando** los logits (restar el máximo), porque la Prop. 1 es invariante a desplazamientos. Bitácora, caso 7.
- Con label smoothing la Prop. 1 sigue valiendo, con gradiente `ŷ − ỹ` (lo explica Álvaro).

**Dónde está.**
- `dlcero/losses.py:25-54`. Centrado: línea 42. Objetivo suavizado: 43-44. `lse − Σ target·z`: 45-46. Backward `(softmax(z) − target)/m`: 52-54.
- Test: `tests/test_casos_limite.py:120-121` (logits [10¹⁶, 10¹⁶] → ln 2) y `:108-117` (invariancia al desplazamiento con 0, 10⁶, 10¹²). Bitácora: `docs/BITACORA_DEPURACION.md:22` (caso 7) y `:26` (caso 11, por qué el desplazamiento de los tests se limita a 10¹²).
- Gradcheck de la pérdida: `tests/test_gradcheck.py:63-65`; en `results/gradcheck.md`, fila "Softmax + CE".

Comprobado hoy, ver sección 3 (a). Agregué un caso que no estaba en la bitácora: con logits [0, 800] y la clase 0, la pérdida fusionada da 800.0, mientras que `softmax` estable seguido de `−log p` da `inf` (p = 0).

### 2.4 Gradient checking (Ec. 14)

**Lo que dices.**
- **Qué hace.** Para un módulo aislado toma `L = Σ f(X) ⊙ G` con `G` aleatorio fijo; así `dL/df = G` y `backward(G)` debe devolver el VJP exacto. Cada elemento del gradiente se compara con `(L(θ+h) − L(θ−h)) / ((θ+h) − (θ−h))`: el denominador usa el paso efectivamente representado, no `2h`.
- **Por qué centradas.** El error de truncamiento es O(h²) frente a O(h) de la diferencia hacia adelante, porque los términos pares del desarrollo de Taylor se cancelan. Con `exp` en x = 1 y h = 10⁻⁵: error hacia adelante 1.4·10⁻⁵, centrada 5.9·10⁻¹¹.
- **Por qué h = 10⁻⁵ y float64.** Si h es chico domina el redondeo (error ≈ ε/h); si es grande, el truncamiento (≈ h²). El mejor punto es h ≈ ε^(1/3) ≈ 6·10⁻⁶, así que 10⁻⁵ está cerca del óptimo. En float32 el redondeo arruina la medida: con tanh en 0.5 y h = 10⁻⁵ el error relativo es 4.2·10⁻³ en float32 y 1.2·10⁻¹¹ en float64. Por eso el gradcheck rechaza parámetros float32 con `TypeError`.
- **Qué se congela.** Dropout (la máscara), los *buffers* de BatchNorm (`running_mean`/`running_var`) y los parámetros, que se restauran al terminar (`_Frozen`). Sin eso el error era ≈ 1 (bitácora, caso 14).
- **Tres estados.** Cada elemento tiene `atol = 2ε·M/h` (estimación del error de redondeo de la diferencia centrada, con `M = Σ|f·G|`). *Inconcluso* si `max(|g|, |ĝ|) < atol`: el gradiente está por debajo de la resolución y no se distingue de 0. *Falla* si `|g − ĝ| > 10⁻⁷·max(|g|, |ĝ|) + atol`. *Correcto* en otro caso. Un tensor es FAIL si algún elemento falla, INCONCLUSIVE si ninguno es concluyente, PASS en otro caso. Hacen falta los tres porque con dos estados se cometen dos errores opuestos: un piso fijo ocultaba diferencias medibles (caso 4); y contar como exacto todo lo menor que `atol` aprobaba `f(x) = x + 10¹²` con backward nulo (casos 12–13).
- **Columna "margen".** `margen = |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol)` sobre los elementos concluyentes. **Menor que 1 aprueba.** Muestra qué tan cerca del umbral quedó cada módulo. La columna "máx r (Ec. 14 pura)" puede superar 10⁻⁷ (BatchNorm 2.6·10⁻³) y aun así el margen es 0.19: ocurre en elementos con `|g|` diminuto, donde la razón relativa mide ruido de redondeo (bitácora, caso 3).
- **Controles negativos.** Para confiar en el verificador hay que ver que *falla* cuando debe: `BuggyTanh` (derivada `1 − a` en vez de `1 − a²`) y `BuggyLinear` (`dx` multiplicado por 0.999). Ambos dan FAIL con margen 10⁷ y 10⁴; la `W` y la `b` de `BuggyLinear` siguen en PASS. Con el mismo montaje, una escala de error de 10⁻⁶ ya da FAIL (margen 9.99) y una de 10⁻⁷ da PASS (0.999): la sensibilidad real es ~10⁻⁶ relativo, mucho mejor que el 0.1 % de la prueba.
- **Qué no ve.** Errores de estado, de formas, de modos train/eval y de estabilidad en valores extremos. Para eso están `tests/test_casos_limite.py` y `test_casos_limite_2.py` (bitácora, casos 6–20).
- **Cuántos elementos mira.** Hasta 200 por tensor en `gradcheck_module` (50 en `gradcheck_model`); si hay más, muestra aleatoria. En H2 casi todo se revisa completo (el tensor más grande tiene 128 elementos); la excepción es el segundo `Conv2d` de la "CNN completa", con 50 de 144 elementos.

**Dónde está** (`dlcero/utils/gradcheck.py`).
- Criterio, en el docstring: `1-35`. Constantes `EPS`, `RTOL`: `40-41`. Estados: `43`.
- `roundoff_atol`: `46-51`. `rel_error` (Ec. 14 pura): `54-56`.
- `classify` (tres estados y `margin`): `59-85`; el margen en `80-82`; el estado en `70-75`.
- Diferencia centrada con el paso efectivo: `_numeric_grad`, `99-114` (el cociente en `112-113`).
- Congelado y exigencia de float64: `_Frozen`, `125-155` (el `TypeError` en `139-142`).
- `gradcheck_module` (`L = Σ f·G` en `179-183`, `atol` en `187`, backward en `188`): `165-201`. `gradcheck_loss`: `204-211`. `gradcheck_model`: `214-234`.
- Controles negativos: `tests/test_components.py:26-35` (clases) y `:38-45` (pruebas).
- Caso `x + 10¹²`: `tests/test_casos_limite_2.py:176-184` (clase `_BadOffset`) y `:187-200` (pruebas).
- Tabla: `experiments/reporte_gradcheck.py:71-` (genera `results/gradcheck.md`).

### 2.5 El error de la LSTM (bitácora, caso 1)

Lo cuenta Álvaro; tú moderas y debes conocerlo.

**Lo que dices.**
- En el backward se calculaba `di = dc*i` y `dg = dc*g`. Como `c = f⊙c₋₁ + i⊙g`, lo correcto es `∂c/∂i = g` y `∂c/∂g = i`.
- El gradcheck dio error relativo ≈ 1.9 incluso con un solo paso de tiempo (T = 1). Se aisló con una unidad (n_h = 1) y T = 1: el gradiente de la compuerta `o` coincidía con el numérico y los de `i` y `g` no, mientras que `f` valía 0 porque c₋₁ = 0.
- Corrección: `di, dg = dc*g, dc*i`.
- La lección: con el bug la red igual entrenaba. Sin el gradcheck no se habría notado.

**Dónde está.** `dlcero/nn/recurrent.py:122-124` (comentario y corrección), camino aditivo `dc_next = dc * f` en la línea 124. Prueba: `tests/test_gradcheck.py:179-180` (`test_lstm_bptt`). Bitácora: `docs/BITACORA_DEPURACION.md:9` (caso 1) y `:37-49` (detalle).

Reproducido hoy, ver sección 3 (d).

---

## 3. Verificaciones ejecutadas

Los scripts temporales están en el scratchpad de esta sesión (se borran al limpiar); los comandos de (a) y (c) están abajo completos para que los repitas. Entorno: float64 para el gradcheck, `uv run python -I` con la raíz del repo agregada a `sys.path`.

### (a) Pérdida fusionada con logits [10¹⁶, 10¹⁶]

```
uv run python -c "
import numpy as np
from dlcero.losses import CrossEntropyLoss
from dlcero.functional import logsumexp
z = np.array([[1e16, 1e16]]); y = np.array([0])
print('fusionada (logits centrados):', CrossEntropyLoss()(z, y), '| ln 2 =', np.log(2))
print('LSE(z) - y.z sin centrar     :', float(logsumexp(z, axis=1)[0] - z[0, 0]))
with np.errstate(all='ignore'):
    e = np.exp(z); print('softmax ingenuo, -log p      :', -np.log((e / e.sum())[0, 0]))
"
```

Salida real:

```
fusionada (logits centrados): 0.6931471805599453 | ln 2 = 0.6931471805599453
LSE(z) - y.z sin centrar     : 0.0
softmax ingenuo, -log p      : nan
```

Resultado: **se reproduce como dice la Tarea.** La versión fusionada da ln 2; el cálculo sin centrar (el de antes del arreglo, caso 7) da 0.0; el softmax ingenuo (`exp(z)/Σexp(z)`) da `nan` (con avisos "overflow encountered in exp" e "invalid value encountered in divide"). El gradiente fusionado es `[[-0.5, 0.5]]`. Otros datos medidos: `1e16 + 1 == 1e16` es `True` (espaciado 2.0), y la pérdida con logits [10¹², 10¹²] es también ln 2. Un `softmax` estable (restando el máximo) seguido de `−log p` también da ln 2 aquí, así que la ventaja de la versión fusionada se ve mejor con logits [0, 800]: fusionada 800.0, estable + log `inf`.

### (b) Controles negativos `BuggyTanh` y `BuggyLinear`

Se detectan, con la entrada de los tests (`default_rng(0).standard_normal((3, 4))`). Es la misma salida de la demo de 1.3, ampliada con el error relativo:

| Capa | Tensor | Estado | Margen | Detalle |
|---|---|---|---:|---|
| `Linear` | input / W / b | PASS | 7.0·10⁻³ / 6.1·10⁻⁴ / 1.3·10⁻⁴ | atol = 1.68·10⁻¹⁰ |
| `BuggyLinear` | input | **FAIL** | **9.99·10³** | 12 de 12 elementos fallan; r (Ec. 14) = 1.0·10⁻³ |
| `BuggyLinear` | W / b | PASS | 6.8·10⁻⁴ / 1.3·10⁻⁴ | el error está solo en `dx` |
| `Tanh` | input | PASS | 2.0·10⁻³ | |
| `BuggyTanh` | input | **FAIL** | **8.52·10⁶** | r (Ec. 14) = 0.85; max \|g − ĝ\| = 2.0 |

Forma compacta que usan los tests (`inf` = FAIL): `{'input': inf}` para `BuggyTanh` y `{'input': inf, 'W': 0.0, 'b': 0.0}` para `BuggyLinear`.

Barrido de sensibilidad (escala `1 − ε` sobre `dx` de `Linear`): FAIL para ε ≥ 10⁻⁶ (margen 9.99 en 10⁻⁶), PASS para ε ≤ 10⁻⁷ (margen 0.999 en 10⁻⁷). Con ε = 10⁻³ falló en 20 de 20 semillas. Resultado: **se reproduce, y es más sensible de lo que dice la Tarea** ("hasta 0.1 %": detecta hasta ~10⁻⁶).

Matiz para no decir de más: el 0.1 % es `BuggyLinear`; `BuggyTanh` es un error grueso (r ≈ 0.85), no sutil.

### (c) f(x) = x + 10¹² con backward nulo

```
uv run python -c "
import numpy as np, dlcero as dl
from dlcero.core import Module
from dlcero.utils import gradcheck_module
dl.set_default_dtype(np.float64)
class Malo(Module):
    def forward(self, x): return x + 1e12
    def backward(self, g): return 0 * g
x = np.random.default_rng(0).standard_normal((3, 4))
r = gradcheck_module(Malo(), x, detailed=True)['input']
print(r['status'], '| atol =', round(r['atol']), '| elementos inconclusos:', r['n_inconclusive'], 'de', r['n'])
"
```

Salida real:

```
INCONCLUSIVE | atol = 301 | elementos inconclusos: 12 de 12
```

Resultado: **se reproduce: da INCONCLUSIVE, no PASS** (la prueba exige `!= "PASS"`, `tests/test_casos_limite_2.py:187-189`). Datos adicionales medidos:
- El gradiente numérico sale 0 en los 12 elementos (el espaciado de `float64` en 10¹² es ≈ 1.2·10⁻⁴, mayor que `2h`), de modo que `|g − ĝ| = 0` y con el criterio anterior (diferencia < atol ⇒ exacto) pasaba "con error 0", aunque el gradiente verdadero es `G` (hasta 1.3).
- El backward **correcto** (`return g`) también sale INCONCLUSIVE (con `atol = 301`, `|g| ≤ 1.3`): el verificador no puede distinguir un backward bueno de uno malo en esa escala, y lo dice en lugar de aprobar.
- Un backward con 0.999·g sobre `f(x) = x` sí da FAIL (margen 9980).

Discrepancia menor: la bitácora (caso 12), el docstring de `gradcheck.py:30` y el de `tests/test_casos_limite_2.py:178` dicen "atol ≈ 44". Hoy `atol` vale **301** para esa entrada, porque el caso 13 cambió la masa de `|L|` a `Σ|f·G|`. El comportamiento (INCONCLUSIVE) es el mismo; en voz alta di "del orden de cien" y no "44".

### (d) Extra: el bug de la LSTM se reproduce

Copié `LSTM.backward` (`recurrent.py:107-135`) con el error original en una subclase y corrí el gradcheck:

| Caso | input | W | b |
|---|---|---|---|
| T = 1, LSTM actual | PASS, r = 1.6·10⁻¹⁰ | PASS, 2.4·10⁻⁹ | PASS, 1.2·10⁻¹⁰ |
| T = 1, con el bug | **FAIL, r = 1.91** | FAIL, 1.68 | FAIL, 1.24 |
| T = 5, con el bug | FAIL, 1.82 | FAIL, 1.97 | FAIL, 1.06 |

Con n_h = 1, T = 1 y `G = 1`, derivada de h respecto del sesgo de cada compuerta (semilla 3, entrada 0.7): `f` 0 y `o` 0.0426 coinciden con el numérico en ambas versiones; `i` da 0.0496 contra 0.0535 y `g` da 0.1812 contra 0.1681 solo en la versión con bug. Es el mismo patrón de la bitácora (los valores concretos de la bitácora, 0.0303 / −0.0446, vienen de otra entrada). **Se reproduce:** "≈ 1.9 con T = 1" es el error de la entrada.

### (e) Extra: otras afirmaciones que dirás

- Diferencia hacia adelante contra centrada para `exp` en x = 1: h = 10⁻⁵ → 1.36·10⁻⁵ contra 5.86·10⁻¹¹; h = 10⁻⁶ → 1.36·10⁻⁶ contra 1.63·10⁻¹⁰; h = 10⁻¹² → 4.3·10⁻⁴ contra 2.1·10⁻⁴. `ε^(1/3)` = 6.06·10⁻⁶.
- Gradiente numérico completo del MLP de H1: 2 · 535 818 = 1 071 636 evaluaciones del forward, contra un backward (derivado del `n_params` del JSON).
- Suite: `uv run pytest -q tests` → `110 passed` (5–7 s hoy; la CPU está ocupada por otras corridas, la carga del equipo era ~28; el README dice ~2 s con la máquina libre).

### Discrepancias con Tarea-Amir.md

1. **H1 ya no es 98.45 %** en el JSON actual (98.39 %); ver aviso de la sección 0. La Tarea ya lo previó.
2. **"atol ≈ 44"** de la bitácora y de dos docstrings está desactualizado (hoy 301 con esa entrada, ver (c)).
3. **Los controles negativos** son más sensibles que "0.1 %": detectan ~10⁻⁶ relativo. Y `BuggyTanh` no es sutil.
4. **Criterio del avance contra el del código.** El avance (p. 18) exige `r < 10⁻⁷` (Ec. 14 pura). El código aplica `10⁻⁷·max + atol` por elemento y lo documenta. La columna "máx r (Ec. 14 pura)" de `gradcheck.md` supera 10⁻⁷ en BatchNorm1d (2.6·10⁻³), BatchNorm2d (1.5·10⁻³) y LayerNorm (1.5·10⁻⁴), y en esos módulos el margen es 0.19, 0.35 y 0.28. El informe debe decir que el criterio efectivo es ese, no "r < 10⁻⁷ literal".
5. **`pytest` dura 5–7 s hoy**, no ~2 s (carga de la máquina). Jarem debe cronometrarlo en la PC de la exposición.
6. **W&B:** todos los JSON de `results/` dicen `"wandb": false` (H1, Fashion MLP y las tres CNN). El informe no debe afirmar que se usó W&B; debe decir que cada corrida guarda su historial en `results/*.json` y que `WandbLogger` está implementado (`dlcero/train.py:48-75`).
7. **Cronograma:** en el repo no hay constancia de por qué H3 se congeló el 4 y no el 29 de noviembre. La causa de esa línea del informe la tienes que dar tú; yo no la inventé.
8. La Tarea dice "`results/gradcheck.md` ... 25/25 módulos PASS": **correcto** (25 filas PASS, 83 tensores, 0 FAIL, 3 inconclusos).
9. **`results/gradcheck.md` cambió respecto del commit** (RNN, LSTM y TransformerBlock tienen otros márgenes: por ejemplo LSTM 0.16 en HEAD y 0.08 hoy). Cita siempre la versión que se entregue; las cifras de esta nota vienen de la versión del árbol de trabajo.

---

## 4. Banco de preguntas y guía de moderación

### 4.1 Preguntas probables

Las tres primeras son las de Tarea-Amir.md. "→" indica a quién derivar si no es tuya.

| # | Pregunta | Respuesta corta | Responde |
|---|---|---|---|
| 1 | ¿Cómo saben que el backward es correcto? | Tres capas de evidencia: derivación en el avance (Teorema 1, Prop. 1); gradient checking contra diferencias centradas en 25 módulos y 83 tensores, 0 FAIL (`results/gradcheck.md`); pruebas de casos límite para lo que el gradcheck no ve (bitácora, casos 6–20). Y los controles negativos muestran que el verificador sí falla cuando debe (margen 10⁴–10⁷). | Amir |
| 2 | ¿Por qué diferencias centradas y float64? | Error O(h²) contra O(h). Con h = 10⁻⁵ (cerca de ε^(1/3)) el error es ~10⁻¹¹ en float64; en float32 el redondeo da ~10⁻³. El código rechaza parámetros float32 (`gradcheck.py:139-142`). | Amir |
| 3 | ¿Qué pasa si el gradiente es tan pequeño que no se puede medir? | Queda INCONCLUSIVE (`max(\|g\|, \|ĝ\|) < atol`): no aprueba ni acusa, y se verifica por otro camino. Ejemplo: `Wk.b` de atención (gradiente 0 por estructura), comprobado con `\|g\| < 10⁻¹²` en `tests/test_gradcheck.py:200-202`. | Amir (la causa de `Wk.b` → Aarón) |
| 4 | ¿Por qué fusionar softmax y entropía cruzada? | El gradiente es `ŷ − y` (Prop. 1), no se pasa por el Jacobiano de softmax, y se calcula con `LSE` y logits centrados: con [10¹⁶, 10¹⁶] da ln 2 y no 0 o nan; con [0, 800], 800 y no `inf`. | Amir |
| 5 | ¿Por qué `backward` acumula con `+=` y qué pasa si no se llama `zero_grad`? | Por fan-out (Ec. 5): si una variable alimenta varios nodos, los gradientes se suman (p. ej. `Residual`). Sin `zero_grad` se acumulan los gradientes del lote anterior; probado: dos backward duplican `W.grad`. | Amir |
| 6 | En la tabla, BatchNorm tiene r = 2.6·10⁻³, mayor que 10⁻⁷. ¿Falla? | No: esa columna es la Ec. 14 sin ajuste y se infla en elementos con \|g\| diminuto, donde domina el redondeo (caso 3). El criterio es `\|g − ĝ\| ≤ 10⁻⁷·max + atol`; el margen es 0.19 < 1. | Amir |
| 7 | Añadieron una tolerancia al criterio del avance. ¿No es trampa? | Sin ella había falsos FAIL en gradientes chicos (casos 3 y 13) y con un piso mal puesto, falsos PASS (casos 4 y 12). Por eso: tres estados, margen y controles negativos. Sensibilidad medida: FAIL desde un error relativo de 10⁻⁶. | Amir |
| 8 | ¿Verifican todos los elementos de cada tensor? | Hasta 200 por tensor (50 en el modelo completo); en H2 casi todos son completos (máximo 128 elementos). Excepción: el segundo `Conv2d` de la CNN completa, 50 de 144. | Amir |
| 9 | ¿Qué no detecta el gradcheck? | Errores de estado, formas, modos train/eval y estabilidad numérica en valores extremos: p. ej. BCE con broadcasting silencioso, `load_state_dict` con forma errónea, BatchNorm con `eval()` entre forward y backward. Están en `tests/test_casos_limite*.py`. | Amir |
| 10 | ¿Por qué no usar diferenciación automática (o PyTorch)? | El objetivo es entender la matemática: cada `backward` corresponde a una derivación del avance. Además el gradiente numérico serviría solo para verificar: costaría 2·535 818 evaluaciones por paso en el MLP de H1. | Amir |
| 11 | ¿Por qué 98.39 % y no más? ¿Hay sobreajuste? | El criterio era ≥ 98 %. Train ~99.8 % y val ~98.2 %; la pérdida de validación toca su mínimo cerca de la época 11 y sube un poco. Se evalúa el modelo de la mejor época en validación. Con dropout 0.8, AdamW (wd = 10⁻⁴) y 15 épocas no buscamos más. | Amir |
| 12 | ¿La cifra de H1 es reproducible? | Con semilla 0 sale casi igual pero no idéntica (98.45 % y 98.39 % en dos corridas). Es una sola semilla; no reportamos barras de error. | Amir |
| 13 | ¿Cómo descubre `Module` los parámetros? ¿Qué pasa con una capa en un dict? | Por introspección de `__dict__` (atributos y listas/tuplas de `Module`/`Parameter`). En un dict queda invisible para `parameters()`, `train()/eval()` y `state_dict()` (probado: 0 parámetros contra 2 con una lista). | Amir |
| 14 | ¿Por qué se centran los logits si `logsumexp` ya resta el máximo? | `logsumexp` es estable por sí solo, pero la **resta** `LSE − yᵀz` cancela catastróficamente con logits enormes. Centrar antes lo evita (caso 7). | Amir |
| 15 | ¿Se usó Weights & Biases? | No en las corridas finales (todos los JSON dicen `"wandb": false`). `WandbLogger` está implementado y se activa con `--wandb`; cada corrida guarda su historial en `results/*.json`. | Amir |
| 16 | ¿Por qué H3 se congeló el 4 y no el 29 de noviembre? | Completar con la causa real (no consta en el repo). Los resultados quedaron fijos el 4 de diciembre. | Amir |
| 17 | ¿Cómo se encontró el bug de la LSTM? | Gradcheck: error ≈ 1.9 con T = 1; con una sola unidad, `o` coincidía e `i`/`g` no, estaban intercambiadas (`di = dc*i`, `dg = dc*g`). El modelo igual entrenaba. | → Álvaro (tú lo conoces) |
| 18 | ¿Por qué Xavier se desvanece con ReLU? ¿Qué es χ? | χ = n·Var[W]·c_σ; ReLU tiene c_σ = ½, así que con Xavier χ = ½ y la varianza cae como 2⁻ᴸ; He la duplica. (Tarea-Alvaro §4) | → Álvaro |
| 19 | ¿Por qué se divide entre √d_k? ¿Por qué ∂L/∂b_K ≡ 0? | Sin √d_k los productos punto crecen con d_k y la softmax satura; ∂L/∂b_K = 0 porque la softmax es invariante a sumar una constante por fila (Tarea-Aaron §3). | → Aarón |
| 20 | ¿Qué diferencia hay entre L2 y weight decay en Adam? | L2 acoplada entra en el gradiente y se divide por √v̂; AdamW decae los pesos sin pasar por el momento (MNIST: Adam + L2 94.7 % contra AdamW 97.7 %, según Tarea-Aaron §3). | → Aarón |
| 21 | ¿Por qué tan lento comparado con PyTorch? | CPU sin kernels fusionados, im2col copia los datos kh·kw veces, bucles de Python (NOTAS_EXPOSICION_JAREM §5; tiempos por época en `results/RESULTADOS_FINALES.md`). | → Jarem |
| 22 | ¿BatchNorm en train y en eval? ¿Por qué regulariza? | Train: estadística del lote y actualización de `running_*`; eval: usa `running_*` como constantes. Regulariza por el ruido entre lotes. (Bitácora, caso 8.) | → Jarem |
| 23 | ¿Cómo evitaron la fuga de datos en CIFAR-10? | La validación se separa antes de calcular media y desviación (`data.py:108-111`; bitácora, caso 18). | → Jarem |

### 4.2 Quién explica qué (Tabla 7 del avance y los Tarea-*.md)

| Tema | Código | Explica |
|---|---|---|
| `Module`, `Parameter`, `Sequential`, `Residual` (mecánica), `Linear`, activaciones | Amir | Amir |
| Pérdidas CE / MSE / BCE, bucle `fit`, `evaluate`, loggers, gradcheck, cargadores MNIST / Fashion / Shakespeare | Amir | Amir |
| Label smoothing (`losses.py`), parada temprana (`train.py`) | Amir | **Álvaro** (tú señalas la línea) |
| L1 / L2 (`losses.py:94-115`), dropout, inicialización, RNN / LSTM / BPTT | Álvaro | Álvaro |
| Recorte `clip_grad_norm`, optimizadores, planificadores, atención, Transformer pre-LN | Aarón | Aarón |
| `LayerNorm` (`nn/norm.py`) | Jarem | **Aarón** |
| `Residual` dentro de `TransformerBlock` | Amir | **Aarón** |
| im2col / col2im, Conv, MaxPool, BatchNorm, CIFAR-10 y `random_crop_flip` | Jarem | Jarem |
| Aumento de datos (concepto) | Jarem | **Álvaro** |
| Tabla de resultados finales, limitaciones, demo `pytest` | Jarem | Jarem |

### 4.3 Guía de moderación (5 minutos de preguntas, 4 integrantes)

1. **Repite la pregunta** en una frase y nombra a quien responde ("Aarón, esa es de atención"). Gana 5 segundos para quien contesta y evita malentendidos.
2. **Meta: una pregunta por integrante** (≈ 70 s cada una, 4–5 en total). Si llegan dos seguidas para la misma persona, pasa la segunda a quien la pueda complementar, usando la tabla 4.2.
3. **Tiempo por respuesta: 60–75 s.** A los 60 s levanta la mano; la respuesta se corta con "¿algún complemento?" y solo un compañero complementa.
4. **Tú contestas** las de verificación, backward, pérdida, bucle de entrenamiento, cargadores, H1 y H2, y las transversales ("¿qué fue lo más difícil?", "¿qué harían distinto?", W&B, cronograma). Para la de "lo más difícil" usa el bug de la LSTM (se encontró por gradcheck) y cédele la palabra a Álvaro para el detalle.
5. **Si no es de nadie o no se sabe:** "No lo medimos; lo que sí tenemos es X" y citas el archivo. Limitaciones honestas ya medidas: una sola semilla; CIFAR-10 a escala reducida; sin GPU; Shakespeare con 600 iteraciones.
6. **Si la pregunta combina temas** (p. ej. "¿por qué entrena la LSTM si tenía un bug?"): tú das la mitad de verificación (el bug no impide entrenar; por eso el gradcheck) y Álvaro la de la LSTM.
7. **Cierre:** a los 4:30 del tiempo de preguntas, una frase de cierre tuya: "Todo lo que mostramos sale de `results/` y se repite con `uv run`" y agradecer.

---

## 5. Plan del ensayo general (domingo 6)

Orden: Amir 0:00–5:00, Álvaro 5:00–10:00, Aarón 10:00–15:00, Jarem 15:00–20:00 (cierra con la demo de `pytest`), preguntas 20:00–25:00 (tú moderas).

### 5.1 Antes de empezar (H−30 min)

- [ ] `git pull`; el archivo único de diapositivas con los cuatro bloques (Álvaro te pasa las suyas el domingo por la mañana; Aarón y Jarem, las suyas).
- [ ] `uv run pytest -q tests` → **110 passed** (cuenta con 5–7 s en una máquina ocupada; Jarem lo cronometra en la PC de exposición).
- [ ] Un terminal en la raíz del repo, fuente grande (≥ 18 pt), con la demo de la sección 1.3 ya pegada en el historial.
- [ ] Archivos abiertos, en este orden: `dlcero/nn/linear.py` (líneas 24-38), `dlcero/losses.py` (25-54), `dlcero/utils/gradcheck.py` (59-85), `results/gradcheck.md`, `results/figures/h1_mnist_mlp_curvas.png`, `docs/BITACORA_DEPURACION.md` (caso 1 y casos 12–13) y `tests/test_components.py` (26-45).
- [ ] `data/mnist.npz` presente (para la demo de H1), `results/mnist_mlp.npz` presente.
- [ ] Notificaciones apagadas; cargador conectado; proyector probado.
- [ ] Alguien con cronómetro y tarjetas "1 min" / "30 s".

### 5.2 Corrida cronometrada

| Reloj | Quién | Qué | Marca de control |
|---|---|---|---|
| 0:00–5:00 | Amir | Núcleo, gradcheck, H2, H1 | 1:40 diap. 3; 2:30 gradcheck; 3:40 H2; 4:20 H1 |
| 5:00–10:00 | Álvaro | Inicialización, RNN / LSTM y su bug, regularización | 6:15 RNN; 7:15 LSTM; 8:30 regularización |
| 10:00–15:00 | Aarón | Optimizadores, atención, Transformer, Shakespeare | |
| 15:00–20:00 | Jarem | Convoluciones, resultados, cierre, demo `pytest` | demo hacia 18:30 |
| 20:00–25:00 | Todos | Preguntas, modera Amir | cierre a los 24:30 |

Registro de tiempos (se llena en el ensayo):

| Bloque | Tiempo real | Se pasó / sobró | Recorte decidido |
|---|---|---|---|
| Amir | | | |
| Álvaro | | | |
| Aarón | | | |
| Jarem | | | |
| Preguntas | | | |

### 5.3 Transiciones (frase puente sugerida)

| De → a | Frase |
|---|---|
| Amir → Álvaro (5:00) | "Con el backward verificado y el MLP entrenando, queda una pregunta: por qué arrancó bien. Álvaro explica la inicialización, las redes recurrentes y la regularización." |
| Álvaro → Aarón (10:00) | "Ya sabemos cómo arrancar y cómo evitar el sobreajuste; ahora, cómo se llega rápido al mínimo y cómo se modelan secuencias largas con atención. Aarón." |
| Aarón → Jarem (15:00) | "Hasta aquí todo fueron capas densas y secuencias. Jarem presenta las convoluciones, los resultados finales y la demostración." |
| Jarem → Amir (20:00) | "Esto fue lo que construimos y verificamos. Abrimos las preguntas; las ordena Amir." |

### 5.4 Checklist técnico del ensayo

- [ ] Demo de Jarem: `uv run pytest -q tests` o `python -m pytest -q tests`, salida `110 passed`.
- [ ] Tu mini-demo (sección 1.3) probada en la PC de exposición, con su captura de respaldo en la diapositiva 4.
- [ ] Las cifras de las diapositivas coinciden con las de `results/` del commit final (en especial H1, que cambió respecto de 98.45 %).
- [ ] Diapositiva 5: filas de `gradcheck.md` legibles en el proyector (tamaño de letra).
- [ ] Álvaro presenta la tabla de las cuatro compuertas del caso 1 de la bitácora: tú ya adelantaste la idea; no repitas el detalle.
- [ ] Nadie repite el recorte del gradiente: lo muestra Álvaro y Aarón solo lo menciona.

### 5.5 Después de cada corrida (10 min)

1. Cada uno anota su tiempo real y su recorte.
2. Cada integrante lanza al siguiente 2 preguntas del banco 4.1 (una de las suyas y una derivada de otro bloque); tú aplicas la guía 4.3 y cronometras.
3. Segunda pasada solo de los bloques que se pasaron del tiempo.
4. Verifica antes de cerrar el ensayo: que el archivo de diapositivas final esté en el repo o en el drive compartido, que las cifras de H1 y H2 coincidan con `results/`, y que la causa del cambio de fecha de H3 esté escrita en el informe.
