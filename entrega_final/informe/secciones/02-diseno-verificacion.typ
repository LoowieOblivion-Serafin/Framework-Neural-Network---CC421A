#import "../../comun/estilo.typ": *

= Diseño del framework, retropropagación y verificación <sec:diseno>

Cada módulo de `dlcero` implementa `forward` guardando una caché y `backward` como el producto vector–Jacobiano (VJP) derivado a mano. No hay grafo ni cinta de operaciones. El núcleo son `Parameter` y `Module` (`dlcero/core.py`) y el contenedor `Sequential` (`dlcero/nn/container.py`).

== Diseño (Sec. 3.8)

=== Contrato de `Module`

#tabla(
  [Contrato de `Module`.],
  columns: (1.3fr, auto, 1.3fr),
  [*Regla*], [*Dónde*], [*Razón*],
  [`forward(x)` guarda *una* caché; un `backward` por `forward`, en orden inverso], [`core.py:8-10`], [el backward necesita A⁽ˡ⁻¹⁾, Z⁽ˡ⁾ o las máscaras del forward],
  [`backward(grad)` devuelve dL/dx y *acumula* con `+=` en `Parameter.grad`], [`core.py:5-6`, `nn/linear.py:35-37`], [fan-out (Ec. 5): los gradientes de una variable con varios hijos se suman],
  [Fila = ejemplo; el eje 0 es el lote], [`core.py:3`], [Z = A Wᵀ + b, con W de forma (n_out, n_in)],
  [Pesos compartidos: dos instancias con el mismo `Parameter`], [`core.py:9-10`], [un segundo `forward` de la misma instancia sobrescribiría la caché],
)

Como el gradiente se acumula, `fit` lo pone a cero al inicio de cada iteración (`dlcero/train.py:192`). Olvidarlo no da error: solo suma gradientes de varios lotes.

=== Descubrimiento, estado no entrenable y precisión

- *Sin registro explícito.* `_children` y `_own_parameters` recorren `self.__dict__` y toman los atributos `Module`, `Parameter` y las listas o tuplas de módulos (`dlcero/core.py:91-103`). `parameters()` deduplica por `id`, y `train()`, `eval()`, `zero_grad()` y `state_dict()` usan el mismo recorrido. La contrapartida es que una capa guardada en un `dict` queda invisible para todos ellos.
- *Buffers.* El estado no entrenable se declara con la tupla de clase `_buffers` (por ejemplo, `running_mean` y `running_var` de BatchNorm). `state_dict`, `load_state_dict` y el _gradient checking_ los respetan.
- *`Parameter(decay=False)`* excluye del decaimiento a los sesgos, a `Embedding` y a γ/β de la normalización. Lo consultan las penalizaciones L1/L2 y el _weight decay_ acoplado.
- *Precisión y azar globales.* `set_default_dtype` fija el tipo de todo `Parameter` nuevo: float32 para entrenar y float64 para el _gradient checking_. Un único generador (`manual_seed`, `rng`) alimenta la inicialización, el `Dropout` y el barajado del `DataLoader`.

=== Las pérdidas no son `Module`

Una pérdida es la raíz del grafo y no recibe gradiente desde arriba: `forward(logits, y)` devuelve un escalar y `backward()`, sin argumentos, devuelve dL/dlogits (`dlcero/losses.py:25-54`). `fit` los une con `model.backward(loss_fn.backward())`. El factor 1/m de la media entra *una sola vez*, en la pérdida, y por eso `Linear.backward` no divide entre m. Predicción y objetivo deben tener la misma forma, sin _broadcasting_ silencioso (bitácora, caso 6).

== Retropropagación como producto vector–Jacobiano (Ec. 5)

Para $bold(y) = f(bold(x))$, el paso hacia atrás es $nabla_bold(x) cal(L) = J_f^T nabla_bold(y) cal(L)$, que se calcula sin formar $J_f$: cada módulo implementa solo esa multiplicación con lo que guardó su caché.

*`Sequential` y `Residual`.* `Sequential.backward` recorre las capas en orden inverso (`dlcero/nn/container.py:17-20`): es el «registro lineal del modo inverso» de la Sec. 3.8. `Residual` implementa $bold(y) = bold(x) + F(bold(x))$ con $nabla_bold(x) cal(L) = bold(g) + J_F^T bold(g)$ (Ec. 30): `return g + self.fn.backward(g)`. El atajo es un fan-out de x hacia dos caminos, y por eso se suman. Exige que F(x) y x tengan igual forma (bitácora, caso 20).

=== Capa densa (Ec. 12–13, Tabla 4)

Con fila = ejemplo y Δ = ∂L/∂Z de forma (m, n_out):

#tabla(
  [Gradientes de la capa densa con la convención fila = ejemplo.],
  columns: 4,
  [*Cantidad*], [*Fórmula*], [*Código* (`nn/linear.py`)], [*Forma*],
  [∂L/∂W], [$Delta^T A$], [`dz2.T @ x2` (`:35`)], [(n_out, n_in)],
  [∂L/∂b], [$Delta^T bold(1)$], [`dz2.sum(axis=0)` (`:37`)], [(n_out,)],
  [∂L/∂A_prev], [$Delta W$], [`dz @ self.W.data` (`:38`)], [(m, n_in)],
)

El sesgo se repite sobre las filas en el forward, así que su gradiente es la suma sobre el eje del lote. `Linear` acepta entradas (…, n_in) y trata las dimensiones previas como lote, lo que usa la atención. El otro factor de la Ec. 12, $Delta^((l-1)) = (Delta^((l)) W^((l))) dot.o sigma'(Z^((l-1)))$, se reparte entre módulos: `Linear` devuelve ΔW y el `backward` de la activación anterior multiplica por σ′.

=== Activaciones (Tabla 3)

Su `backward` reutiliza la caché del forward. Las derivadas son las de la Tabla 3, escritas para que no se anulen por redondeo (bitácora, casos 10 y 19):

#tabla(
  [Derivadas de las activaciones en forma numéricamente estable.],
  columns: (auto, auto, auto, 1fr),
  [*Activación*], [*Caché*], [*Derivada en el código*], [*Por qué no la forma directa*],
  [Sigmoide], [$q = e^(-|z|)$], [$sigma' = q \/ (1+q)^2$], [σ(1−σ) da 0 en z = 40],
  [tanh], [$q = e^(-2|z|)$], [$tanh' = 4q \/ (1+q)^2$], [1 − tanh² z da 0 en z = 20],
  [ReLU], [máscara z > 0], [$bb(1)[z > 0]$], [`np.maximum` evita −∞·0 = NaN],
  [GELU], [z, Φ(z) = ½ erfc(−z/√2)], [$Phi(z) + z phi(z)$], [1 + erf(·) cancela en la cola negativa],
)

En float64, 1 − tanh²(20) = 0.0 mientras que 4q/(1+q)² ≈ 1.7·10⁻¹⁷.

=== Softmax y entropía cruzada fusionadas (Prop. 1)

Con $hat(bold(y)) = "softmax"(bold(z))$ y $ell = -bold(y)^T bold(z) + "LSE"(bold(z))$ (Ec. 2), la Prop. 1 da $nabla_bold(z) ell = hat(bold(y)) - bold(y)$. Con suavizado de etiquetas α se usa $tilde(bold(y)) = (1 - alpha) bold(y) + alpha \/ C$, que sigue sumando 1, y el resultado es el mismo. `CrossEntropyLoss` guarda (z, ỹ, forma) en el forward y devuelve `(softmax(z) − ỹ)/m` en el backward: una operación O(mC), sin el Jacobiano C×C de la softmax. Se fusiona porque el gradiente es una diferencia exacta y barata, y porque la pérdida se calcula siempre desde los logits, sin evaluar log(softmax(z)), que da −∞ cuando la softmax se redondea a 0.

*Centrado de logits.* La Ec. 2 evalúa LSE(z) = z_max + log Σ e^(z_k − z_max), que evita el desbordamiento de la exponencial pero no la cancelación en LSE(z) − ỹᵀz. El código resta z_max antes de todo, sin cambiar la pérdida, porque Σ ỹ = 1. Con logits [10¹⁶, 10¹⁶], la versión sin centrar daba 0 en lugar de ln 2: LSE(z) = 10¹⁶ + ln 2 se redondea a 10¹⁶ (el espaciado de float64 allí es 2) y la resta se anula (bitácora, caso 7). Con el centrado, la pérdida es 0.6931 = ln 2.

=== El bucle de entrenamiento es el Algoritmo 1

#tabla(
  [Correspondencia entre el Algoritmo 1 del avance y `fit` (`dlcero/train.py`).],
  columns: (auto, 1fr),
  [*Algoritmo 1*], [*`fit`*],
  [l. 3: barajar y partir en mini-lotes], [`for xb, yb in train_loader`; `DataLoader` baraja con el RNG global],
  [l. 5–7: forward con caché], [`logits = model.forward(xb)`],
  [l. 8: pérdida + λΩ], [`loss_fn.forward`; `loss += l2_penalty(...) + l1_penalty(...)`],
  [l. 9–12: backward, más λ∇Ω], [`model.backward(loss_fn.backward())`; las penalizaciones suman λ∇Ω a `p.grad`],
  [l. 13: recorte si ‖g‖ > c], [`clip_grad_norm`],
  [l. 14: `step()`, `zero_grad()`], [`optimizer.step()`; `zero_grad()` al inicio de la iteración],
  [l. 15: validación, planificador, parada temprana], [`evaluate`, `scheduler.step()`, `EarlyStopping`],
)

`evaluate` restaura el modo original del modelo (bitácora, caso 16) y, con logits (m, T, C), divide entre el número de etiquetas y no entre m (caso 15).

== Verificación: _gradient checking_ (Ec. 14)

Un `backward` escrito a mano puede estar mal y aun así entrenar. `dlcero/utils/gradcheck.py` compara cada gradiente analítico g con una aproximación numérica ĝ.

=== Procedimiento

- *Pérdida de prueba.* Para un módulo aislado, $L = sum f(X) dot.o G$ con G aleatorio y fijo: ∂L/∂f = G, y `backward(G)` debe devolver el VJP exacto (`gradcheck_module`). Existen también `gradcheck_loss` y `gradcheck_model`, de extremo a extremo. Se revisan hasta 200 elementos por tensor (50 en modelos), o todos si hay menos, y también la entrada.
- *Diferencias centradas* con h = 10⁻⁵: $hat(g)_j = [L(theta + h bold(e)_j) - L(theta - h bold(e)_j)] \/ ((theta_j + h) - (theta_j - h))$. Por Taylor, los términos pares se cancelan y el error de truncamiento es O(h²), no O(h). El denominador es el paso efectivamente representado, no 2h.
- *float64.* El redondeo de la diferencia es ≈ 2εM/h, con ε = 2.2·10⁻¹⁶ en float64 y 1.2·10⁻⁷ en float32: en float32 el ruido supera por varios órdenes el umbral de 10⁻⁷ (con parámetros float32 se medía r ≈ 1.4·10⁻³; bitácora, caso 14). El verificador exige float64 y lanza `TypeError` ante otro tipo.
- *Aleatoriedad congelada.* El contexto `_Frozen` fija las máscaras de `Dropout`, restaura los buffers de BatchNorm antes de cada evaluación de L y restaura los parámetros al terminar.

=== Tres estados: correcto, falla, inconcluso

La Ec. 14 pura, r = |g − ĝ| / max(|g|, |ĝ|, 10⁻⁸), divide ruido de redondeo entre un piso muy pequeño cuando g es diminuto. El código suma a la tolerancia relativa 10⁻⁷ una tolerancia absoluta de redondeo, atol = 2ε·max(M, 1)/h, con M = Σ|f(X)·G| para un módulo y M = |L| para una pérdida escalar. Cada elemento se clasifica así:

#tabla(
  [Clasificación de cada elemento en el _gradient checking_.],
  columns: (auto, 1.2fr, 1fr),
  [*Estado*], [*Condición*], [*Significado*],
  [INCONCLUSIVE], [max(|g|, |ĝ|) < atol, o θⱼ + h = θⱼ − h], [el gradiente está bajo la resolución numérica],
  [FAIL], [|g − ĝ| > 10⁻⁷·max(|g|, |ĝ|) + atol], [el backward no coincide con la derivada del forward],
  [correcto], [en otro caso], [coincide dentro de la resolución],
)

Un tensor es FAIL si algún elemento falla, INCONCLUSIVE si ninguno es concluyente y PASS en otro caso. La tabla H2 añade el *margen* = máx |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol) sobre los elementos concluyentes: menor que 1 aprueba, y el valor mide qué tan cerca del umbral quedó cada módulo.

*Por qué hacen falta tres estados* (bitácora, casos 12, 13, 3 y 2):
- *Caso 12.* Con f(x) = x + 10¹² y un backward erróneo que devuelve 0, la primera versión daba error 0.0 y aprobaba. El espaciado de float64 en 10¹² (≈ 1.2·10⁻⁴) es mayor que h = 10⁻⁵: f(x + h) y f(x − h) se redondean al mismo valor y ĝ = 0. La diferencia centrada no puede ver el error, y contar como exactas las diferencias bajo atol era un fallo del verificador. Ahora ese caso es INCONCLUSIVE, y su contraparte resoluble, un backward que devuelve 0.999·g, es FAIL.
- *Caso 13.* Con M = |L|, un módulo correcto (`Wk.b` de la atención) daba FAIL: L = Σ f·G tiene cancelaciones y |L| subestima el redondeo. En 40 semillas el ruido llegó a 3.6·atol; con la masa L1 la razón máxima fue 0.24.
- *Caso 3.* En BatchNorm/LayerNorm aparecían elementos con r ≈ 10⁻³ y g ≈ 7·10⁻⁷: el redondeo (≈ 4·10⁻⁹) supera a |g − ĝ| = 1.1·10⁻⁹. Por eso la tabla H2 muestra el margen además de la Ec. 14 pura.
- *Caso 2.* ∂L/∂b_K = 0 exactamente, por una invariancia de la softmax (@sec:atencion). Sale INCONCLUSIVE y un test aparte verifica |g| < 10⁻¹².

=== Controles negativos

Un verificador que siempre aprueba no demuestra nada. `tests/test_components.py` planta dos errores y exige que el _gradient checking_ los detecte:
- `BuggyTanh`: la derivada es g·(1 − a) en lugar de g·(1 − a²), un cuadrado olvidado. La prueba exige un error mayor que 10⁻³ en la entrada.
- `BuggyLinear`: el gradiente de entrada se multiplica por 0.999, un error de *0.1 %*. La prueba exige un error mayor que 10⁻⁴ en la entrada y menor que 10⁻⁷ en W: el verificador señala la entrada defectuosa y deja pasar el gradiente de W, que es correcto.

=== Qué detecta y qué no detecta

*Detecta el error de la LSTM* (bitácora, caso 1; detalle en @sec:lstm). En el backward se intercambiaron las derivadas de la celda: `di = dc*i` y `dg = dc*g`, cuando por la Ec. 27 ∂c/∂i = g y ∂c/∂g = i. El _gradient checking_ dio r ≈ 1.9 en W, b y la entrada, incluso con T = 1.

*No detecta* errores de estado, de formas, de modos train/eval ni de estabilidad numérica con valores extremos: solo prueba que `backward` es la derivada de `forward` con entradas normales, y no valida que `forward` sea la función correcta. Para eso están `tests/test_casos_limite.py` y `tests/test_casos_limite_2.py` (bitácora, casos 6–11 y 15–20) y las comparaciones con referencias, como `test_conv2d_matches_naive_loop`.

== Resultados de los hitos H1 y H2

=== H2: todos los `backward` superan el _gradient checking_ <sec:h2>

Fuente: `results/gradcheck.md` y `results/gradcheck.json` (`manual_seed(1234)`, float64, h = 10⁻⁵). La tabla completa, con los 25 casos, está en el @anexo-a.

*Resultado: 25/25 módulos PASS* (21 módulos o composiciones, 3 pérdidas y la CNN completa con entropía cruzada), 83 tensores verificados y 0 FAIL. Tres tensores son INCONCLUSIVE: el sesgo de W_K de la atención en `MultiHeadAttention`, en su versión causal y dentro de `TransformerBlock`, con gradiente cero por estructura.

- *Margen* (menor que 1 aprueba): el máximo es 0.35 (BatchNorm2d), seguido de 0.28 (LayerNorm), 0.19 (BatchNorm1d en entrenamiento) y 0.18 (TransformerBlock pre-LN); el resto queda en 0.10 o menos. La LSTM corregida tiene 0.08.
- *Ec. 14 pura.* En 22 de 25 filas es ≤ 10⁻⁷ (el mayor, 9.9·10⁻⁸, en TransformerBlock pre-LN). La superan BatchNorm1d en entrenamiento (2.6·10⁻³), BatchNorm2d (1.5·10⁻³) y LayerNorm (1.5·10⁻⁴): son elementos con |g| diminuto, donde domina el redondeo (caso 3), y su margen es menor que 1. El mayor |g − ĝ| de toda la tabla es 1.6·10⁻⁹ (BatchNorm2d).
- *Bajo resolución* (g = ĝ ≈ 0; el tensor sigue en PASS): ReLU, 16/30 elementos de la entrada; Dropout, 10/24; MaxPool2d, 72/96. Son posiciones con gradiente 0: ReLU con z < 0, unidades descartadas por el _dropout_ y elementos de la ventana que no son el máximo.

=== H1: MLP en MNIST con exactitud de prueba ≥ 98 % <sec:h1>

*Configuración* (`experiments/exp_mnist_mlp.py` y `config` de `results/h1_mnist_mlp.json`): MLP 784–512–256–10 con He normal en las capas ocultas, Xavier normal en la salida, ReLU y `Dropout(p_keep = 0.8)` tras cada capa oculta; 535,818 parámetros. Entropía cruzada fusionada, AdamW (η = 10⁻³, _weight decay_ desacoplado 10⁻⁴), lote 128, 15 épocas, `WarmupCosine` (una época de calentamiento y coseno hasta 0, por iteración), `EarlyStopping(patience = 5)` sobre la exactitud de validación y semilla 0. Datos: 55,000 imágenes de entrenamiento, 5,000 de validación y 10,000 de prueba.

*Resultado: exactitud de prueba 98.39 %* (pérdida de prueba 0.0588). H1 se cumple: supera el 98 % exigido en 0.39 puntos. La mejor exactitud de validación es 98.18 % (época 12), y el modelo evaluado en prueba es el restaurado de esa época: la prueba no se usó para elegirlo. La parada temprana no se activó y se completaron las 15 épocas.

#tabla(
  [Evolución de H1 por época (`history` de `results/h1_mnist_mlp.json`; entrenamiento en línea, con _dropout_ activo).],
  columns: 6,
  align: (center, right, right, right, right, right),
  [*Época*], [*Pérdida entren.*], [*Exactitud entren.*], [*Pérdida val.*], [*Exactitud val.*], [*η al final*],
  [1], [0.6415], [80.35 %], [0.1670], [95.16 %], [1.00·10⁻³],
  [2], [0.1484], [95.52 %], [0.1152], [96.34 %], [9.87·10⁻⁴],
  [3], [0.0955], [97.04 %], [0.0804], [97.44 %], [9.50·10⁻⁴],
  [5], [0.0543], [98.27 %], [0.0713], [97.66 %], [8.12·10⁻⁴],
  [8], [0.0249], [99.19 %], [0.0709], [98.06 %], [5.00·10⁻⁴],
  [12], [0.0091], [99.74 %], [0.0674], [98.18 %], [1.09·10⁻⁴],
  [15], [0.0063], [99.85 %], [0.0683], [98.18 %], [0],
)

#fig("h1_mnist_mlp_curvas.png", [Hito H1: pérdida y exactitud por época del MLP en MNIST (entrenamiento y validación).], width: 85%)

*Interpretación.*
- *El sistema completo funciona.* H1 recorre el núcleo entero (capa densa, ReLU, _dropout_, entropía cruzada fusionada, AdamW, planificador, `fit` y cargador). No busca el mejor MLP: es la comprobación mínima de la fase 1.
- *Sobreajuste moderado.* La exactitud de entrenamiento en línea llega a 99.85 % y la de validación a 98.18 % en la época 15, una brecha de 1.67 puntos. Desde la época 5 la pérdida de validación se mantiene entre 0.0661 y 0.0749, mientras la de entrenamiento baja hasta 0.0063. El _dropout_ y el decaimiento de 10⁻⁴ no la eliminan; la regularización se estudia en @sec:regularizacion.
- *Fashion-MNIST con el mismo MLP* (`results/h1_fashion_mlp.json`, misma configuración y semilla): 89.58 % de exactitud de prueba (pérdida 0.2983), con mejor validación 90.56 % (época 15). Sirve de referencia para la CNN de @sec:cnn.
