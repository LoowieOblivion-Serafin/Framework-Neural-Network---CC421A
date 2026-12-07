# Sección del informe (Amir): diseño del framework, retropropagación y verificación (H1 y H2)

> Borrador para integrar en el informe (lo une Amir). Toda cifra de resultados sale de un archivo de `results/`; entre paréntesis se indica cuál. Las referencias al código son `archivo:línea`. Cifras de `results/` tal como estaban al cerrar este borrador (06/12/2026), CPU, entorno `uv` (`dlcero/` usa solo NumPy; SciPy únicamente para `erfc` en GELU, `dlcero/nn/activation.py:10-13`, y como referencia en una prueba).

## 1. Diseño del framework (Sec. 3.8)

Cada módulo de `dlcero` implementa `forward` guardando una caché y `backward` como el producto vector–Jacobiano (VJP) derivado a mano; no hay grafo ni cinta de operaciones. El núcleo son `Parameter` y `Module` (`dlcero/core.py`) y el contenedor `Sequential` (`dlcero/nn/container.py`). La suite completa pasa (`uv run pytest -q tests`: 110 passed).

### 1.1 Contrato de `Module`

| Regla | Dónde | Razón |
|---|---|---|
| `forward(x)` guarda **una** caché; un `backward` por `forward`, en orden inverso | `dlcero/core.py:8-10` | el backward necesita A⁽ˡ⁻¹⁾, Z⁽ˡ⁾ o las máscaras del forward |
| `backward(grad)` devuelve dL/dx y **acumula** con `+=` en `Parameter.grad` | `dlcero/core.py:5-6`, `dlcero/nn/linear.py:35-37` | fan-out (Ec. 5): los gradientes de una variable con varios hijos se suman |
| Fila = ejemplo; el eje 0 es el lote | `dlcero/core.py:3` | Z = A Wᵀ + b, con W de forma (n_out, n_in) (`dlcero/nn/linear.py:11`) |
| Pesos compartidos: dos instancias con el mismo `Parameter` | `dlcero/core.py:9-10` | un segundo `forward` de la misma instancia sobrescribiría la caché |

Como el gradiente se acumula, `fit` lo pone a cero al inicio de cada iteración (`dlcero/train.py:192`); olvidarlo no da error, solo suma gradientes de varios lotes.

### 1.2 Descubrimiento, estado no entrenable y precisión

- **Sin registro explícito.** `_children` y `_own_parameters` recorren `self.__dict__` y toman los atributos `Module`, `Parameter` y las listas o tuplas de módulos (`dlcero/core.py:91-103`); `parameters()` deduplica por `id` (`:105-115`), y `train()`, `eval()`, `zero_grad()` y `state_dict()` usan el mismo recorrido. Contrapartida: una capa guardada en un `dict` queda invisible para todos ellos.
- **Buffers.** El estado no entrenable se declara con la tupla de clase `_buffers` (p. ej. `running_mean` y `running_var`, `dlcero/nn/norm.py:26`); `state_dict`, `load_state_dict` (`dlcero/core.py:149-167`) y el gradient checking (`dlcero/utils/gradcheck.py:137`) los respetan.
- **`Parameter(decay=False)`** (`dlcero/core.py:45-58`) excluye del decaimiento a los sesgos, a `Embedding` y a γ/β de la normalización; lo consultan L1/L2 (`dlcero/losses.py:100,112`) y el weight decay acoplado (`dlcero/optim.py:39-42`).
- **Precisión y azar globales.** `set_default_dtype` fija el tipo de todo `Parameter` nuevo (`dlcero/core.py:19-26,55`): float32 para entrenar y float64 para el gradient checking. Un único generador (`manual_seed`, `rng`; `dlcero/core.py:20,33-39`) alimenta la inicialización, el `Dropout` y el barajado del `DataLoader`.

### 1.3 Las pérdidas no son `Module`

Una pérdida es la raíz del grafo y no recibe gradiente desde arriba: `forward(logits, y)` devuelve un escalar y `backward()`, sin argumentos, devuelve dL/dlogits (`dlcero/losses.py:25-54`); `fit` los une con `model.backward(loss_fn.backward())` (`dlcero/train.py:195`). El factor 1/m de la media entra **una sola vez**, aquí (`dlcero/losses.py:4,54`), por eso `Linear.backward` no divide entre m. Predicción y objetivo deben tener la misma forma, sin broadcasting silencioso (`:20-22`; bitácora, caso 6).

## 2. Retropropagación como producto vector–Jacobiano (Ec. 5)

Para y = f(x), el paso hacia atrás es ∇ₓL = J_fᵀ ∇ᵧL, que se calcula sin formar J_f: cada módulo implementa solo esa multiplicación con lo que guardó su caché.

**`Sequential` y `Residual`.** `Sequential.backward` recorre las capas en orden inverso (`dlcero/nn/container.py:17-20`): es el «registro lineal del modo inverso» de la Sec. 3.8. `Residual` implementa y = x + F(x) con ∇ₓL = g + J_Fᵀ g (Ec. 30): `return g + self.fn.backward(g)` (`:51-52`). El atajo es un fan-out de x hacia dos caminos, y por eso se suman. Exige que F(x) y x tengan igual forma (`:47-48`; bitácora, caso 20).

### 2.1 Capa densa (Ec. 12–13, Tabla 4)

Con fila = ejemplo y Δ = ∂L/∂Z de forma (m, n_out):

| Cantidad | Fórmula | Código | Forma |
|---|---|---|---|
| ∂L/∂W | Δᵀ A | `dz2.T @ x2` (`dlcero/nn/linear.py:35`) | (n_out, n_in) |
| ∂L/∂b | Δᵀ 1 | `dz2.sum(axis=0)` (`:37`) | (n_out,) |
| ∂L/∂A_prev | Δ W | `dz @ self.W.data` (`:38`) | (m, n_in) |

El sesgo se repite sobre las filas en el forward, así que su gradiente es la suma sobre el eje del lote. `Linear` acepta entradas (..., n_in) y trata las dimensiones previas como lote (`:33-34`), lo que usa la atención. El otro factor de la Ec. 12, Δ⁽ˡ⁻¹⁾ = (Δ⁽ˡ⁾ W⁽ˡ⁾) ⊙ σ′(Z⁽ˡ⁻¹⁾), se reparte entre módulos: `Linear` devuelve Δ W y el `backward` de la activación anterior multiplica por σ′.

### 2.2 Activaciones (Tabla 3)

Su `backward` reutiliza la caché del forward (`dlcero/nn/activation.py`). Las derivadas son las de la Tabla 3, escritas para que no se anulen por redondeo (bitácora, casos 10 y 19):

| Activación | Caché | Derivada en el código | Por qué no la forma directa |
|---|---|---|---|
| Sigmoide (`:19-32`) | q = e^(−\|z\|) | σ′ = q/(1+q)² | σ(1−σ) da 0 en z = 40 |
| tanh (`:35-46`) | q = e^(−2\|z\|), a = tanh z | tanh′ = 4q/(1+q)² | 1 − tanh² z da 0 en z = 20 |
| ReLU (`:49-55`) | máscara z > 0 | 1[z > 0] | `np.maximum` evita −∞·0 = NaN |
| GELU (`:71-83`) | z, Φ(z) = ½ erfc(−z/√2) | Φ(z) + z φ(z) | 1 + erf(·) cancela en la cola negativa |

En float64, 1 − tanh²(20) = 0.0 mientras 4q/(1+q)² ≈ 1.7·10⁻¹⁷ (comprobado al ejecutarlo).

### 2.3 Softmax + entropía cruzada fusionadas (Prop. 1)

Con ŷ = softmax(z) y ℓ = −yᵀz + LSE(z) (Ec. 2), la Prop. 1 da ∇_z ℓ = ŷ − y. Con suavizado de etiquetas α se usa ỹ = (1 − α) y + α/C, que sigue sumando 1, y el resultado es el mismo. `CrossEntropyLoss` (`dlcero/losses.py:25-54`) guarda (z, ỹ, forma) en el forward (`:43-47`) y devuelve `(softmax(z) − ỹ)/m` en el backward (`:52-54`): una operación O(mC), sin el Jacobiano C×C de la softmax. Acepta logits (m, C) o (m, T, C). Se fusiona porque el gradiente es la diferencia ŷ − ỹ, exacta y barata, y porque la pérdida se calcula siempre desde los logits, sin evaluar log(softmax(z)), que da −∞ cuando la softmax se redondea a 0.

**Centrado de logits.** La Ec. 2 evalúa LSE(z) = z_max + log Σ e^(z_k − z_max), que evita el desbordamiento de la exponencial pero no la cancelación en LSE(z) − ỹᵀz. El código resta z_max antes de todo (`dlcero/losses.py:42`), sin cambiar la pérdida: LSE(z − c1) = LSE(z) − c y ỹᵀ(z − c1) = ỹᵀz − c, porque Σ ỹ = 1. Con logits [10¹⁶, 10¹⁶], la versión sin centrar daba 0 en lugar de ln 2: LSE(z) = 10¹⁶ + ln 2 se redondea a 10¹⁶ (el espaciado de float64 allí es 2) y la resta se anula (bitácora, caso 7). Se reprodujo esa versión: LSE = 1·10¹⁶ y pérdida 0.0. Con el centrado, la pérdida es 0.6931 = ln 2 (`tests/test_casos_limite.py:109-121`).

### 2.4 El bucle de entrenamiento es el Algoritmo 1

`fit` (`dlcero/train.py:167-225`) sigue el Algoritmo 1:

| Algoritmo 1 | `fit` |
|---|---|
| l. 3: barajar y partir en mini-lotes | `for xb, yb in train_loader` (`:191`); `DataLoader` baraja con el RNG global (`dlcero/data.py:130-153`) |
| l. 5–7: forward con caché | `logits = model.forward(xb)` (`:193`) |
| l. 8: pérdida + λΩ | `loss_fn.forward` (`:194`); `loss += l2_penalty(...) + l1_penalty(...)` (`:196`) |
| l. 9–12: backward, más λ∇Ω | `model.backward(loss_fn.backward())` (`:195`); `l2_penalty`/`l1_penalty` suman λ∇Ω a `p.grad` (`dlcero/losses.py:94-115`) |
| l. 13: recorte si ‖g‖ > c | `clip_grad_norm` (`:197`) |
| l. 14: `step()`, `zero_grad()` | `optimizer.step()` (`:198`); `zero_grad()` al inicio de la iteración (`:192`) |
| l. 15: validación, planificador, parada temprana | `evaluate` (`:212`), `scheduler.step()` (`:199-208`), `EarlyStopping` (`:218-224`) |

`evaluate` restaura el modo original del modelo (`:143-164`; bitácora, caso 16) y, con logits (m, T, C), divide entre el número de etiquetas y no entre m (caso 15).

## 3. Verificación: gradient checking (Ec. 14)

Un `backward` a mano puede estar mal y aun así entrenar. `dlcero/utils/gradcheck.py` compara cada gradiente analítico g con una aproximación numérica ĝ.

### 3.1 Procedimiento

- **Pérdida de prueba.** Para un módulo aislado, L = Σ f(X) ⊙ G con G aleatorio y fijo: ∂L/∂f = G, y `backward(G)` debe devolver el VJP exacto (`gradcheck_module`, `:165-201`). Existen también `gradcheck_loss` (`:204-211`) y `gradcheck_model`, de extremo a extremo (`:214-234`). Se revisan hasta 200 elementos por tensor (50 en modelos), o todos si hay menos (`:117-122`), y también la entrada.
- **Diferencias centradas**, con h = 10⁻⁵ (`_numeric_grad`, `:99-114`): ĝⱼ = [L(θ + h eⱼ) − L(θ − h eⱼ)] / ((θⱼ + h) − (θⱼ − h)). Por Taylor, los términos pares se cancelan y el error de truncamiento es O(h²), no O(h). El denominador es el paso efectivamente representado y no 2h (`:6,112`).
- **float64.** El redondeo de la diferencia es ≈ 2ε·M/h, con ε = 2.2·10⁻¹⁶ en float64 y 1.2·10⁻⁷ en float32: en float32 el ruido supera por varios órdenes el umbral de 10⁻⁷ (con parámetros float32 se medía r ≈ 1.4·10⁻³; bitácora, caso 14). `_Frozen` exige float64 y lanza `TypeError` ante otro tipo (`:139-142`). Truncamiento (∝ h²) y redondeo (∝ ε/h) se equilibran en h ≈ ε^(1/3) ≈ 6·10⁻⁶ (análisis estándar de la diferencia centrada, no una medición propia).
- **Aleatoriedad congelada.** `_Frozen` (`:125-155`) fija las máscaras de `Dropout`, restaura los buffers de BatchNorm antes de cada evaluación de L y los parámetros al terminar.

### 3.2 Tres estados: PASS, FAIL, INCONCLUSIVE

La Ec. 14 pura, r = |g − ĝ| / max(|g|, |ĝ|, 10⁻⁸), divide ruido de redondeo entre un piso muy pequeño cuando g es diminuto. El código suma a la tolerancia relativa 10⁻⁷ una tolerancia absoluta de redondeo, atol = 2ε·max(M, 1)/h (`roundoff_atol`, `:46-51`), con M = Σ|f(X)·G| para un módulo y M = |L| para una pérdida escalar. Cada elemento se clasifica (`classify`, `:59-85`):

| Estado | Condición | Significado |
|---|---|---|
| INCONCLUSIVE | max(\|g\|, \|ĝ\|) < atol, o θⱼ + h = θⱼ − h | el gradiente está bajo la resolución numérica; no se distingue de 0 |
| FAIL | \|g − ĝ\| > 10⁻⁷·max(\|g\|, \|ĝ\|) + atol | el backward no coincide con la derivada del forward |
| correcto | en otro caso | coincide dentro de la resolución |

Un tensor es FAIL si algún elemento falla, INCONCLUSIVE si ninguno es concluyente y PASS en otro caso. La tabla H2 añade el **margen** = máx |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol) sobre los elementos concluyentes: menor que 1 aprueba y mide qué tan cerca del umbral quedó cada módulo.

**Por qué hacen falta tres estados** (bitácora, casos 12, 13, 3 y 2):

- **Caso 12.** Con f(x) = x + 10¹² y un backward erróneo que devuelve 0, la primera versión daba error 0.0 y aprobaba. El espaciado de float64 en 10¹² (≈ 1.2·10⁻⁴) es mayor que h = 10⁻⁵: f(x + h) y f(x − h) se redondean al mismo valor y ĝ = 0 (así salió en los 12 elementos del caso del test). La diferencia centrada no puede ver el error, y contar como exactas las diferencias bajo atol era un fallo del verificador. Ahora ese caso es INCONCLUSIVE (`tests/test_casos_limite_2.py:176-190`) y su contraparte resoluble, un backward que devuelve 0.999·g, es FAIL (`:192-200`). La bitácora y el docstring (`gradcheck.py:30`) citan atol ≈ 44; con la masa L1 actual la misma prueba da atol ≈ 3·10² (valor reproducido al ejecutar el test; no está en `results/`).
- **Caso 13.** Con M = |L|, un módulo correcto (`Wk.b` de la atención) daba FAIL: L = Σ f·G tiene cancelaciones y |L| subestima el redondeo (en 40 semillas el ruido llegó a 3.6·atol; con la masa L1 la razón máxima fue 0.24).
- **Caso 3.** En BatchNorm/LayerNorm aparecían elementos con r ≈ 10⁻³ y g ≈ 7·10⁻⁷: el redondeo (≈ 4·10⁻⁹) supera a |g − ĝ| = 1.1·10⁻⁹. Por eso la tabla H2 muestra el margen además de la Ec. 14 pura.
- **Caso 2 (`Wk.b`).** ∂L/∂b_K = 0 exactamente, por una invariancia de la softmax (lo explica Aarón). Sale INCONCLUSIVE y un test aparte verifica |g| < 10⁻¹² (`tests/test_gradcheck.py:201`).

### 3.3 Controles negativos

Un verificador que siempre aprueba no demuestra nada. `tests/test_components.py:26-45` planta dos errores y exige que el gradient checking los detecte:

- `BuggyTanh`: la derivada es g·(1 − a) en lugar de g·(1 − a²), un cuadrado olvidado. La prueba exige un error mayor que 10⁻³ en la entrada.
- `BuggyLinear`: el gradiente de entrada se multiplica por 0.999, un error de **0.1 %**. La prueba exige un error mayor que 10⁻⁴ en la entrada y menor que 10⁻⁷ en W: el verificador señala la entrada defectuosa y deja pasar el gradiente de W, que es correcto.

Al ejecutarlos (la salida no figura en `results/`), los 12 elementos de entrada de cada control salen FAIL y, en `BuggyLinear`, W y b salen PASS; el margen del error de 0.1 % de `BuggyLinear` es ≈ 10⁴.

### 3.4 Qué detecta y qué no detecta

**Detecta el error de la LSTM** (bitácora, caso 1; lo cuenta Álvaro). En el backward se intercambiaron las derivadas de la celda: `di = dc*i`, `dg = dc*g`, cuando por la Ec. 27, c = f ⊙ c₋₁ + i ⊙ g, ∂c/∂i = g y ∂c/∂g = i. El gradient checking dio r ≈ 1.9 en W, b y la entrada, incluso con T = 1. Con una sola unidad, la compuerta o coincidía con el gradiente numérico (y f trivialmente, porque c₋₁ = 0) y las compuertas i y g no (para i, analítico 0.0303 frente a numérico −0.0446). La corrección es `df, di, dg = dc * c_prev, dc * g, dc * i` (`dlcero/nn/recurrent.py:123`). **Un error de índice no impide que el modelo entrene**: la red aprende algo igual, así que sin la verificación habría quedado una LSTM degradada en silencio.

**No detecta** errores de estado, de formas, de modos train/eval ni de estabilidad numérica con valores extremos: solo prueba que `backward` es la derivada de `forward` con entradas normales, y no valida que `forward` sea la función correcta. Para eso están `tests/test_casos_limite.py` y `tests/test_casos_limite_2.py` (bitácora, casos 6–11 y 15–20) y las comparaciones con referencias, como `test_conv2d_matches_naive_loop`.

## 4. Resultados

### 4.1 H2: todos los backward superan el gradient checking

Fuente: `results/gradcheck.md` (generado por `experiments/reporte_gradcheck.py`; `manual_seed(1234)`, float64, h = 10⁻⁵) y `results/gradcheck.json`.

| Módulo | Derivación | Tensores | Estado | margen máx | máx r (Ec. 14 pura) | máx \|g − ĝ\| |
|---|---|---:|:---:|---:|---:|---:|
| Linear | Ec. 13 / Tabla 4 | 3 | PASS | 0.01 | 1.1e-09 | 9.5e-11 |
| Sigmoid | Tabla 3 | 1 | PASS | 0.00 | 5.0e-10 | 3.9e-11 |
| Tanh | Tabla 3 | 1 | PASS | 0.02 | 2.1e-09 | 1.1e-10 |
| ReLU | Tabla 3 | 1 | PASS | 0.00 | 3.9e-10 | 4.9e-11 |
| LeakyReLU | Tabla 3 | 1 | PASS | 0.10 | 3.5e-08 | 6.6e-11 |
| GELU | Tabla 3 | 1 | PASS | 0.03 | 3.4e-09 | 5.5e-11 |
| Dropout (máscara fija) | Ec. 21 | 1 | PASS | 0.01 | 1.1e-09 | 8.6e-11 |
| BatchNorm1d (train) | Ec. 22 | 3 | PASS | 0.19 | 2.6e-03 | 1.8e-10 |
| BatchNorm1d (eval) | Ec. 22 | 3 | PASS | 0.04 | 5.5e-09 | 2.3e-10 |
| BatchNorm2d | Ec. 22 | 3 | PASS | 0.35 | 1.5e-03 | 1.6e-09 |
| LayerNorm | Sec. 3.6 | 3 | PASS | 0.28 | 1.5e-04 | 3.0e-10 |
| Conv2d s=1 p=1 | Ec. 24 | 3 | PASS | 0.02 | 9.5e-09 | 3.0e-10 |
| Conv2d s=2 p=1 | Ec. 24 | 3 | PASS | 0.02 | 4.6e-09 | 1.5e-10 |
| MaxPool2d | Sec. 3.7.1 | 1 | PASS | 0.00 | 4.6e-10 | 5.9e-11 |
| AvgPool2d | Sec. 3.7.1 | 1 | PASS | 0.00 | 2.6e-10 | 2.6e-11 |
| RNN (BPTT) | Ec. 25 | 4 | PASS | 0.02 | 2.1e-08 | 2.1e-10 |
| LSTM (BPTT) | Ec. 27 | 3 | PASS | 0.08 | 2.1e-08 | 1.1e-10 |
| MultiHeadAttention | Ec. 29 | 9 | PASS | 0.04 | 1.1e-08 | 1.9e-10 |
| MHA causal | Ec. 28-29 | 9 | PASS | 0.06 | 9.6e-08 | 2.6e-10 |
| Residual | Ec. 30 | 3 | PASS | 0.02 | 2.5e-09 | 2.0e-10 |
| TransformerBlock pre-LN | Sec. 3.7.4 | 17 | PASS | 0.18 | 9.9e-08 | 1.1e-09 |
| Softmax + CE | Prop. 1 | 1 | PASS | 0.00 | 3.2e-10 | 7.5e-12 |
| CE + label smoothing | Sec. 3.6 | 1 | PASS | 0.00 | 1.4e-10 | 8.6e-12 |
| MSE | Sec. 3.1 | 1 | PASS | 0.00 | 8.6e-11 | 6.7e-12 |
| CNN completa + CE | Alg. 1 | 6 | PASS | 0.01 | 1.0e-09 | 1.1e-10 |

**Resultado: 25/25 módulos PASS** (21 módulos o composiciones, 3 pérdidas y la CNN completa con entropía cruzada), 83 tensores verificados, 0 FAIL. 3 tensores son INCONCLUSIVE: `Wk.b` (MultiHeadAttention), `Wk.b` (MHA causal), `block.layers.0.fn.sub.layers.0.Wk.b` (TransformerBlock pre-LN), el sesgo de W_K de la atención, con gradiente cero por estructura (Sec. 3.2).

- **Margen** (menor que 1 aprueba): el máximo es 0.35 (BatchNorm2d), seguido de 0.28 (LayerNorm), 0.19 (BatchNorm1d (train)), 0.18 (TransformerBlock pre-LN); el resto queda en 0.10 o menos. `Linear`: 0.01; Softmax + CE: 0.00; la LSTM corregida: 0.08.
- **Ec. 14 pura.** En 22 de 25 filas es ≤ 10⁻⁷ (el mayor, 9.9e-08, en TransformerBlock pre-LN). La superan BatchNorm1d (train) (2.6e-03), BatchNorm2d (1.5e-03), LayerNorm (1.5e-04): elementos con |g| diminuto donde domina el redondeo (bitácora, caso 3); su margen es menor que 1. El mayor |g − ĝ| de toda la tabla es 1.6e-09 (BatchNorm2d).
- **Bajo resolución** (g = ĝ ≈ 0, no concluyentes; el tensor sigue en PASS): ReLU, 16/30 elementos de la entrada; Dropout (máscara fija), 10/24 elementos de la entrada; MaxPool2d, 72/96 elementos de la entrada. Son sobre todo posiciones con gradiente 0 (ReLU con z < 0, elementos descartados por el dropout, elementos de MaxPool que no son el máximo).

La columna «Derivación» remite a la ecuación o tabla del avance que implementa cada módulo. La tabla se regenera con `uv run python experiments/reporte_gradcheck.py`.

### 4.2 H1: MLP en MNIST con exactitud de prueba ≥ 98 %

Configuración (`experiments/exp_mnist_mlp.py:20-55` y `config` de `results/h1_mnist_mlp.json`): MLP 784–512–256–10 con He normal en las capas ocultas, Xavier normal en la salida, ReLU y `Dropout(p_keep = 0.8)` tras cada capa oculta; 535,818 parámetros. Entropía cruzada fusionada, AdamW (η = 10⁻³, weight decay desacoplado 10⁻⁴), lote 128, 15 épocas, `WarmupCosine` (una época de calentamiento y coseno hasta 0, por iteración), `EarlyStopping(patience = 5)` sobre la exactitud de validación, semilla 0. Datos: 55,000 imágenes de entrenamiento, 5,000 de validación (separadas de las 60,000 de entrenamiento con `n_val = 5000` y una permutación de semilla fija, igual en todas las corridas; `dlcero/data.py:48-69`) y 10,000 de prueba.

**Resultado: exactitud de prueba 98.39 %** (`test_acc` = 0.9839, pérdida de prueba 0.0588; `results/h1_mnist_mlp.json`). H1 se cumple: supera el 98 % exigido por el avance en 0.39 puntos. La mejor exactitud de validación es 98.18 % (época 12) y el modelo evaluado en prueba es el restaurado de esa época (`EarlyStopping.restore`, `dlcero/train.py:119-121,223-224`): la prueba no se usó para elegirlo. La parada temprana no se activó: se completaron las 15 épocas.

Evolución por época (`history` de `results/h1_mnist_mlp.json`; entrenamiento en línea, con dropout activo):

| Época | Pérdida entren. | Exactitud entren. | Pérdida val. | Exactitud val. | η al final |
|---|---|---|---|---|---|
| 1 | 0.6415 | 80.35 % | 0.1670 | 95.16 % | 1.00e-03 |
| 2 | 0.1484 | 95.52 % | 0.1152 | 96.34 % | 9.87e-04 |
| 3 | 0.0955 | 97.04 % | 0.0804 | 97.44 % | 9.50e-04 |
| 5 | 0.0543 | 98.27 % | 0.0713 | 97.66 % | 8.12e-04 |
| 8 | 0.0249 | 99.19 % | 0.0709 | 98.06 % | 5.00e-04 |
| 12 | 0.0091 | 99.74 % | 0.0674 | 98.18 % | 1.09e-04 |
| 15 | 0.0063 | 99.85 % | 0.0683 | 98.18 % | 0.00e+00 |

Figura: `../results/figures/h1_mnist_mlp_curvas.png` (pérdida y exactitud por época; entrenamiento y validación).

**Interpretación.**
- **El sistema completo funciona.** H1 recorre el núcleo entero (capa densa, ReLU, dropout, entropía cruzada fusionada, AdamW, planificador, `fit` y cargador) y un MLP sin convoluciones alcanza 98.39 % en la prueba. No busca el mejor MLP: es la comprobación mínima de la Fase 1.
- **Sobreajuste moderado.** La exactitud de entrenamiento en línea llega a 99.85 % y la de validación a 98.18 % en la época 15 (brecha de 1.67 puntos). Desde la época 5 la pérdida de validación se mantiene entre 0.0661 y 0.0749, mientras la de entrenamiento baja hasta 0.0063. El dropout (p_keep = 0.8) y el decaimiento de 10⁻⁴ no lo eliminan; la regularización la estudia la sección de Álvaro.
- **Fashion-MNIST con el mismo MLP** (`results/h1_fashion_mlp.json`; misma configuración y semilla): exactitud de prueba 89.58 % (pérdida 0.2983), mejor validación 90.56 % (época 15). H1 se define solo para MNIST; esta corrida sirve de referencia para la CNN de Jarem sobre el mismo conjunto.

**Registro de las corridas.** Ninguna corrida de H1 usó Weights & Biases (`"wandb": false` en `results/h1_mnist_mlp.json` y `results/h1_fashion_mlp.json`). Cada corrida guarda su historial completo (pérdida, exactitud, η y norma del gradiente por época) en `results/*.json`: es la lista que devuelve `fit()`. `WandbLogger` está implementado (`dlcero/train.py:48-75`) y se activa con `--wandb`, opción que solo aceptan `exp_mnist_mlp.py` y `exp_cnn.py`.

## 5. Limitaciones y desviaciones respecto al avance

- **Criterio de H2.** El avance fija r < 10⁻⁷. El código aplica 10⁻⁷ relativo más una tolerancia absoluta de redondeo, con tres estados (Sec. 3.2) y el paso efectivo en lugar de 2h. Con la Ec. 14 pura, tres módulos de normalización superan 10⁻⁷ (Sec. 4.1) aunque su margen es < 1.
- **Centrado de logits.** La Ec. 2 del avance solo prescribe el LSE estable; el centrado completo (Sec. 2.3) es una extensión que surgió de la bitácora (caso 7).
- **Penalización y Algoritmo 1.** La Ec. 13 incluye λ∂Ω/∂W en el gradiente de la capa densa; el código lo suma en `fit` (`dlcero/train.py:196`), no en `Linear.backward`: es equivalente y respeta `decay=False`. Además, `zero_grad()` está al inicio de cada iteración (l. 14 lo pone al final) y el planificador avanza por iteración (`scheduler_per="step"`, por defecto), no por época (l. 15).
- **Alcance del verificador.** Cada módulo se verifica en una entrada pequeña, con semilla fija y a lo sumo 200 elementos por tensor. Los elementos con gradiente 0 exacto (ReLU con z < 0, dropout, MaxPool) son INCONCLUSIVE por construcción.
- **H1.** Una sola semilla y sin intervalo de confianza; la corrida no es reproducible bit a bit: con la misma semilla 0, la versión de `results/h1_mnist_mlp.json` del commit `f167d17` dio 98.45 % y la re-corrida del 06/12 dio la cifra de la Sec. 4.2 (causa no investigada). `train_loss` y `train_acc` son métricas en línea (dropout activo, parámetros cambiando), así que la «brecha» compara el entrenamiento en línea con la validación en modo `eval`.

---

## Preparación para preguntas

**¿Cómo saben que el backward es correcto? ¿Por qué diferencias centradas y float64?** Con gradient checking: se compara el VJP de cada módulo con diferencias centradas (error O(h²), no O(h)) sobre L = Σ f(X)⊙G. En float32 el redondeo (≈ 2ε·M/h) tapa el umbral de 10⁻⁷, así que el verificador exige float64. Los 25 casos de H2 aprueban, con margen máximo 0.35 (BatchNorm2d); menor que 1 aprueba, y los controles negativos (`BuggyTanh`, `BuggyLinear`) prueban que detecta errores de hasta 0.1 %.

**¿Qué pasa si el gradiente es tan pequeño que no se puede medir?** Se declara INCONCLUSIVE en lugar de aprobarlo. Con f(x) = x + 10¹² y backward nulo, el verificador aprobaba con error 0.0 cuando contaba como exactas las diferencias bajo el redondeo. Un tensor sin elementos concluyentes no aprueba.

**¿Por qué fusionar softmax y entropía cruzada?** Por la Prop. 1 el gradiente es ŷ − ỹ (dividido entre m): exacto, barato y sin el Jacobiano C×C. Se calcula desde los logits centrados, porque con [10¹⁶, 10¹⁶] la versión sin centrar daba pérdida 0 en lugar de ln 2.

**¿Por qué el gradiente se acumula con `+=`?** Por el fan-out (Ec. 5): una variable que alimenta varios nodos recibe la suma de sus gradientes, como en el atajo residual y en X dentro de la atención (Q, K y V). Por eso hay que llamar a `zero_grad()` antes de cada backward.

**Un error relativo del orden de 10⁻³ en BatchNorm, ¿no es un fallo?** No: el elemento afectado tiene un gradiente diminuto y el redondeo de la diferencia centrada supera a |g − ĝ|. La Ec. 14 pura mide ahí ruido; el criterio correcto es el margen, menor que 1.

**Si el gradient checking pasa, ¿el modelo es correcto?** No. Verifica que `backward` es la derivada de `forward`; los errores de estado, de formas, de modos y de estabilidad numérica los cubren las pruebas de casos límite.
