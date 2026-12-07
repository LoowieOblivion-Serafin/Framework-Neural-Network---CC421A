# Anexos, textos de ajuste y auditoría de cifras del informe

> Material de integración preparado el 06/12/2026 para Amir (`Tarea-Amir.md`, sección 4). Las partes **A** y **B** son texto listo para pegar en el informe; las partes **C** y **D** son material de trabajo del integrador y no van en el informe.
>
> **Estado del repositorio al auditar:** commit `27af405 06/12 11:02` más cambios sin confirmar en `results/RESULTADOS_FINALES.md`, `results/gradcheck.json`, `results/gradcheck.md`, `results/h1_mnist_mlp.json` (re-corrida de H1 y H2 del 06/12). **Huellas SHA-256 (8 primeros caracteres) de lo auditado:** `results/gradcheck.md` fa57457b, `results/h1_mnist_mlp.json` c0c36755, `results/RESULTADOS_FINALES.md` 4da031a0, `docs/INFORME_SECCION_AARON.md` abe241de, `docs/INFORME_SECCION_AMIR.md` ca7265a8. Si alguno de esos archivos cambia después, hay que volver a pasar la parte C.
>
> **Cómo se auditó.** Todas las cifras de la parte C se leyeron de los JSON de `results/` con un script de solo lectura y se compararon con la cifra citada en el redondeo del documento. Ninguna cifra se copió de otro documento.

## Resumen para el integrador

1. **Anexo de verificación (A):** tabla H2 copiada tal cual de `results/gradcheck.md` (versión re-corrida del 06/12: 25/25 filas PASS, margen máximo 0.35 (BatchNorm2d)) y resumen de los 20 casos de la bitácora.
2. **Weights & Biases (B.1):** **no se usó** en ninguna corrida que esté en el repositorio. Se redactó el párrafo que lo dice y mantiene `WandbLogger` como funcionalidad implementada.
3. **Cronograma (B.2):** el repositorio **no contiene ninguna evidencia de la causa** del retraso de H3; se dejó el marcador `[CAUSA: completar con el equipo]`. Además, el historial de git contradice en parte «congelados el 4 de diciembre»: las cifras de Shakespeare, optimizadores, H1 y H2 se generaron el 6 de diciembre (ver B.2).
4. **Auditoría (C):** `docs/INFORME_SECCION_AARON.md` (67 comprobaciones, 0 discrepancias numéricas), `docs/INFORME_SECCION_AMIR.md` (29 comprobaciones, 0 discrepancias) y `results/RESULTADOS_FINALES.md` (17 comprobaciones, 0 discrepancias; el archivo coincide byte a byte con lo que regenera el script). Hay, sin embargo, **afirmaciones sin respaldo en `results/`** y cifras desactualizadas en textos de apoyo: están en C.6.
5. **Falta en el repositorio** la sección de Álvaro, la de Jarem y el resumen, la introducción y las conclusiones (D).

---

## A. Anexo de verificación (para pegar en el informe)

### Anexo A. Verificación numérica de los módulos (hito H2)

La Tabla A.1 reproduce `results/gradcheck.md`, que genera `experiments/reporte_gradcheck.py` con `manual_seed(1234)`, en float64 y con h = 10⁻⁵ (Ec. 14). Cada fila es un módulo, una pérdida o una red completa; «Tensores» cuenta los tensores verificados (parámetros y entrada), 83 en total.

**Cómo leer la columna «margen máx».** Para cada elemento, el margen es |g − ĝ| / (10⁻⁷·max(|g|, |ĝ|) + atol): el error observado dividido entre la tolerancia admitida, que es la relativa de la Ec. 14 más una tolerancia absoluta de redondeo. La columna da el máximo sobre los elementos concluyentes del módulo. **Menor que 1 aprueba**; cuanto más cerca de 1, menos holgura. El mayor margen de la tabla es 0.35 (BatchNorm2d) y las 25/25 filas quedan por debajo de 1.

**Tabla A.1.** Hito H2: gradient checking de cada módulo (float64, h = 10⁻⁵, Ec. 14).

| Módulo | Derivación | Tensores | Estado | margen máx | máx r (Ec. 14 pura) | máx abs(g − ĝ) | Nota |
|---|---|---:|:---:|---:|---:|---:|---|
| Linear | Ec. 13 / Tabla 4 | 3 | ✔ PASS | 0.01 | 1.1e-09 | 9.5e-11 |  |
| Sigmoid | Tabla 3 | 1 | ✔ PASS | 0.00 | 5.0e-10 | 3.9e-11 |  |
| Tanh | Tabla 3 | 1 | ✔ PASS | 0.02 | 2.1e-09 | 1.1e-10 |  |
| ReLU | Tabla 3 | 1 | ✔ PASS | 0.00 | 3.9e-10 | 4.9e-11 | input: 16/30 elem. bajo resolución |
| LeakyReLU | Tabla 3 | 1 | ✔ PASS | 0.10 | 3.5e-08 | 6.6e-11 |  |
| GELU | Tabla 3 | 1 | ✔ PASS | 0.03 | 3.4e-09 | 5.5e-11 |  |
| Dropout (máscara fija) | Ec. 21 | 1 | ✔ PASS | 0.01 | 1.1e-09 | 8.6e-11 | input: 10/24 elem. bajo resolución |
| BatchNorm1d (train) | Ec. 22 | 3 | ✔ PASS | 0.19 | 2.6e-03 | 1.8e-10 |  |
| BatchNorm1d (eval) | Ec. 22 | 3 | ✔ PASS | 0.04 | 5.5e-09 | 2.3e-10 |  |
| BatchNorm2d | Ec. 22 | 3 | ✔ PASS | 0.35 | 1.5e-03 | 1.6e-09 |  |
| LayerNorm | Sec. 3.6 | 3 | ✔ PASS | 0.28 | 1.5e-04 | 3.0e-10 |  |
| Conv2d s=1 p=1 | Ec. 24 | 3 | ✔ PASS | 0.02 | 9.5e-09 | 3.0e-10 |  |
| Conv2d s=2 p=1 | Ec. 24 | 3 | ✔ PASS | 0.02 | 4.6e-09 | 1.5e-10 |  |
| MaxPool2d | Sec. 3.7.1 | 1 | ✔ PASS | 0.00 | 4.6e-10 | 5.9e-11 | input: 72/96 elem. bajo resolución |
| AvgPool2d | Sec. 3.7.1 | 1 | ✔ PASS | 0.00 | 2.6e-10 | 2.6e-11 |  |
| RNN (BPTT) | Ec. 25 | 4 | ✔ PASS | 0.02 | 2.1e-08 | 2.1e-10 |  |
| LSTM (BPTT) | Ec. 27 | 3 | ✔ PASS | 0.08 | 2.1e-08 | 1.1e-10 |  |
| MultiHeadAttention | Ec. 29 | 9 | ✔ PASS | 0.04 | 1.1e-08 | 1.9e-10 | Wk.b: inconcluso (|g| bajo resolución) |
| MHA causal | Ec. 28-29 | 9 | ✔ PASS | 0.06 | 9.6e-08 | 2.6e-10 | Wk.b: inconcluso (|g| bajo resolución) |
| Residual | Ec. 30 | 3 | ✔ PASS | 0.02 | 2.5e-09 | 2.0e-10 |  |
| TransformerBlock pre-LN | Sec. 3.7.4 | 17 | ✔ PASS | 0.18 | 9.9e-08 | 1.1e-09 | block.layers.0.fn.sub.layers.0.Wk.b: inconcluso (|g| bajo resolución) |
| Softmax + CE | Prop. 1 | 1 | ✔ PASS | 0.00 | 3.2e-10 | 7.5e-12 |  |
| CE + label smoothing | Sec. 3.6 | 1 | ✔ PASS | 0.00 | 1.4e-10 | 8.6e-12 |  |
| MSE | Sec. 3.1 | 1 | ✔ PASS | 0.00 | 8.6e-11 | 6.7e-12 |  |
| CNN completa + CE | Alg. 1 | 6 | ✔ PASS | 0.01 | 1.0e-09 | 1.1e-10 |  |

**Criterio.** Cada elemento se clasifica con atol = 2·ε·max(M, 1)/h, M = Σ|f(X)·G| (masa de la suma que forma L) o |L| para pérdidas: *inconcluso* si max(|g|, |ĝ|) < atol (gradiente bajo la resolución numérica), *falla* si |g − ĝ| > 1e-7·max(|g|, |ĝ|) + atol, *correcto* en otro caso. *margen máx*: máx |g − ĝ| / (1e-7·max(|g|, |ĝ|) + atol) sobre elementos concluyentes (< 1 aprueba; muestra qué tan cerca del umbral quedó cada módulo). *máx r (Ec. 14 pura)*: error relativo sin ajuste; puede superar 1e-7 en elementos con |g| pequeño, donde domina el redondeo. El sesgo de W_K en atención es inconcluso porque su gradiente es 0 por estructura (softmax es invariante a sumar una constante por fila); un test aparte verifica |g| < 1e-12.

*Nota de formato.* La columna «Nota» contiene `|g|` sin escapar, tal como la genera `reporte_gradcheck.py`; si el conversor a PDF o a Typst parte la tabla en esas filas, escribir `\|g\|` o quitar la columna (la sección de Amir la omite).

**Lectura de la tabla.**

- **Ec. 14 pura.** En 22 de 25 filas el error relativo máximo sin ajustes es ≤ 10⁻⁷. Lo superan BatchNorm1d (train) (2.6e-03); BatchNorm2d (1.5e-03); LayerNorm (1.5e-04): son filas en las que el peor elemento tiene un gradiente diminuto (como el del caso 3 de la bitácora, g ≈ 7·10⁻⁷) y el redondeo de la diferencia centrada, ≈ 2ε·M/h, es mayor que |g − ĝ|. Por eso el criterio del informe es el margen, que en esas filas es menor que 1.
- **Tensores inconclusos.** 3 tensores son INCONCLUSIVE: `Wk.b` de MultiHeadAttention, `Wk.b` de MHA causal, `block.layers.0.fn.sub.layers.0.Wk.b` de TransformerBlock pre-LN. Es el sesgo de W_K de la atención: su gradiente es exactamente 0 porque la softmax es invariante a sumar una constante por fila, así que no hay nada que medir; un test aparte verifica |g| < 10⁻¹² (`tests/test_gradcheck.py`). La columna «Nota» lista además los elementos sueltos bajo resolución (g = ĝ ≈ 0) de ReLU, Dropout y MaxPool2d; esos tensores quedan en PASS porque el resto de sus elementos es concluyente.
- **Reproducción.** `uv run python experiments/reporte_gradcheck.py` regenera la tabla; la salida es determinista (dos ejecuciones seguidas dan el mismo archivo).

### Anexo B. Bitácora de depuración (resumen)

El registro completo, con el detalle de cada caso, está en `docs/BITACORA_DEPURACION.md`. Documenta los errores que aparecieron al pasar del avance (teoría) al código, cómo se detectaron y cómo se corrigieron, y muestra tanto que el gradient checking detecta errores reales como dónde están sus límites. Los casos 1–5 salieron del propio gradient checking o de su uso; los casos 6–20 los encontraron las pruebas de casos límite (`tests/test_casos_limite.py` y `tests/test_casos_limite_2.py`), porque el gradient checking solo prueba que `backward` es la derivada de `forward` con entradas normales: no ve errores de estado, de formas, de modos train/eval ni de estabilidad numérica en valores extremos.

**Tabla B.1.** Los 20 casos de la bitácora, con su numeración original.

| # | Módulo | Síntoma | Causa | Cómo se detectó | Corrección |
|--:|---|---|---|---|---|
| 1 | `nn/recurrent.py` (LSTM) | Error relativo ≈ 1.9 en `W`, `b` y la entrada, **incluso con T = 1** | En `backward` se intercambiaron las derivadas de la celda: `di = dc*i`, `dg = dc*g`. Por la Ec. 27, c = f⊙c₋₁ + i⊙g, luego ∂c/∂i = g y ∂c/∂g = i | `test_lstm_bptt`; se aisló con T = 1 y n_h = 1: el gradiente de la compuerta o coincidía con el numérico y los de i y g no (detalle abajo) | `di, dg = dc*g, dc*i` |
| 2 | `utils/gradcheck.py` | `Wk.b` de la atención falla con r ≈ 4·10⁻³, pero \|g − ĝ\| ≈ 4·10⁻¹¹ | **No era un error del backward.** ∂L/∂b_K = 0 exactamente: qᵀ(k + b) suma qᵀb a toda una fila de S y la softmax es invariante a eso. La Ec. 14 divide ruido de redondeo entre el piso 10⁻⁸ | Análisis teórico del resultado (Sec. 3.7.3) | Ese tensor se informa como *inconcluso* y se verifica aparte (\|g\| < 10⁻¹²) |
| 3 | `utils/gradcheck.py` | BatchNorm/LayerNorm: r ≈ 10⁻³ en un elemento de la entrada | El elemento tenía g ≈ 7·10⁻⁷ y \|L\| ≈ 101. El error de redondeo de la diferencia centrada (≈ 2ε\|L\|/h ≈ 4·10⁻⁹) supera \|g − ĝ\| = 1.1·10⁻⁹: la diferencia no es medible | Se imprimieron el peor elemento, g, ĝ y L | Tolerancia absoluta de redondeo, además de la relativa 10⁻⁷ (ver casos 12–13) |
| 4 | `utils/gradcheck.py` | La primera versión del ajuste daba 0.0 en **todos** los módulos | Un piso fijo atol = 10⁻⁹, demasiado grande, ocultaba diferencias medibles | Revisión del reporte: «todo 0.00 es sospechoso» | Se eliminó el piso fijo |
| 5 | `tests/` (CNN de extremo a extremo) | `ValueError: matmul ... 16 vs 4` | Error del test, no del framework: 6×6 →conv p=1→ 6×6 →pool→ 3×3 →conv 3×3→ **1×1**, no 2×2 | Traza del error | `Linear(4·1·1, 3)` |
| 6 | `losses.py` (BCE) | z (4,1), y (4,) ⇒ gradiente (4,4), sin error | Broadcasting silencioso | Pruebas de casos límite | Formas iguales obligatorias (también en MSE) |
| 7 | `losses.py` (CE) | Logits [10¹⁶, 10¹⁶] ⇒ pérdida 0 en vez de ln 2 | Cancelación catastrófica LSE(z) − yᵀz | Pruebas de casos límite | Centrar los logits (la Prop. 1 es invariante a desplazamientos) |
| 8 | `nn/norm.py` (BatchNorm) | `dx` distinto si se llama `eval()` entre forward y backward; con m = 1, `running_var` → 0 | Modo leído en backward; varianza de un solo valor | Pruebas de casos límite | Modo guardado en la caché; `ValueError` con m = 1 en train |
| 9 | `core.py` | `b` de forma (1,) cargado como [7, 7] | Broadcasting en `load_state_dict` | Pruebas de casos límite | Forma exacta obligatoria |
| 10 | LSTM / BCE | σ(−40) = 0 | Sigmoide calculada vía tanh | Pruebas de casos límite | Sigmoide estable por ramas |
| 11 | `tests/` | Una prueba con desplazamiento de 10¹⁶ fallaba con cualquier implementación | `1e16 + 1` no es representable en float64 (espaciado 2) | Pruebas de casos límite | Desplazamiento ≤ 10¹² + caso [10¹⁶, 10¹⁶] → ln 2 |
| 12 | `utils/gradcheck.py` | **El gradcheck aprobaba un backward erróneo**: f(x) = x + 10¹² con backward = 0 ⇒ error 0.0 | La tolerancia de redondeo contaba como exacta toda diferencia < atol; aquí atol ≈ 44 y \|g − ĝ\| = 1 | Pruebas de casos límite | Tres estados por elemento: **PASS / FAIL / INCONCLUSIVE**. Si max(\|g\|, \|ĝ\|) < atol, el elemento es inconcluso; un tensor sin elementos concluyentes no aprueba |
| 13 | `utils/gradcheck.py` | Tras el cambio 12, `Wk.b` (MHA no causal) dio FAIL: ruido 7.8·10⁻¹¹ > atol 5.5·10⁻¹¹ | atol = 2ε\|L\|/h subestima el redondeo: L = Σ f·G tiene cancelaciones. En 40 semillas el ruido llegó a 3.6·atol | Pruebas de casos límite | atol = 2ε·M/h con M = Σ\|f·G\|: razón máxima 0.24. La tabla H2 informa el **margen** \|g − ĝ\|/(10⁻⁷\|g\| + atol) |
| 14 | `utils/gradcheck.py` | Dropout sin congelar: error ≈ 1; BN cambiaba `running_var`; parámetros float32 daban r ≈ 1.4·10⁻³ | Máscara nueva en cada forward; buffers no restaurados; precisión mezclada | Pruebas de casos límite | Contexto `_Frozen`: congela Dropout, restaura buffers y parámetros, `TypeError` si no es float64 |
| 15 | `train.py` | Exactitud de 4.0 (400 %) en clasificación por tokens | Aciertos de m·T tokens divididos entre m secuencias | Pruebas de casos límite | Se divide entre el número de etiquetas |
| 16 | `train.py` | `evaluate()` dejaba en `train()` un modelo que estaba en `eval()`; `EarlyStopping(mode="min")` vigilaba `val_acc` | Modo no restaurado; métrica fija en `fit` | Pruebas de casos límite | Modo restaurado con `try/finally`; parámetro `monitor` |
| 17 | `data.py` | `char_batches` nunca elegía el último inicio válido y fallaba con N = T + 1 | Extremo exclusivo N − T − 1 en vez de N − T | Pruebas de casos límite | `integers(0, N − T)` |
| 18 | `data.py` (CIFAR-10) | La media y la desviación incluían las imágenes de validación | Normalización antes de separar | Pruebas de casos límite | Se separa la validación antes de estimar |
| 19 | Activaciones | σ'(40) = 0, tanh'(20) = 0, GELU(−10) = −0, ReLU(−∞) = NaN | 1 − σ y 1 − tanh² se redondean a 0; 1 + erf(·) cancela; −∞·0 | Pruebas de casos límite | σ' = q/(1+q)², tanh' = 4q/(1+q)², Φ = erfc(−z/√2)/2, `np.maximum` |
| 20 | `nn/container.py` | `Residual(Linear(4,1))` sumaba (3,1) a (3,4) sin error | Broadcasting en el atajo | Pruebas de casos límite | Formas iguales obligatorias |

*Nota sobre el caso 2.* Las cifras r ≈ 4·10⁻³ y |g − ĝ| ≈ 4·10⁻¹¹ son las de la primera versión del verificador. Con la tabla H2 vigente (`results/gradcheck.json`), `Wk.b` de `MultiHeadAttention` da r = 8.9e-03 y |g − ĝ| = 8.9e-11, y en `TransformerBlock` r = 3.6e-02 y |g − ĝ| = 3.6e-10: la conclusión es la misma, porque en todos los casos el error absoluto está muy por debajo de la resolución numérica. *Nota sobre el caso 12.* El valor atol ≈ 44 es de la primera versión; con la masa M = Σ|f·G| del caso 13, la misma prueba da atol ≈ 3·10² y sigue siendo INCONCLUSIVE.

**Lectura de la bitácora** (síntesis del integrador, no está en `docs/BITACORA_DEPURACION.md`). Solo el caso 1 es un error de `backward` de una capa hallado por el gradient checking. Los casos 2–4 y 12–14 corrigen o precisan el propio verificador; los casos 5 y 11 son errores de los tests; los casos 6–10, 15–20 son errores de formas, estado, modos, estabilidad numérica o datos que el gradient checking no puede ver.

**Detalle del caso 1 (LSTM).** Con una sola unidad, un paso temporal y G = 1, se comparó ∂h/∂b para cada compuerta:

| Compuerta | Analítico | Numérico | |
|---|---:|---:|:---:|
| f | 0.0000 | 0.0000 | (c₋₁ = 0, correcto) |
| i | 0.0303 | −0.0446 | ✘ |
| g | −0.1163 | 0.0790 | ✘ |
| o | −0.0536 | −0.0536 | ✔ |

El valor 0.0303 = dc·**i**·i(1 − i) confirmó que se multiplicaba por la compuerta equivocada. Un error de índice o de variable **no impide que el modelo entrene**: la red aprende algo igualmente, por eso hace falta verificar cada `backward`.

**Controles negativos.** `tests/test_components.py` comprueba que el gradient checking sí detecta errores: una `Tanh` con derivada `1 − a` (falta el cuadrado) y una `Linear` cuyo gradiente de entrada está escalado por 0.999 (error del 0.1 %) fallan el umbral, mientras que el gradiente de `W` correcto lo supera.

**Comprobaciones adicionales** (de la misma bitácora): `Conv2d` por im2col coincide con el bucle directo de la Ec. 23 (`test_conv2d_matches_naive_loop`); las varianzas empíricas de los inicializadores quedan dentro del 5 % de la Tabla 5 y la inicialización ortogonal tiene todos los valores singulares iguales a la ganancia; el primer paso de Adam es η·sign(g); Adam + L2 ≠ AdamW con los mismos λ; en Dropout 𝔼[ã] = a y en eval es la identidad; en la máscara causal la parte triangular superior de A es 0 y cada fila suma 1.

*Fin del texto para pegar de la parte A.*

---

## B. Textos de ajuste exigidos por `Tarea-Amir.md`

### B.1 Weights & Biases

**Qué dice el avance.** El avance menciona W&B en tres lugares, no solo en la Sec. 3.8: el objetivo (vii) de la Sec. 1.2 («registrando los experimentos con Weights & Biases»), la Sec. 1.3 (wandb para métricas, hiperparámetros e histogramas de pesos y gradientes) y la Sec. 3.8 («el seguimiento de los experimentos (pérdidas, normas de gradiente, histogramas) se registra con la herramienta wandb»). Si la introducción o los objetivos del informe (los escribe Álvaro) repiten el objetivo (vii), hay que ajustarlos igual.

**Evidencia recogida.**

| Fuente | Hallazgo |
|---|---|
| `results/*.json` (`grep -il wandb`) | Solo cinco archivos contienen la palabra, todos con `"wandb": false` en su `config`: `h1_mnist_mlp.json`, `h1_fashion_mlp.json`, `exp_cnn_mnist.json`, `exp_cnn_fashion.json`, `exp_cnn_cifar10.json`. Son todas las corridas que existen de los dos scripts que aceptan la opción. |
| `experiments/` | `--wandb` solo existe en `exp_mnist_mlp.py` (l. 38) y `exp_cnn.py` (l. 39); `make_logger` (que crea el `WandbLogger`) solo lo llaman esos dos. Shakespeare, optimizadores, varianza, regularización y gradcheck no tienen la opción. |
| `dlcero/train.py` | `WandbLogger` (l. 48–75) existe y degrada a no-op si `wandb` no está instalado. Su método `log_histograms` **no lo llama nadie** (ni `fit` ni los scripts) y ninguna prueba cubre el registrador. |
| Entorno de esta máquina | `wandb` no está instalado en `.venv` (`ModuleNotFoundError`), no hay carpeta `wandb/` (aparece en `.gitignore`), ni `~/.netrc` ni `~/.config/wandb`. |
| `git log` | Ningún mensaje de commit menciona W&B; las únicas apariciones son el código del primer commit, la nota del `README.md` y el extra opcional de `pyproject.toml`. |
| `Tarea-Jarem.md` l. 41 | La casilla «capturas de Weights & Biases» sigue sin marcar. |

**Veredicto: no se usó W&B en ninguna corrida que respalde el informe.** Límite de la evidencia: cada corrida sobrescribe su JSON, así que una corrida con `--wandb` en otra computadora que luego se repitió sin la opción no dejaría rastro; el único que podría haber hecho esa corrida es Jarem (CNN), y su casilla opcional está sin marcar. Una pregunta de confirmación a Jarem cierra el punto. Si alguien llega a correr con `--wandb` antes de la entrega, el JSON de esa corrida dirá `"wandb": true` y este párrafo debe cambiar.

**Texto para el informe** (va en la Sec. de diseño o en «Limitaciones y desviaciones respecto al avance»):

> **Seguimiento de los experimentos.** El avance proponía registrar los experimentos con Weights & Biases (objetivo vii, Sec. 1.3 y 3.8). En las corridas que sustentan este informe no se usó: las cinco corridas de los dos scripts que aceptan la opción (`exp_mnist_mlp.py` y `exp_cnn.py`: MLP en MNIST y en Fashion-MNIST; CNN en MNIST, Fashion-MNIST y CIFAR-10) se ejecutaron sin `--wandb`, y su configuración lo deja anotado (`"wandb": false` en `results/*.json`). El seguimiento se hizo con archivos. Cada corrida de clasificación guarda en `results/*.json` su configuración y su historial completo por época (pérdida, exactitud, tasa de aprendizaje, norma del gradiente, tiempo y brecha; es la lista que devuelve `fit()`, los mismos registros que recibe `HistoryLogger`), y los experimentos que no pasan por `fit()` (Shakespeare, optimizadores, varianza, regularización y verificación) guardan sus propias series en su JSON. Todas las cifras del informe se leen de esos archivos. La integración con W&B sí está implementada como un registrador desacoplado, `WandbLogger` (`dlcero/train.py`): se activa con `--wandb` (solo lo aceptan `exp_mnist_mlp.py` y `exp_cnn.py`) y se desactiva sin error si `wandb` no está instalado. No se ejercitó en las corridas finales, y el método que enviaría los histogramas de pesos y gradientes (`log_histograms`) existe pero ningún script lo invoca, de modo que esos histogramas no se registraron.

*Matiz respecto a `Tarea-Amir.md`.* La tarea dice «historial en `results/*.json` (`HistoryLogger`)». En los scripts el JSON guarda el valor de retorno de `fit()` y no el objeto `HistoryLogger`; ambos reciben el mismo registro por época, por eso el texto dice «los mismos registros que recibe `HistoryLogger`».

### B.2 Cronograma (hito H3)

**Qué dice el avance.** Sec. 4: «Fase 3: Experimentos (9–29 de noviembre) … El hito H3 congela los resultados el 29 de noviembre». Y al final de la sección: «un retraso en cualquiera de ellos [H1, H2, H3] desplaza todas las tareas que dependen de él». La Fase 4 (cierre) iba del 23 de noviembre al 7 de diciembre.

**Lo que muestra el historial de git** (fechas de commit; el repositorio empieza el 3 de diciembre, así que el trabajo de octubre y noviembre no es rastreable aquí):

| Fecha | Commit | Contenido |
|---|---|---|
| 03/12 21:07 | `f167d17` | Primer commit: paquete `dlcero`, 110 tests, experimentos H1 y H2, bitácora, tareas y `results/` con las primeras corridas (Shakespeare con texto de respaldo). |
| 04/12 00:25–00:57 | `a178b44`, `9820feb` | Tarea de Álvaro y ajustes de las tareas y los scripts. |
| 04/12 11:22 | `7767385` | Jarem: CNN en MNIST, Fashion-MNIST y CIFAR-10, MLP en Fashion-MNIST y `results/RESULTADOS_FINALES.md` con las **cuatro filas de Shakespeare «pendiente»** (corpus de respaldo). |
| 06/12 11:02 | `41cef38`, `27af405` | Aarón: Shakespeare con tiny Shakespeare (4 JSON), optimizadores re-ejecutados y `RESULTADOS_FINALES.md` completado. |
| 06/12 (sin commit) | — | H1 (98.45 % → 98.39 %) y H2 re-corridos. |

**Evidencia de la causa del retraso: ninguna.** Se buscó (`retras`, `congel`, `H3`, `29 de nov`, `cronograma`, `demor`, `atras`) en todos los `.md`, `.py` y `.toml`, en los mensajes de commit y en los cuatro `Tarea-*.md`: lo único que aparece es el calendario de las tareas, que da el viernes 4 como fecha de «resultados congelados». Ningún documento ni commit dice por qué H3 se desplazó del 29 de noviembre. **No se inventó una causa**: va el marcador literal `[CAUSA: completar con el equipo]` y alguien del equipo tiene que rellenarlo.

**Texto para el informe** (versión pedida por `Tarea-Amir.md`):

> **Cronograma.** El avance fijaba el hito H3 (resultados congelados) para el 29 de noviembre; los resultados se congelaron el 4 de diciembre, cinco días después, [CAUSA: completar con el equipo]. La entrega del 7 de diciembre no cambió.

**Variante ajustada al historial de git** (recomendada, porque el informe cita cifras generadas el 6 de diciembre; la propia sección de Aarón lo declara: «Corridas del 06/12/2026»):

> **Cronograma.** El avance fijaba el hito H3 (resultados congelados) para el 29 de noviembre. Los resultados de clasificación se congelaron el 4 de diciembre, cinco días después; los de modelado de lenguaje en tiny Shakespeare y los de optimizadores se completaron el 6 de diciembre, y H1 y H2 se volvieron a ejecutar ese mismo día, [CAUSA: completar con el equipo]. La entrega del 7 de diciembre no cambió.

### B.3 Otros ajustes detectados al buscar lo anterior

- La sección de Álvaro (resumen, introducción, objetivos) no puede decir «se registraron con W&B»; revisar el objetivo (vii) del avance.
- Hay que citar H1 con la cifra vigente de `results/h1_mnist_mlp.json` (98.39 %), no con el 98.45 % que aún figura en `Tarea-Amir.md` (l. 31). La sección de Amir ya declara que la corrida no es reproducible bit a bit.
- SciPy figura como dependencia obligatoria en `pyproject.toml` y como «opcional» en `requirements.txt`; se usa solo para `erfc` en GELU (hay respaldo con `math.erfc`). Quien escriba «solo NumPy» en el informe debe añadir esa salvedad (la sección de Amir la tiene).

---

## C. Auditoría de cifras

### C.1 Método y alcance

- **Lectura:** cada cifra se recalculó desde `results/*.json` (y `results/gradcheck.md` para H2) con un script en Python de solo lectura; el redondeo de la comparación es el del documento auditado. Las filas de las tablas siguientes agrupan las celdas de una misma fila de la tabla original.
- **Qué no es `results/`:** cuando una cifra depende del código y no de un JSON (hiperparámetros fijados en un script, conteos de parámetros, tamaño del corpus), se indica y se anota cómo se verificó.
- **Reproducciones propias:** para afirmaciones sin respaldo en `results/` se reprodujo el cálculo en copias del repositorio dentro del directorio temporal, sin tocar `results/`.
- **Pruebas:** `uv run pytest -q tests` da **110 passed** (4.5 s) en el estado auditado.

### C.2 `results/RESULTADOS_FINALES.md` frente a los JSON

**Regeneración.** Se ejecutó `experiments/make_resultados_finales.py` sobre una copia de los JSON actuales de `results/` (en un directorio temporal, sin tocar el original) y el archivo producido es **idéntico byte a byte** a `results/RESULTADOS_FINALES.md` del árbol de trabajo (`filecmp`, sin diferencias).

**Comprobación independiente celda a celda** (17 comprobaciones, 0 discrepancias):

| Línea | Fila / cifra de `RESULTADOS_FINALES.md` | Campo de `results/` | En el .md | Recalculado | ¿Coincide? |
|---:|---|---|---|---|:---:|
| 9 | MNIST, MLP (H1) | `h1_mnist_mlp.json › config.epochs, config.n_train; len(history)=15` | 15 / todo (55,000) | 15 / todo (55,000) | ✔ |
| 9 | MNIST, MLP (H1) | `h1_mnist_mlp.json › test_acc` | 98.39 % | 98.39 % | ✔ |
| 10 | MNIST, CNN | `exp_cnn_mnist.json › config.epochs, config.n_train; len(history)=3` | 3 / todo (55,000) | 3 / todo (55,000) | ✔ |
| 10 | MNIST, CNN | `exp_cnn_mnist.json › test_acc` | 98.89 % | 98.89 % | ✔ |
| 11 | Fashion-MNIST, CNN | `exp_cnn_fashion.json › config.epochs, config.n_train; len(history)=5` | 5 / todo (55,000) | 5 / todo (55,000) | ✔ |
| 11 | Fashion-MNIST, CNN | `exp_cnn_fashion.json › test_acc` | 91.20 % | 91.20 % | ✔ |
| 12 | CIFAR-10, CNN | `exp_cnn_cifar10.json › config.epochs, config.n_train; len(history)=10` | 10 / 20,000 | 10 / 20,000 | ✔ |
| 12 | CIFAR-10, CNN | `exp_cnn_cifar10.json › test_acc` | 65.87 % | 65.87 % | ✔ |
| 13 | Fashion-MNIST, MLP (comparacion) | `h1_fashion_mlp.json › config.epochs, config.n_train; len(history)=15` | 15 / todo (55,000) | 15 / todo (55,000) | ✔ |
| 13 | Fashion-MNIST, MLP (comparacion) | `h1_fashion_mlp.json › test_acc` | 89.58 % | 89.58 % | ✔ |
| 19 | Shakespeare, RNN | `exp_char_rnn.json › config.iters, config.batch, final_val_loss, corpus` | 600 / 32 / 1.9515 / tiny Shakespeare | 600 / 32 / 1.9515 / tiny Shakespeare | ✔ |
| 20 | Shakespeare, LSTM | `exp_char_lstm.json › config.iters, config.batch, final_val_loss, corpus` | 600 / 32 / 2.1119 / tiny Shakespeare | 600 / 32 / 2.1119 / tiny Shakespeare | ✔ |
| 21 | Shakespeare, Transformer | `exp_char_transformer.json › config.iters, config.batch, final_val_loss, corpus` | 600 / 32 / 1.9672 / tiny Shakespeare | 600 / 32 / 1.9672 / tiny Shakespeare | ✔ |
| 22 | Shakespeare, RNN sin recorte | `exp_char_rnn_noclip.json › config.iters, config.batch, final_val_loss, corpus` | 600 / 32 / 1.9649 / tiny Shakespeare | 600 / 32 / 1.9649 / tiny Shakespeare | ✔ |
| 27 | Tiempo por época, MNIST | `exp_cnn_mnist.json › history[i].time_s` | 60.1 / 59.6 / 60.8 / 3 | 60.1 / 59.6 / 60.8 / 3 | ✔ |
| 28 | Tiempo por época, Fashion-MNIST | `exp_cnn_fashion.json › history[i].time_s` | 60.5 / 59.3 / 62.4 / 5 | 60.5 / 59.3 / 62.4 / 5 | ✔ |
| 29 | Tiempo por época, CIFAR-10 | `exp_cnn_cifar10.json › history[i].time_s` | 34.4 / 33.0 / 37.5 / 10 | 34.4 / 33.0 / 37.5 / 10 | ✔ |

**Observaciones.**

- «Épocas» es el valor configurado (`config.epochs`); coincide con `len(history)` en las cinco corridas de clasificación, es decir, la parada temprana no actuó en ninguna.
- Los totales «todo (55,000)» están **escritos a mano en el generador** (`make_resultados_finales.py`, constantes 55000 y 45000), no salen de los JSON. Son correctos (60,000 imágenes menos `n_val = 5000` en `load_mnist` y `load_fashion_mnist`), pero no tienen un campo de respaldo en `results/`.
- «Una sola semilla (0)» también es una constante del texto: `h1_*.json` guarda `seed: 0`, pero `exp_cnn_*.json` no tiene el campo (la semilla está fija en el script: `dl.manual_seed(0)`).
- El archivo cubre solo clasificación y Shakespeare. Las cifras de optimizadores, varianza, regularización y verificación vienen directamente de sus JSON (`exp_optim_cuadratica.json`, `exp_optimizadores_mnist.json`, `exp_varianza.json`, `exp_regularizacion.json`, `gradcheck.json`) y se auditan en C.3–C.5.
- El archivo en el árbol de trabajo ya refleja la re-corrida de H1 (98.39 %); está **sin confirmar** en git (ver D).

### C.3 `docs/INFORME_SECCION_AARON.md`

67 comprobaciones numéricas, 0 discrepancias. Las líneas son las del archivo tal como está en `HEAD` (`git status` no lo marca como modificado; SHA-256 en la cabecera).

| Cifra citada (fila) | Línea | Archivo y campo de `results/` | Valor en el doc | Valor real | ¿Coincide? |
|---|---:|---|---|---|:---:|
| SGD (η=0.07) | 29 | `exp_optim_cuadratica.json` › «SGD (η=0.07)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 1.32·10⁻³ / 9.8·10⁻¹⁹ / 110 | 1.32·10⁻³ / 9.8·10⁻¹⁹ / 110 | ✔ |
| Momentum (η=0.03, β=0.7) | 30 | `exp_optim_cuadratica.json` › «Momentum (η=0.03, β=0.7)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 2.28·10⁻⁸ / 3.8·10⁻⁴⁶ / 44 | 2.28·10⁻⁸ / 3.8·10⁻⁴⁶ / 44 | ✔ |
| Nesterov (η=0.03, β=0.7) | 31 | `exp_optim_cuadratica.json` › «Nesterov (η=0.03, β=0.7)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 2.87·10⁻⁷ / 1.9·10⁻⁴⁰ / 57 | 2.87·10⁻⁷ / 1.9·10⁻⁴⁰ / 57 | ✔ |
| AdaGrad (η=0.5) | 32 | `exp_optim_cuadratica.json` › «AdaGrad (η=0.5)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 1.19·10⁻² / 1.1·10⁻¹² / 158 | 1.19·10⁻² / 1.1·10⁻¹² / 158 | ✔ |
| RMSProp (η=0.05, ρ=0.9) | 33 | `exp_optim_cuadratica.json` › «RMSProp (η=0.05, ρ=0.9)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 5.10·10⁻¹ / 8.1·10⁻³ / 113 | 5.10·10⁻¹ / 8.1·10⁻³ / 113 — primer paso con f−f*<1e-6 (no sostenido): RMSProp lo cruza en 113 y luego oscila hasta 8.1·10⁻³ | ✔ |
| RMSProp + coseno | 34 | `exp_optim_cuadratica.json` › «RMSProp + coseno» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 5.74·10⁻¹ / 1.0·10⁻³¹ / 122 | 5.74·10⁻¹ / 1.0·10⁻³¹ / 122 | ✔ |
| Adam (η=0.1) | 35 | `exp_optim_cuadratica.json` › «Adam (η=0.1)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 2.57·10⁻² / 5.5·10⁻¹³ / 157 | 2.57·10⁻² / 5.5·10⁻¹³ / 157 | ✔ |
| Adam + coseno (η=0.1) | 36 | `exp_optim_cuadratica.json` › «Adam + coseno (η=0.1)» › `gap_60`, `gap_300`, `first_step_below_1e-6` | 3.24·10⁻² / 2.2·10⁻⁹ / 162 | 3.24·10⁻² / 2.2·10⁻⁹ / 162 | ✔ |
| SGD (η=0.1) | 49 | `exp_optimizadores_mnist.json` › «SGD (η=0.1)» › `val_acc[4]`, `test_acc`, `weight_norm` | 95.98 / 96.65 / 29.8 | 95.98 / 96.65 / 29.8 | ✔ |
| Momentum (η=0.01, β=0.9) | 50 | `exp_optimizadores_mnist.json` › «Momentum (η=0.01, β=0.9)» › `val_acc[4]`, `test_acc`, `weight_norm` | 96.26 / 96.85 / 29.8 | 96.26 / 96.85 / 29.8 | ✔ |
| Nesterov (η=0.01, β=0.9) | 51 | `exp_optimizadores_mnist.json` › «Nesterov (η=0.01, β=0.9)» › `val_acc[4]`, `test_acc`, `weight_norm` | 96.16 / 96.89 / 29.8 | 96.16 / 96.89 / 29.8 | ✔ |
| AdaGrad (η=0.01) | 52 | `exp_optimizadores_mnist.json` › «AdaGrad (η=0.01)» › `val_acc[4]`, `test_acc`, `weight_norm` | 97.30 / 97.69 / 33.1 | 97.30 / 97.69 / 33.1 | ✔ |
| RMSProp (η=1e-3) | 53 | `exp_optimizadores_mnist.json` › «RMSProp (η=1e-3)» › `val_acc[4]`, `test_acc`, `weight_norm` | 97.42 / 97.66 / 38.1 | 97.42 / 97.66 / 38.1 | ✔ |
| Adam (η=1e-3) | 54 | `exp_optimizadores_mnist.json` › «Adam (η=1e-3)» › `val_acc[4]`, `test_acc`, `weight_norm` | 97.66 / 97.73 / 37.0 | 97.66 / 97.73 / 37.0 | ✔ |
| Adam + L2 (λ=1e-2) | 55 | `exp_optimizadores_mnist.json` › «Adam + L2 (λ=1e-2)» › `val_acc[4]`, `test_acc`, `weight_norm` | 94.14 / 94.73 / 7.8 | 94.14 / 94.73 / 7.8 | ✔ |
| AdamW (λ=1e-2) | 56 | `exp_optimizadores_mnist.json` › «AdamW (λ=1e-2)» › `val_acc[4]`, `test_acc`, `weight_norm` | 97.58 / 97.69 / 36.4 | 97.58 / 97.69 / 36.4 | ✔ |
| RNN (fila de la tabla) | 95 | `exp_char_rnn.json › final_val_loss, final_val_loss/ln 2, corpus, config(iters/batch/d/layers/seq/lr)` | 1.952 / 2.82 / tiny Shakespeare / 600/32/128/2/64/0.003 | 1.952 / 2.82 / tiny Shakespeare / 600/32/128/2/64/0.003 | ✔ |
| LSTM (fila de la tabla) | 96 | `exp_char_lstm.json › final_val_loss, final_val_loss/ln 2, corpus, config(iters/batch/d/layers/seq/lr)` | 2.112 / 3.05 / tiny Shakespeare / 600/32/128/2/64/0.003 | 2.112 / 3.05 / tiny Shakespeare / 600/32/128/2/64/0.003 | ✔ |
| Transformer (fila de la tabla) | 97 | `exp_char_transformer.json › final_val_loss, final_val_loss/ln 2, corpus, config(iters/batch/d/layers/seq/lr)` | 1.967 / 2.84 / tiny Shakespeare / 600/32/128/2/64/0.003 | 1.967 / 2.84 / tiny Shakespeare / 600/32/128/2/64/0.003 | ✔ |
| RNN sin recorte (fila de la tabla) | 98 | `exp_char_rnn_noclip.json › final_val_loss, final_val_loss/ln 2, corpus, config(iters/batch/d/layers/seq/lr)` | 1.965 / 2.83 / tiny Shakespeare / 600/32/128/2/64/0.003 | 1.965 / 2.83 / tiny Shakespeare / 600/32/128/2/64/0.003 | ✔ |
| RNN: val. en it. 100…600 | 101 | `exp_char_rnn.json › val_loss` | 2.31 → 2.12 → 2.00 → 1.96 → 1.96 → 1.95 | 2.31 → 2.12 → 2.00 → 1.96 → 1.96 → 1.95 | ✔ |
| LSTM: val. en it. 100…600 | 102 | `exp_char_lstm.json › val_loss` | 2.74 → 2.31 → 2.20 → 2.13 → 2.11 → 2.11 | 2.74 → 2.31 → 2.20 → 2.13 → 2.11 → 2.11 | ✔ |
| Transformer: val. en it. 100…600 | 103 | `exp_char_transformer.json › val_loss` | 2.56 → 2.30 → 2.12 → 2.00 → 1.97 → 1.97 | 2.56 → 2.30 → 2.12 → 2.00 → 1.97 → 1.97 | ✔ |
| RNN con recorte | 117 | `exp_char_rnn_recorte.json` › «con recorte (c = 1)» › `final_val_loss`, `max_grad_norm`, `n_iters_grad_norm_gt_1` | 1.952 / 3.03 / 17 | 1.952 / 3.03 / 17 | ✔ |
| RNN sin recorte | 118 | `exp_char_rnn_recorte.json` › «sin recorte» › `final_val_loss`, `max_grad_norm`, `n_iters_grad_norm_gt_1` | 1.965 / 2.70 / 19 | 1.965 / 2.70 / 19 | ✔ |
| 17 iteraciones con ‖g‖>1 «todas al inicio, durante el calentamiento» (T_w = 50) | 120 | `exp_char_rnn.json › grad_norm (índices de ‖g‖>1)` | todas en las primeras 50 it. | última en la it. 47 — iteraciones 1–13, 34, 43, 45 y 47 | ✔ |
| «luego bajó a ≈ 0.35» | 120 | `exp_char_rnn.json › grad_norm (media de las últimas 100 it.)` | 0.35 | 0.35 | ✔ |
| RNN − Transformer = 0.016 nats | 106 | `final_val_loss de exp_char_transformer.json y exp_char_rnn.json` | 0.016 | 0.016 | ✔ |
| LSTM «3.4 veces los parámetros de la RNN» (279,873 / 82,497) | 107 | `no está en results/; recalculado con CharModel(65, …).num_parameters()` | 3.4 | 3.4 — parámetros recalculados: 82,497 / 279,873 / 413,505 (coinciden con la tabla); el JSON no los guarda | ✔ |
| «600 iteraciones ≈ 1.2 millones de caracteres» | 106 | `config.iters·batch·seq = 600·32·64` | 1.2 | 1.2 — equivale a 1.10 pasadas del corpus completo (1,115,394) o 1.22 del 90 % de entrenamiento (1,003,854); las ventanas son aleatorias, «una sola pasada» es aproximado | ✔ |
| «5 lotes, unos 10 mil caracteres» de validación | 106 | `exp_char_lm.py: char_batches(va_ids, batch, seq, 5)` | 10240 | 10240 — no está en el JSON; sale del script | ✔ |

**Afirmaciones del texto sin cifra en `results/` o con matiz** (el encabezado del documento dice «Toda cifra sale de un JSON de `results/`»; estas son las excepciones):

| Línea | Afirmación | Estado |
|---:|---|---|
| 120 | «Una prueba adicional con η = 10⁻² (no guardada en `results/`) dio ‖g‖ máximo de 2.8 y pérdidas de 1.801 y 1.808» | **Sin respaldo en `results/`** (el propio texto lo dice). **Reproducida** en una copia: con η = 10⁻², RNN con recorte 1.8015 y sin recorte 1.8083, ‖g‖ máximo 2.79 sin recorte (2.25 con recorte), mismo corpus y semilla. Para citarla hay que guardarla; **cuidado:** `exp_char_lm.py` no pone el η en el nombre del archivo, así que `--lr 1e-2` con recorte 1 **sobrescribiría `results/exp_char_rnn.json`**; hay que renombrar o copiar antes. Si no se guarda, borrar la frase o decir «prueba exploratoria no incluida en los resultados». |
| 91 | 1,115,394 caracteres, vocabulario de 65, 90 % / 10 % | **Los JSON no lo guardan** (solo `"corpus": "tiny Shakespeare"`). Verificado descargando el corpus: 1,115,394 caracteres, 65 símbolos distintos; el 90 % son 1,003,854 caracteres de entrenamiento y 111,540 de validación (`split = int(0.9·N)` en el script). |
| 93–98 | Parámetros 82,497 / 279,873 / 413,505 | **No están en `results/`** (la consola de `exp_char_lm.py` los imprime, el JSON no). Verificados reconstruyendo `CharModel(65, …).num_parameters()`: coinciden los tres. |
| 91, 68 | 4 cabezas; AdamW λ = 10⁻²; `WarmupCosine` con T_w = 50 y T = iteraciones | Son constantes del script (`n_heads=4`, `weight_decay=1e-2`, `warmup=50`), no campos del JSON; correctos. |
| 33 | RMSProp: «Pasos hasta 10⁻⁶ = 113» junto a «RMSProp sin planificador no converge» | La cifra es exacta, pero el campo `first_step_below_1e-6` es el **primer** paso con f − f* < 10⁻⁶ (`np.argmax(gap < 1e-6)`), no uno sostenido: RMSProp lo cruza en el paso 113 y después oscila hasta 8.1·10⁻³ en el 300. Conviene una nota al pie en la tabla para que no parezca una contradicción. |
| 58 | «porque al pasar por la normalización de Adam el término λθ pesa tanto como el gradiente de los datos» | Es una explicación teórica; `results/` solo mide ‖W‖ (7.8 frente a 36.4), no la razón entre los dos términos. Redactarla como interpretación («la explicación es…»), no como medición. |
| 106 | «600 iteraciones ≈ 1.2 millones de caracteres, una sola pasada del corpus» | 600·32·64 = 1,228,800 caracteres = 1.10 pasadas del corpus completo (1.22 del 90 % de entrenamiento); las ventanas son aleatorias. Mejor «≈ 1.1 pasadas». |
| 108 | «El Transformer sigue bajando de forma sostenida hasta el final» | Lo respalda la pérdida de **entrenamiento** (media por tramos de 100 iteraciones, its. 301–400 / 401–500 / 501–600: 2.031 → 1.928 → 1.879, la caída más pronunciada de los modelos), pero la de **validación** solo baja 0.0055 entre 500 y 600 (RNN: 0.0089; LSTM sube 0.001) y el coseno lleva η a 0 en la iteración 600. La frase final («no lo afirmamos sin la corrida») ya cubre el matiz. |
| 79, 133 | «\|g − ĝ\| ≈ 10⁻¹¹» para `Wk.b` | Con la tabla H2 vigente: 8.9e-11 en `MultiHeadAttention` y 3.6e-10 en `TransformerBlock` (≈ 10⁻¹⁰), y r = 8.9e-03 / 3.6e-02. La cifra ≈ 10⁻¹¹ viene de la bitácora (primera versión del verificador). Mismo mensaje, pero conviene escribir «≈ 10⁻¹⁰» o citar el JSON. |
| 3 | «Corridas del 06/12/2026» | Respaldado por el commit `27af405` (06/12 11:02); los JSON no guardan fecha. Los resultados de `exp_optim_cuadratica.json` no cambiaron con la re-corrida (determinista); cambió solo la figura. |

**Referencias a código y tests verificadas** (existen): `test_adam_first_step_is_lr_times_sign` (`tests/test_components.py:89`), `test_attention_rows_sum_to_one_and_causal_mask` (`tests/test_gradcheck.py:206`), `test_causal_attention_independence` (`tests/test_casos_limite.py:72`), la comprobación |g| < 10⁻¹² (`tests/test_gradcheck.py:201`), `_PreLN` (`dlcero/nn/attention.py:93`), `np.triu(..., k=1)` (`attention.py:50`), `WarmupCosine` y `clip_grad_norm` (`dlcero/optim.py:187,130`). Las filas `Wk.b` inconcluso y los PASS de MultiHeadAttention, MHA causal y TransformerBlock pre-LN (líneas 79 y 81) coinciden con la tabla H2 vigente.

### C.4 `docs/INFORME_SECCION_AMIR.md`

Versión auditada: la del 06/12 18:20, que es la versión final: el archivo se editó mientras empezaba esta auditoría (de 231 a 220 líneas, con la tabla H2 sin la marca ✔) y no volvió a cambiar; las líneas citadas son las de esa versión. El archivo está **sin confirmar** en git (`??`). 29 comprobaciones numéricas, 0 discrepancias. Cifras citadas en versiones anteriores del borrador y ya retiradas del texto, omitidas: «15 épocas suman 236 s».

| Cifra citada | Línea | Archivo y campo de `results/` | Valor en el doc | Valor real | ¿Coincide? |
|---|---:|---|---|---|:---:|
| Tabla H2 (§4.1): 25 filas, columnas Derivación…máx \|g − ĝ\| | 137 | `results/gradcheck.md (tabla)` | 25 filas | 25/25 filas idénticas (comparación celda a celda de las 6 primeras columnas) | ✔ |
| «25/25 módulos PASS» | 163 | `results/gradcheck.json (estado por módulo)` | 25/25 | 25/25 | ✔ |
| «83 tensores verificados» | 163 | `results/gradcheck.json (suma de tensores)` | 83 | 83 | ✔ |
| «0 FAIL» | 163 | `results/gradcheck.json` | 0 | 0 | ✔ |
| «3 tensores INCONCLUSIVE» (MHA Wk.b, MHA causal Wk.b, TransformerBlock …Wk.b) | 163 | `results/gradcheck.json (status = INCONCLUSIVE)` | 3: MultiHeadAttention, MHA causal, TransformerBlock pre-LN | 3: MultiHeadAttention, MHA causal, TransformerBlock pre-LN | ✔ |
| «el máximo es 0.35 (BatchNorm2d), 0.28 (LayerNorm), 0.19 (BatchNorm1d (train)), 0.18 (TransformerBlock pre-LN)» | 165 | `results/gradcheck.md › margen máx` | 0.35 BatchNorm2d / 0.28 LayerNorm / 0.19 BatchNorm1d (train) / 0.18 TransformerBlock pre-LN | 0.35 BatchNorm2d / 0.28 LayerNorm / 0.19 BatchNorm1d (train) / 0.18 TransformerBlock pre-LN | ✔ |
| «el resto queda en 0.10 o menos» | 165 | `results/gradcheck.md › margen máx` | ≤ 0.10 | máx. restante = 0.10 | ✔ |
| margen de Linear 0.01, Softmax + CE 0.00, LSTM 0.08, CNN completa 0.01 | 165 | `results/gradcheck.md › margen máx` | 0.01 / 0.00 / 0.08 / 0.01 | 0.01 / 0.00 / 0.08 / 0.01 | ✔ |
| «En 22 de 25 filas r ≤ 10⁻⁷; el mayor, 9.9e-08, en TransformerBlock pre-LN» | 166 | `results/gradcheck.md › máx r` | 22 de 25; mayor 9.9e-08 TransformerBlock pre-LN | 22 de 25; mayor 9.9e-08 TransformerBlock pre-LN | ✔ |
| «Lo superan BatchNorm1d (train) 2.6e-03, BatchNorm2d 1.5e-03, LayerNorm 1.5e-04» | 166 | `results/gradcheck.md › máx r` | BatchNorm1d (train) 2.6e-03 / BatchNorm2d 1.5e-03 / LayerNorm 1.5e-04 | BatchNorm1d (train) 2.6e-03 / BatchNorm2d 1.5e-03 / LayerNorm 1.5e-04 | ✔ |
| «El mayor \|g − ĝ\| de toda la tabla es 1.6e-09 (BatchNorm2d)» | 166 | `results/gradcheck.md › máx abs(g − ĝ)` | 1.6e-09 BatchNorm2d | 1.6e-09 BatchNorm2d | ✔ |
| «ReLU 16/30; Dropout 10/24; MaxPool2d 72/96 elementos de la entrada bajo resolución» | 167 | `results/gradcheck.md › Nota` | 16/30 / 10/24 / 72/96 | 16/30 / 10/24 / 72/96 | ✔ |
| config: AdamW η = 1e-3, wd = 1e-4, lote 128, 15 épocas, semilla 0 | 173 | `results/h1_mnist_mlp.json › config` | 0.001 / 0.0001 / 128 / 15 / 0 | 0.001 / 0.0001 / 128 / 15 / 0 | ✔ |
| 535,818 parámetros | 173 | `results/h1_mnist_mlp.json › n_params (784·512+512+512·256+256+256·10+10)` | 535,818 | 535,818 | ✔ |
| «exactitud de prueba 98.39 %» (test_acc = 0.9839; pérdida de prueba 0.0588) | 175 | `results/h1_mnist_mlp.json › test_acc, test_loss` | 98.39 % / 0.9839 / 0.0588 | 98.39 % / 0.9839 / 0.0588 | ✔ |
| «supera el 98 % con 0.39 puntos de margen» | 175 | `results/h1_mnist_mlp.json › test_acc − 0.98` | 0.39 | 0.39 | ✔ |
| «mejor exactitud de validación 98.18 % en la época 12» | 175 | `results/h1_mnist_mlp.json › history[i].val_acc` | 98.18 % / época 12 | 98.18 % / época 12 | ✔ |
| «la parada temprana no se activó: 15 épocas» | 175 | `results/h1_mnist_mlp.json › len(history)` | 15 | 15 | ✔ |
| Tabla «Evolución por época» (7 épocas citadas: 1, 2, 3, 5, 8, 12, 15) | 181 | `results/h1_mnist_mlp.json › history[e−1] (train_loss, train_acc, val_loss, val_acc, lr)` | 7 filas | 7/7 idénticas | ✔ |
| «Desde la época 5 la pérdida de validación está entre 0.0661 y 0.0749 (mín. 0.0661 en la época 11; 0.0683 al final)» | 193 | `results/h1_mnist_mlp.json › history[i].val_loss` | 0.0661 / 0.0749 / época 11 / 0.0683 | 0.0661 / 0.0749 / época 11 / 0.0683 | ✔ |
| «entrenamiento en línea 99.85 %, validación 98.18 %, brecha 1.67 puntos; pérdida de entrenamiento 0.0063» | 193 | `results/h1_mnist_mlp.json › history[14]` | 99.85 / 98.18 / 1.67 / 0.0063 | 99.85 / 98.18 / 1.67 / 0.0063 | ✔ |
| Fashion-MNIST con el MLP: test 89.58 %, pérdida 0.2983, mejor validación 90.56 % en la época 15 | 194 | `results/h1_fashion_mlp.json › test_acc, test_loss, history` | 89.58 / 0.2983 / 90.56 / 15 | 89.58 / 0.2983 / 90.56 / 15 | ✔ |
| «Ninguna corrida de H1 usó W&B» ("wandb": false) | 196 | `results/h1_mnist_mlp.json y h1_fashion_mlp.json › config.wandb` | false / false | false / false | ✔ |
| 1 − tanh²(20) = 0.0 y 4q/(1+q)² ≈ 1.7·10⁻¹⁷ | 60 | `ejecución propia del código (no está en results/)` | 0.0 / 1.7·10⁻¹⁷ | 0.0 / 1.70e-17 | ✔ |
| CE con [10¹⁶, 10¹⁶]: sin centrar LSE = 10¹⁶ y pérdida 0.0; centrada 0.6931 = ln 2 | 66 | `ejecución propia del código (no está en results/)` | 1e16 / 0.0 / 0.6931 | 1e+16 / 0.0 / 0.6931 | ✔ |
| espaciado de float64: 2 en 10¹⁶ y ≈ 1.2·10⁻⁴ en 10¹² | 66 | `ejecución propia del código (no está en results/)` | 2 / 1.2·10⁻⁴ | 2 / 1.22e-04 | ✔ |
| ε = 2.2·10⁻¹⁶ (float64), 1.2·10⁻⁷ (float32); ε^(1/3) ≈ 6·10⁻⁶ | 92 | `ejecución propia del código (no está en results/)` | 2.2e-16 / 1.2e-7 / 6e-6 | 2.2e-16 / 1.2e-07 / 6e-06 | ✔ |
| Caso 12: f(x) = x + 10¹² con backward 0 es INCONCLUSIVE, ĝ = 0 en los 12 elementos, atol ≈ 3·10² | 109 | `ejecución propia del código (no está en results/)` | INCONCLUSIVE / 12 de 12 / ≈ 3·10² | INCONCLUSIVE / 12 de 12 / 301 | ✔ |
| Controles negativos: BuggyLinear (0.1 %): 12 elementos de entrada FAIL, W y b PASS, margen ≈ 10⁴; BuggyTanh: 12 FAIL | 121 | `ejecución propia del código (no está en results/)` | 12 FAIL / PASS, PASS / ≈ 10⁴ / 12 FAIL | 12 FAIL / PASS, PASS / 9.99e+03 / 12 FAIL | ✔ |

**Referencias `archivo:línea`.** Se comprobó la primera y la última línea de cada rango citado (unas 75 referencias a `dlcero/`, `tests/` y `experiments/`, incluidas las abreviadas `:NN-MM` que heredan el archivo anterior): todas apuntan al código que describen. Mientras `dlcero/` y `tests/` no se editen (en el estado auditado están sin cambios respecto de `HEAD`), siguen vigentes.

**Observaciones sobre la sección.**

- La tabla H2 de la sección copia las seis primeras columnas de `results/gradcheck.md` (omite la columna «Nota» y escribe `PASS` sin la marca ✔); las 25 filas coinciden celda a celda con la versión vigente. Es la versión **re-corrida del 06/12**, no la de `HEAD`: si alguien pega la de `HEAD`, difieren las filas RNN, LSTM y TransformerBlock (C.6, fila 6).
- Las cifras que la sección atribuye a una ejecución del código («comprobado al ejecutarlo», «se reprodujo», «al ejecutarlos») **no están en `results/`**, y la propia sección lo declara; las filas «ejecución propia» de la tabla las reproducen y coinciden. Si el informe las conserva, conviene presentarlas como comprobaciones y no como resultados de `results/`.
- La sección declara que H1 no es reproducible bit a bit (98.45 % en el commit `f167d17`, 98.39 % en la re-corrida). Verificado: con la misma semilla las épocas 1 y 2 dan exactamente la misma exactitud de validación y divergen desde la 3.ª (97.52 % frente a 97.44 %), compatible con redondeo float32 y paralelismo de BLAS; la causa no se investigó.
- «21 módulos o composiciones, 3 pérdidas y la CNN completa» = 25: coincide con las 21 entradas de `CASES` en `experiments/reporte_gradcheck.py`.

### C.5 Preauditoría de `Tarea-Alvaro.md` (la sección de Álvaro aún no está en el repositorio)

Las cifras del punto 2 de su tarea son la base de su sección. 18 comprobaciones, 0 discrepancias:

| Cifra (de `Tarea-Alvaro.md`) | Línea | Archivo y campo de `results/` | En la Tarea | Real | ¿Coincide? |
|---|---:|---|---|---|:---:|
| Sin regularización: test / brecha (%) | 82 | `exp_regularizacion.json › «Sin regularización» › test_acc, gap` | 93.05 / 6.95 | 93.05 / 6.95 | ✔ |
| L2 (λ=1e-3): test / brecha (%) | 83 | `exp_regularizacion.json › «L2 (λ=1e-3)» › test_acc, gap` | 93.16 / 6.84 | 93.16 / 6.84 | ✔ |
| L1 (λ=1e-5): test / brecha (%) | 84 | `exp_regularizacion.json › «L1 (λ=1e-5)» › test_acc, gap` | 94.05 / 5.95 | 94.05 / 5.95 | ✔ |
| Dropout (p=0.5): test / brecha (%) | 85 | `exp_regularizacion.json › «Dropout (p=0.5)» › test_acc, gap` | 93.82 / 6.18 | 93.82 / 6.18 | ✔ |
| Label smoothing (α=0.1): test / brecha (%) | 86 | `exp_regularizacion.json › «Label smoothing (α=0.1)» › test_acc, gap` | 94.76 / 5.24 | 94.76 / 5.24 | ✔ |
| Parada temprana (P=5): test / brecha (%) | 87 | `exp_regularizacion.json › «Parada temprana (P=5)» › test_acc, gap` | 93.05 / 6.95 | 93.05 / 6.95 | ✔ |
| AdamW (λ=5e-2): test / brecha (%) | 88 | `exp_regularizacion.json › «AdamW (λ=5e-2)» › test_acc, gap` | 93.13 / 6.87 | 93.13 / 6.87 | ✔ |
| BatchNorm: test / brecha (%) | 89 | `exp_regularizacion.json › «BatchNorm» › test_acc, gap` | 91.82 / 7.98 | 91.82 / 7.98 | ✔ |
| Aumento de datos: test / brecha (%) | 90 | `exp_regularizacion.json › «Aumento de datos» › test_acc, gap` | 96.01 / 3.64 | 96.01 / 3.64 | ✔ |
| Dropout + L2 + aumento: test / brecha (%) | 91 | `exp_regularizacion.json › «Dropout + L2 + aumento» › test_acc, gap` | 96.35 / 2.05 | 96.35 / 2.05 | ✔ |
| Parada temprana: «paró en la época 18 de 60» | 87 | `exp_regularizacion.json › «Parada temprana (P=5)» › epochs_run` | 18 | 18 | ✔ |
| Parada temprana: «se estanca en ~92.5 % desde la época 13; restauró la época 13» | 117 | `exp_regularizacion.json › «Parada temprana (P=5)» › val_curve` | 92.5 / 13 | 92.5 / 13 | ✔ |
| Parada temprana: «~70 % menos cómputo» (18 de 60 épocas) | 117 | `exp_regularizacion.json › epochs_run` | 70 | 70 | ✔ |
| N(0,1): χ; varianza capa 50; teoría | 47 | `exp_varianza.json › «N(0,1)» › chi, var_forward[-1], theory_forward[-1]` | 256 / 3.8·10^120 / 5.2·10^120 | 256 / 3.8·10^120 / 5.2·10^120 | ✔ |
| N(0,1): varianza del gradiente en la capa 1 | 52 | `exp_varianza.json › «N(0,1)» › var_backward[0]` | 4.3·10^117 | 4.3·10^117 | ✔ |
| N(0,0.01²): χ; varianza capa 50 | 48 | `exp_varianza.json › «N(0,0.01²)» › chi, var_forward[-1]` | 0.0256 / 1.3·10^-79 | 0.0256 / 1.3·10^-79 | ✔ |
| Xavier: χ; varianza capa 50 | 49 | `exp_varianza.json › «Xavier» › chi, var_forward[-1]` | 0.5 / 2.3·10^-15 | 0.5 / 2.3·10^-15 | ✔ |
| He: χ; varianza capa 50; capa 1 | 50 | `exp_varianza.json › «He» › chi, var_forward[-1], var_forward[0]` | 1 / 2.3 / 2.0 | 1 / 2.3 / 2.0 | ✔ |

**Observaciones.**

- `exp_regularizacion.json` y `exp_varianza.json` son del primer commit (03/12): la casilla «volver a correr» de `Tarea-Alvaro.md` sigue sin marcar, y el JSON de regularización no tiene el campo `download` que añade la versión actual del script, así que no se generó con ella.
- **Reproducción parcial** (copia del repositorio en un directorio temporal, 3 de las 10 variantes, misma semilla): «Sin regularización» y «Parada temprana (P = 5)» dan exactamente 93.05 % y brecha 6.95 % (la parada, en la época 18, y con la misma curva de validación que el JSON); «Dropout + L2 + aumento» da **96.24 % y brecha 2.26 %** frente a 96.35 % y 2.05 % del JSON. Es decir, la fila que sostiene la conclusión «de 6.95 % a 2.05 %» **no es reproducible bit a bit** (diferencia de ≈ 0.1–0.2 puntos; en la copia, «Sin regularización» también tiene una curva de validación ligeramente distinta). Si Álvaro vuelve a correr el experimento, sus cifras pueden moverse en ese orden. La lectura se mantiene: con 2.26 % la brecha sigue siendo menos de un tercio de 6.95 % (0.33).
- La exactitud de test de «Parada temprana» y de «Sin regularización» es idéntica (93.05 %). La re-corrida da lo mismo en ambas, así que no es un error de transcripción; el modelo de «Parada temprana» es el restaurado de la época 13 y el de «Sin regularización» el de la época 60, de modo que la igualdad es una coincidencia de la medición (el restablecimiento de la mejor época sí funciona: `test_early_stopping_monitor_val_loss_restores_best`).

### C.6 Resumen de discrepancias y afirmaciones sin respaldo

Ordenadas por prioridad. «Responsable» es quien debe decidir o corregir.

| # | Prioridad | Hallazgo | Acción propuesta | Responsable |
|--:|---|---|---|---|
| 1 | Alta | **W&B:** el avance (Sec. 1.2 vii, 1.3 y 3.8) dice que se registra con W&B; ninguna corrida lo usó (B.1) | Pegar el párrafo de B.1; revisar objetivos e introducción | Amir; Álvaro |
| 2 | Alta | **Cronograma:** causa del retraso de H3 sin evidencia; git muestra además cifras del 06/12 (B.2) | Rellenar `[CAUSA: completar con el equipo]` y elegir la variante de B.2 | Equipo |
| 3 | Alta | Aarón l. 120: prueba con η = 10⁻² **sin respaldo en `results/`** (reproducible, no guardada; riesgo de sobrescribir `exp_char_rnn.json`) | Guardar con otro nombre o borrar la frase | Aarón |
| 4 | Alta | **H1 cambió** de 98.45 % a 98.39 % con la misma semilla (no es reproducible bit a bit: epochs 1–2 iguales, divergen desde la 3.ª). `Tarea-Amir.md` (l. 31) y cualquier borrador previo citan 98.45 % | Citar siempre el JSON vigente; mencionarlo en limitaciones (la sección de Amir ya lo hace) | Todos |
| 5 | Alta | `results/` modificado **sin commit**: `h1_mnist_mlp.json`, `gradcheck.json`, `gradcheck.md`, `RESULTADOS_FINALES.md` (y figura y `mnist_mlp.npz`). La tabla H2 de `HEAD` está desfasada respecto al código: difieren las filas RNN, LSTM y TransformerBlock | Confirmar los cambios para que el repositorio y el informe digan lo mismo | Amir |
| 6 | Media | La tabla H2 de `HEAD` (RNN margen 0.03, LSTM 0.16 y r 6.4e-8, TransformerBlock r 1.7e-7) ya no es la vigente (0.02; 0.08 y 2.1e-8; 9.9e-8). Cualquier cifra H2 copiada antes de la re-corrida es obsoleta | Volver a copiar desde `results/gradcheck.md` | Todos |
| 7 | Media | Bitácora, casos 2 y 12: las cifras (r ≈ 4·10⁻³, \|g − ĝ\| ≈ 4·10⁻¹¹, atol ≈ 44) son de la primera versión del verificador; hoy son 8.9e-03, 8.9e-11 y ≈ 3·10² | Dejar la nota de A.2 o actualizar la bitácora | Amir |
| 8 | Media | Aarón: sin respaldo en JSON (verificados por cálculo): parámetros, tamaño del corpus, vocabulario. El «113» de RMSProp sin nota; «una sola pasada»; explicación de L2 vs AdamW como si fuera medición (ver tabla de C.3) | Nota al pie o reformular | Aarón |
| 9 | Media | `RESULTADOS_FINALES.md`: «55,000» y «semilla 0» son constantes del generador, no campos del JSON | Aceptable; documentarlo si alguien lo pregunta | Jarem |
| 10 | Baja | No hay figuras de CNN en `results/figures/` (`exp_cnn.py` no grafica) | Que Jarem las genere desde `history` o use solo tablas | Jarem |
| 11 | Baja | La cifra de tiempos de `RESULTADOS_FINALES.md` (≈ 60 s por época en MNIST con CNN) depende de la máquina; no hay metadatos de CPU en el JSON | Decir «en una CPU de escritorio» sin más precisión | Jarem |

---

## D. Pendientes de integración y orden propuesto

### D.1 Qué falta en el repositorio para armar el informe completo

Estado de `docs/` el 06/12 (tarde): `BITACORA_DEPURACION.md`, `INFORME_SECCION_AARON.md`, `INFORME_SECCION_AMIR.md` (sin confirmar en git), `NOTAS_EXPOSICION_AMIR.md` y `NOTAS_EXPOSICION_JAREM.md` (estas dos son notas de exposición, no de informe).

| Falta | Quién | Plazo según las tareas | Nota |
|---|---|---|---|
| `INFORME_SECCION_ALVARO.md`: inicialización, RNN/LSTM y regularización | Álvaro | borrador sáb. 5 por la mañana | No está en el repositorio. Su base es el punto 2 de `Tarea-Alvaro.md` (preauditado en C.5: 18 cifras comprobadas, 0 discrepancias). |
| Resumen, introducción y conclusiones | Álvaro | sáb. 5 por la noche | No están. Deben decir lo de B.1 y B.2 y citar H1 = 98.39 %. |
| `INFORME_SECCION_JAREM.md`: CNN, normalización y resultados finales, con la tabla de `RESULTADOS_FINALES.md` y las limitaciones | Jarem | sáb. 5 | No está (solo `NOTAS_EXPOSICION_JAREM.md`). Las limitaciones del informe deben salir de `RESULTADOS_FINALES.md`. |
| Texto de los anexos y de B.1/B.2 en el documento final | Amir | dom. 6 | Este archivo. |
| Marcador de la causa del retraso de H3 | Equipo | — | `[CAUSA: completar con el equipo]` |
| Confirmación de que nadie corrió con `--wandb` | Jarem | — | Una pregunta. |
| Diapositivas de los 4 bloques en un archivo | Todos / Amir | dom. 6 | Fuera de este material; no hay diapositivas en el repositorio. |
| Formato de entrega del informe | Equipo | — | El repositorio no lo especifica (el avance se compuso en Typst; las secciones actuales están en Markdown). Decidirlo antes de unificar. |

### D.2 Unificación de formato

- Las secciones de Aarón y Amir comparten estructura («Sección del informe (X)», tablas, `archivo:línea`, apartado «Preparación para preguntas»). **Quitar** del informe: el encabezado «Borrador para integrar», los apartados «Preparación para preguntas» (son para la defensa oral) y las rutas relativas a figuras (`../results/figures/...`).
- Numeración: cada sección usa su propia numeración (1, 2, …) y refiere a la Sec. 3.x del avance; hay que renumerar al unir y revisar las referencias cruzadas (Amir cita «sección de Álvaro» y «la CNN de Jarem»; Aarón cita «Fig. 4»).
- Figuras disponibles en `results/figures/`: `h1_mnist_mlp_curvas.png`, `h1_fashion_mlp_curvas.png` (Amir/Jarem), `fig3_varianza_profundidad.png`, `exp_regularizacion.png` (Álvaro), `fig4_optimizadores_cuadratica.png`, `exp_optimizadores_mnist.png`, `exp_char_{rnn,lstm,transformer,rnn_noclip}.png`, `exp_char_rnn_recorte.png` (Aarón, y la usa Álvaro). No hay figuras de CNN.
- Convención de cifras: porcentajes con dos decimales (`98.39 %`), pérdidas con tres o cuatro; unificar con `RESULTADOS_FINALES.md`.

### D.3 Orden de secciones propuesto

Sigue el orden de la exposición (Amir, Álvaro, Aarón, Jarem) y el del Capítulo 3 del avance, y deja los resultados finales y limitaciones al final para que las conclusiones se apoyen en ellos:

1. **Resumen**, **Introducción** (objetivos, qué se implementó, hitos H1–H3, **cronograma de B.2**) — Álvaro.
2. **Diseño del framework, retropropagación y verificación (H1 y H2)** — Amir. Incluye el registro de experimentos de B.1.
3. **Inicialización, RNN/LSTM y regularización** — Álvaro.
4. **Optimizadores, atención, Transformer y modelos de lenguaje** — Aarón.
5. **Convolución, normalización y resultados finales por conjunto de datos** — Jarem, con la tabla de `RESULTADOS_FINALES.md`.
6. **Limitaciones y desviaciones respecto al avance** — unir las de Jarem (velocidad, CIFAR-10 reducido, sin GPU, una semilla) con las de Amir (criterio H2, centrado de logits, W&B) y las de Aarón.
7. **Conclusiones** — Álvaro, con las cifras de `RESULTADOS_FINALES.md` y de las secciones.
8. **Anexo A** (tabla H2) y **Anexo B** (bitácora): los textos de la parte A de este archivo.
9. Referencias.

### D.4 Lista de verificación final antes de entregar

- [ ] Confirmar en git los cambios de `results/` (H1, H2, `RESULTADOS_FINALES.md`) y volver a pasar la parte C si algo cambia.
- [ ] Rellenar `[CAUSA: completar con el equipo]` y elegir la variante de B.2.
- [ ] Preguntar a Jarem por `--wandb`; pegar B.1.
- [ ] Resolver las filas 3 y 8 de C.6 con Aarón.
- [ ] Recibir las secciones de Álvaro y Jarem y auditarlas como en C.3 (misma metodología: cifra, línea, JSON y campo).
- [ ] Comprobar que ningún texto cita 98.45 % para H1 ni las cifras H2 anteriores a la re-corrida.
- [ ] `uv run pytest -q tests` debe seguir dando `110 passed`.
