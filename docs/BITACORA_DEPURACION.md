# Bitácora de depuración y comprobación

Registro de los errores encontrados al pasar del avance (teoría) al código, cómo se detectaron y cómo se corrigieron. Sirve para la sección de *verificación* del informe y para la defensa oral: muestra que el gradient checking detecta errores reales y también dónde están sus límites.

## Errores detectados por el gradient checking

| # | Módulo | Síntoma | Causa | Cómo se detectó | Corrección |
|---|---|---|---|---|---|
| 1 | `nn/recurrent.py` LSTM | error relativo ≈ 1.9 en `W`, `b` y la entrada, **incluso con T = 1** | En `backward` se intercambiaron las derivadas de la celda: `di = dc*i`, `dg = dc*g`. Por la Ec. 27, `c = f⊙c₋₁ + i⊙g`, así que ∂c/∂i = g y ∂c/∂g = i | `test_lstm_bptt`. Se aisló con T = 1 y n_h = 1: el gradiente de la compuerta `o` coincidía con el numérico y los de `i` y `g` no (ver abajo) | `di, dg = dc*g, dc*i` |
| 2 | `utils/gradcheck.py` | `Wk.b` de la atención falla con r ≈ 4·10⁻³, pero \|g − ĝ\| ≈ 4·10⁻¹¹ | **No era un error del backward.** ∂L/∂b_K = 0 exactamente: qᵀ(k + b) suma qᵀb a toda una fila de S y la softmax es invariante a eso. La Ec. 14 divide ruido de redondeo entre el piso 10⁻⁸ | Análisis teórico del resultado (Sec. 3.7.3) | Ese tensor se informa como *inconcluso* y se verifica aparte (\|g\| < 10⁻¹²) |
| 3 | `utils/gradcheck.py` | BatchNorm/LayerNorm: r ≈ 10⁻³ en un elemento de la entrada | El elemento tenía g ≈ 7·10⁻⁷ y \|L\| ≈ 101. El error de redondeo de la diferencia centrada (≈ 2ε\|L\|/h ≈ 4·10⁻⁹) supera \|g − ĝ\| = 1.1·10⁻⁹: la diferencia no es medible | Se imprimieron el peor elemento, g, ĝ y L | Tolerancia absoluta de redondeo, además de la relativa 10⁻⁷ (ver casos 12–13) |
| 4 | `utils/gradcheck.py` | La primera versión del ajuste daba 0.0 en **todos** los módulos | Un piso fijo atol = 10⁻⁹, demasiado grande, ocultaba diferencias medibles | Revisión del reporte: "todo 0.00 es sospechoso" | Se eliminó el piso fijo |
| 5 | `tests/` CNN de extremo a extremo | `ValueError: matmul ... 16 vs 4` | Error del test, no del framework: 6×6 →conv p=1→ 6×6 →pool→ 3×3 →conv 3×3→ **1×1**, no 2×2 | Traza del error | `Linear(4·1·1, 3)` |

## Errores detectados por pruebas de casos límite

El gradient checking solo prueba que el `backward` es la derivada del `forward` con entradas normales. No ve errores de estado, de formas, de modos train/eval ni de estabilidad numérica en valores extremos. Para eso están `tests/test_casos_limite.py` y `tests/test_casos_limite_2.py`.

| # | Módulo | Síntoma | Causa | Corrección |
|---|---|---|---|---|
| 6 | `losses.py` BCE | z (4,1), y (4,) ⇒ gradiente (4,4), sin error | broadcasting silencioso | formas iguales obligatorias (también en MSE) |
| 7 | `losses.py` CE | logits [10¹⁶, 10¹⁶] ⇒ pérdida 0 en vez de ln 2 | cancelación catastrófica LSE(z) − yᵀz | centrar los logits (la Prop. 1 es invariante a desplazamientos) |
| 8 | `nn/norm.py` BN | `dx` distinto si se llama `eval()` entre forward y backward; con m = 1, `running_var` → 0 | modo leído en backward; varianza de un solo valor | modo guardado en la caché; `ValueError` con m = 1 en train |
| 9 | `core.py` | `b` de forma (1,) cargado como [7, 7] | broadcasting en `load_state_dict` | forma exacta obligatoria |
| 10 | LSTM / BCE | σ(−40) = 0 | sigmoide calculada vía tanh | sigmoide estable por ramas |
| 11 | `tests/` | una prueba con desplazamiento de 10¹⁶ fallaba con cualquier implementación | `1e16 + 1` no es representable en float64 (espaciado 2) | desplazamiento ≤ 10¹² + caso [10¹⁶, 10¹⁶] → ln 2 |
| 12 | `utils/gradcheck.py` | **El gradcheck aprobaba un backward erróneo**: f(x) = x + 10¹² con backward = 0 ⇒ error 0.0 | La tolerancia de redondeo contaba como exacta toda diferencia < atol; aquí atol ≈ 44 y \|g − ĝ\| = 1 | Tres estados por elemento: **PASS / FAIL / INCONCLUSIVE**. Si max(\|g\|, \|ĝ\|) < atol, el elemento es inconcluso; un tensor sin elementos concluyentes no aprueba |
| 13 | `utils/gradcheck.py` | Tras el cambio 12, `Wk.b` (MHA no causal) dio FAIL: ruido 7.8·10⁻¹¹ > atol 5.5·10⁻¹¹ | atol = 2ε\|L\|/h subestima el redondeo: L = Σ f·G tiene cancelaciones. En 40 semillas el ruido llegó a 3.6·atol | atol = 2ε·M/h con M = Σ\|f·G\|: razón máxima 0.24. La tabla H2 informa el **margen** \|g − ĝ\|/(10⁻⁷\|g\| + atol) |
| 14 | `utils/gradcheck.py` | Dropout sin congelar: error ≈ 1; BN cambiaba `running_var`; parámetros float32 daban r ≈ 1.4·10⁻³ | máscara nueva en cada forward; buffers no restaurados; precisión mezclada | contexto `_Frozen`: congela Dropout, restaura buffers y parámetros, `TypeError` si no es float64 |
| 15 | `train.py` | exactitud de 4.0 (400 %) en clasificación por tokens | aciertos de m·T tokens divididos entre m secuencias | se divide entre el número de etiquetas |
| 16 | `train.py` | `evaluate()` dejaba en `train()` un modelo que estaba en `eval()`; `EarlyStopping(mode="min")` vigilaba `val_acc` | modo no restaurado; métrica fija en `fit` | modo restaurado con `try/finally`; parámetro `monitor` |
| 17 | `data.py` | `char_batches` nunca elegía el último inicio válido y fallaba con N = T + 1 | extremo exclusivo N − T − 1 en vez de N − T | `integers(0, N − T)` |
| 18 | `data.py` CIFAR-10 | la media y la desviación incluían las imágenes de validación | normalización antes de separar | se separa la validación antes de estimar |
| 19 | activaciones | σ'(40) = 0, tanh'(20) = 0, GELU(−10) = −0, ReLU(−∞) = NaN | 1 − σ y 1 − tanh² se redondean a 0; 1 + erf(·) cancela; −∞·0 | σ' = q/(1+q)², tanh' = 4q/(1+q)², Φ = erfc(−z/√2)/2, `np.maximum` |
| 20 | `nn/container.py` | `Residual(Linear(4,1))` sumaba (3,1) a (3,4) sin error | broadcasting en el atajo | formas iguales obligatorias |

## Detalle del caso 1 (LSTM)

Con una sola unidad, un paso temporal y G = 1 se comparó ∂h/∂b para cada compuerta:

```
compuerta   analítico    numérico
f            0.0000       0.0000     (c₋₁ = 0, correcto)
i            0.0303      -0.0446     ✘
g           -0.1163       0.0790     ✘
o           -0.0536      -0.0536     ✔
```

0.0303 = dc · **i** · i(1 − i) confirmó que se multiplicaba por la compuerta equivocada. Lección para la exposición: un error de índice o de variable **no impide que el modelo entrene** (la red aprende algo igualmente); por eso el avance insiste en verificar cada backward.

## Controles negativos

`tests/test_components.py` comprueba que el gradcheck **sí detecta** errores: una `Tanh` con derivada `1 − a` (falta el cuadrado) y una `Linear` cuyo gradiente de entrada está escalado por 0.999 (error del 0.1 %) fallan el umbral, mientras que el gradiente de `W` correcto lo supera.

## Comprobaciones adicionales

- `Conv2d` vía im2col coincide con el bucle directo de la Ec. 23 (`test_conv2d_matches_naive_loop`).
- Varianzas empíricas de los inicializadores dentro del 5 % de la Tabla 5 (capas densas y convolucionales); la inicialización ortogonal tiene todos los valores singulares iguales a la ganancia.
- Primer paso de Adam = η·sign(g) (corrección de sesgo, Ec. 18).
- Adam + L2 ≠ AdamW con los mismos λ (Sec. 3.6).
- Dropout: 𝔼[ã] = a (Ec. 21) y en eval es la identidad.
- Máscara causal: la parte triangular superior de A es 0 y cada fila suma 1.
