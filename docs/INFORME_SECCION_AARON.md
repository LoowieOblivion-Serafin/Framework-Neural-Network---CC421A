# Sección del informe (Aarón): optimizadores, planificadores, atención y Transformer

> Borrador para integrar en el informe (lo une Amir). Toda cifra sale de un JSON de `results/`; entre paréntesis se indica cuál. Corridas del 06/12/2026, CPU, entorno `uv` (Python 3.12, NumPy).

## 1. Optimizadores (Tabla 6, Ec. 18–19)

Todos los optimizadores de `dlcero/optim.py` comparten la interfaz `step()/zero_grad()` sobre los `Parameter` del modelo; cada uno solo define la regla de actualización `_update(p, estado)`:

| Optimizador | Regla (por parámetro) |
|---|---|
| SGD | θ ← θ − η g |
| Momentum (bola pesada) | v ← β v + g ; θ ← θ − η v |
| Nesterov | u ← β u + g ; θ ← θ − η (g + β u) |
| AdaGrad | s ← s + g² ; θ ← θ − η g / (√s + ε) |
| RMSProp | v ← ρ v + (1 − ρ) g² ; θ ← θ − η g / (√v + ε) |
| Adam (Ec. 18) | m ← β₁ m + (1 − β₁) g ; v ← β₂ v + (1 − β₂) g² ; θ ← θ − η m̂ / (√v̂ + ε) |
| AdamW (Ec. 19) | igual que Adam, más θ ← θ − η λ θ fuera de m y v |

**Corrección de sesgo.** m y v parten de 0, así que en los primeros pasos subestiman sus valores. Se corrigen con m̂ = m / (1 − β₁ᵗ) y v̂ = v / (1 − β₂ᵗ). En t = 1, m̂ = g y v̂ = g², por lo que el primer paso vale η·g/|g| = η·sign(g), sin importar la escala del gradiente (test `test_adam_first_step_is_lr_times_sign`).

**L2 acoplada frente a weight decay desacoplado.** Con L2 acoplada, λθ se suma al gradiente *antes* de entrar en m y v, así que Adam lo divide por √v̂. Los pesos con gradiente grande reciben poco decaimiento y los de gradiente pequeño, mucho: la regularización deja de ser uniforme. AdamW aplica λθ *después* de la normalización adaptativa, igual para todos los pesos. Los sesgos y los γ/β de normalización se excluyen del decaimiento (`Parameter(decay=False)`).

### 1.1 Cuadrática mal condicionada (Fig. 4)

f(θ) = ½ θᵀAθ con A = diag(1, 25) (κ = 25) y θ₀ = (−4, 1.5). Fuente: `exp_optim_cuadratica.json`, figura `fig4_optimizadores_cuadratica.png`.

| Optimizador | f − f* tras 60 pasos | f − f* tras 300 pasos | Pasos hasta 10⁻⁶ |
|---|---|---|---|
| SGD (η = 0.07) | 1.32·10⁻³ | 9.8·10⁻¹⁹ | 110 |
| **Momentum (η = 0.03, β = 0.7)** | **2.28·10⁻⁸** | 3.8·10⁻⁴⁶ | **44** |
| Nesterov (η = 0.03, β = 0.7) | 2.87·10⁻⁷ | 1.9·10⁻⁴⁰ | 57 |
| AdaGrad (η = 0.5) | 1.19·10⁻² | 1.1·10⁻¹² | 158 |
| RMSProp (η = 0.05, ρ = 0.9) | 5.10·10⁻¹ | **8.1·10⁻³** | 113 |
| RMSProp + coseno | 5.74·10⁻¹ | 1.0·10⁻³¹ | 122 |
| Adam (η = 0.1) | 2.57·10⁻² | 5.5·10⁻¹³ | 157 |
| Adam + coseno (η = 0.1) | 3.24·10⁻² | 2.2·10⁻⁹ | 162 |

**Interpretación.**
- **Momentum es el más rápido** (44 pasos, frente a 110 de SGD). En la dirección de curvatura alta (λ = 25) las oscilaciones se cancelan en el promedio de v. En la dirección plana (λ = 1) los gradientes se suman y la velocidad efectiva crece hasta η/(1 − β).
- **RMSProp sin planificador no converge:** a los 300 pasos aún le queda 8.1·10⁻³. Divide entre √v ≈ |g|, así que su paso tiene magnitud ≈ η en cada coordenada aunque θ esté cerca del mínimo, y oscila alrededor de él. Con el **coseno**, η → 0 y la oscilación se apaga: el mismo RMSProp llega a 10⁻³¹.
- Los métodos adaptativos (AdaGrad, Adam) no ganan en este problema: con solo dos coordenadas y A diagonal, Momentum bien sintonizado ya compensa el mal condicionamiento.

### 1.2 MLP en MNIST

MLP 784–256–128–10 con ReLU, lote 128, 5 épocas, misma semilla para todos. Fuente: `exp_optimizadores_mnist.json`, figura `exp_optimizadores_mnist.png`.

| Optimizador | Val. (época 5) | Test | ‖W‖ final |
|---|---|---|---|
| SGD (η = 0.1) | 95.98 % | 96.65 % | 29.8 |
| Momentum (η = 0.01, β = 0.9) | 96.26 % | 96.85 % | 29.8 |
| Nesterov (η = 0.01, β = 0.9) | 96.16 % | 96.89 % | 29.8 |
| AdaGrad (η = 0.01) | 97.30 % | 97.69 % | 33.1 |
| RMSProp (η = 10⁻³) | 97.42 % | 97.66 % | 38.1 |
| Adam (η = 10⁻³) | 97.66 % | **97.73 %** | 37.0 |
| **Adam + L2 (λ = 10⁻²)** | 94.14 % | **94.73 %** | **7.8** |
| **AdamW (λ = 10⁻²)** | 97.58 % | **97.69 %** | 36.4 |

**Interpretación.** Los adaptativos superan a SGD/Momentum por ≈ 1 punto en 5 épocas. Con el mismo λ = 10⁻², **Adam + L2 pierde 3 puntos (94.73 %) y AdamW no pierde nada (97.69 %)**. La norma de los pesos lo explica: L2 acoplada los aplasta hasta 7.8, porque al pasar por la normalización de Adam el término λθ pesa tanto como el gradiente de los datos; AdamW los deja en 36.4, cerca de Adam sin regularizar. Por eso λ no es transferible entre Adam + L2 y AdamW.

## 2. Planificadores de la tasa y recorte del gradiente

| Planificador | η en el paso t |
|---|---|
| `StepLR` | η₀ · γ^⌊t / s⌋ |
| `CosineAnnealingLR` | η_min + ½ (η₀ − η_min)(1 + cos(π t / T)) |
| `WarmupCosine` | lineal η₀ (t + 1)/T_w en los primeros T_w pasos; luego coseno hasta T |

El calentamiento evita pasos grandes cuando m y v de Adam todavía son estimaciones ruidosas. El coseno reduce η suavemente hasta 0, lo que elimina la oscilación final (ver RMSProp en la Fig. 4). Los modelos de lenguaje usan AdamW (λ = 10⁻²) con `WarmupCosine` (T_w = 50, T = 600).

**Recorte por norma global** (`clip_grad_norm`): g ← g · min(1, c/‖g‖), con la norma calculada sobre *todos* los parámetros a la vez para conservar la dirección del gradiente. Si la norma no es finita, se lanza un error en vez de propagar NaN.

## 3. Atención multi-cabeza (Ec. 28–29)

S = QKᵀ/√d_k + M, A = softmax por filas de S, O = AV, con d_k = d_model / h por cabeza.

- **Escala 1/√d_k.** Si q y k tienen componentes de varianza 1, qᵀk es una suma de d_k términos y tiene varianza d_k. Sin escalar, los logits crecen con √d_k, la softmax se satura (casi one-hot) y su Jacobiano A(δ − A) tiende a 0: el gradiente se desvanece.
- **Máscara causal.** M tiene −∞ sobre la diagonal (`np.triu(..., k=1)`), así que exp(−∞) = 0: la posición i solo atiende a j ≤ i. Lo verifican `test_attention_rows_sum_to_one_and_causal_mask` y `test_causal_attention_independence` (cambiar el futuro no altera las salidas pasadas).
- **Backward (VJP).** dV = AᵀdO, dA = dO Vᵀ, dS = A ⊙ (dA − rowsum(dA ⊙ A)), dQ = dS K/√d_k, dK = dSᵀQ/√d_k. Como X alimenta a Q, K y V, sus tres contribuciones se suman (fan-out, Ec. 5).
- **∂L/∂b_K ≡ 0.** b_K suma qᵢᵀb_K a *toda la fila i* de S, y la softmax es invariante a sumar una constante por fila. Por eso el sesgo de K no cambia la pérdida y su gradiente es exactamente 0. En la tabla H2 (`results/gradcheck.md`), `Wk.b` sale *inconcluso*: el error relativo de la Ec. 14 divide ruido de redondeo entre el piso 10⁻⁸. Un test aparte comprueba |g| < 10⁻¹². No es un error del backward (caso 2 de `docs/BITACORA_DEPURACION.md`).

Todos los módulos de atención pasan el gradient checking: `MultiHeadAttention`, la versión causal y `TransformerBlock` pre-LN.

## 4. Bloque Transformer pre-LN (Sec. 3.7.4)

x ← x + MHA(LN(x)) ; x ← x + FFN(LN(x)), con FFN = Linear(d, 4d) → GELU → Linear(4d, d).

En el código, `TransformerBlock` combina `Residual` (de `nn/container.py`) con `_PreLN`, que aplica `LayerNorm` antes de cada subcapa. El atajo residual da ∂L/∂x = g + J_Fᵀ g (Ec. 30): la identidad deja pasar el gradiente sin atenuar por toda la pila. Con LN *antes* de la subcapa (pre-LN), ese camino directo queda limpio, sin normalización encima, lo que estabiliza el entrenamiento sin necesitar calentamientos muy largos. LayerNorm normaliza por ejemplo y por posición, no depende del lote y se comporta igual en train y en eval. El modelo de lenguaje añade codificación posicional sinusoidal (sin parámetros) y un LayerNorm final.

## 5. Modelos de lenguaje por carácter en tiny Shakespeare

Corpus: tiny Shakespeare (1,115,394 caracteres, vocabulario de 65), 90 % entrenamiento y 10 % validación. Configuración común: d = 128, 2 capas, secuencia de 64, lote de 32, **600 iteraciones**, AdamW (η = 3·10⁻³, λ = 10⁻²) con warmup + coseno y recorte c = 1. Transformer con 4 cabezas.

| Modelo | Parámetros | Pérdida val. final (nats) | bits/carácter | JSON |
|---|---|---|---|---|
| RNN | 82,497 | **1.952** | 2.82 | `exp_char_rnn.json` |
| LSTM | 279,873 | 2.112 | 3.05 | `exp_char_lstm.json` |
| Transformer | 413,505 | 1.967 | 2.84 | `exp_char_transformer.json` |
| RNN sin recorte | 82,497 | 1.965 | 2.83 | `exp_char_rnn_noclip.json` |

Evolución de la pérdida de validación (iteraciones 100 → 600):
- RNN: 2.31 → 2.12 → 2.00 → 1.96 → 1.96 → 1.95
- LSTM: 2.74 → 2.31 → 2.20 → 2.13 → 2.11 → 2.11
- Transformer: 2.56 → 2.30 → 2.12 → 2.00 → 1.97 → 1.97

**Interpretación.**
- Con este presupuesto corto (600 iteraciones ≈ 1.2 millones de caracteres, una sola pasada del corpus), **la RNN y el Transformer empatan** (1.95 y 1.97). La diferencia de 0.016 nats es menor que el ruido de la estimación: la validación usa solo 5 lotes, unos 10 mil caracteres.
- **El LSTM termina peor (2.11) y es el que más lento arranca** (2.74 a las 100 iteraciones). Tiene 3.4 veces los parámetros de la RNN y 4 compuertas por aprender; con 600 pasos y el η decayendo por el coseno, no llega a aprovechar su memoria de largo plazo. Esto **no** contradice la teoría: la ventaja del LSTM (Ec. 27, gradiente a través de la celda c) aparece con dependencias largas y entrenamientos largos, no en una pasada.
- El Transformer sigue bajando de forma sostenida hasta el final. Es el candidato a mejorar más con más iteraciones, pero no lo afirmamos sin la corrida.
- Las tres muestras de texto generadas ya imitan el formato del corpus (nombres en mayúsculas seguidos de dos puntos y saltos de línea) con palabras inglesas parciales.

### 5.1 Recorte del gradiente (Ec. 26)

Fuente: `exp_char_rnn_recorte.json`, figura `exp_char_rnn_recorte.png`.

| | Pérdida val. final | ‖g‖ máximo | Iteraciones con ‖g‖ > 1 |
|---|---|---|---|
| RNN con recorte (c = 1) | 1.952 | 3.03 | 17 |
| RNN sin recorte | 1.965 | 2.70 | 19 |

El recorte **sí actuó** (17 iteraciones, todas al inicio, durante el calentamiento), pero **el gradiente no explotó**: la norma máxima fue ≈ 3 y luego bajó a ≈ 0.35. Las dos curvas casi coinciden. La razón es que AdamW normaliza cada paso por √v̂ y el warmup mantiene η pequeño al inicio, así que el tamaño del paso ya está acotado. Una prueba adicional con η = 10⁻² (no guardada en `results/`) dio el mismo resultado: ‖g‖ máximo de 2.8 y pérdidas de 1.801 y 1.808. Conclusión para la exposición: la Ec. 26 dice cuándo el producto de Jacobianos *puede* explotar (radio espectral de W_hh > 1), no que explote siempre; con Adam y warmup no ocurrió en estas corridas.

## 6. Limitaciones

- Una sola semilla por configuración; no hay intervalos de confianza.
- La pérdida de validación de los modelos de lenguaje se estima con 5 lotes: diferencias menores a ≈ 0.05 nats no son concluyentes.
- 600 iteraciones es un presupuesto pequeño; el ranking RNN, Transformer, LSTM puede cambiar con entrenamientos más largos.
- MNIST con 5 épocas: compara la velocidad de los optimizadores, no su exactitud final.

---

## Preparación para preguntas

**¿Por qué un error relativo grande en `b_K` no es un error?** Porque ∂L/∂b_K = 0 por estructura: la softmax es invariante a sumar una constante por fila, y b_K suma exactamente eso. El error relativo divide un |g − ĝ| ≈ 10⁻¹¹ (puro redondeo) entre un piso de 10⁻⁸. Se clasifica como inconcluso y se verifica aparte que |g| < 10⁻¹².

**¿Qué diferencia hay entre L2 y weight decay en Adam?** Con L2, λθ entra en m y v y queda dividido entre √v̂: el decaimiento depende de la historia del gradiente de cada peso. Con AdamW se aplica fuera, con la misma fuerza para todos. Con λ = 10⁻² en MNIST: 94.73 % (‖W‖ = 7.8) frente a 97.69 % (‖W‖ = 36.4).

**¿Por qué se divide entre √d_k?** Para que Var(qᵀk) sea 1 y no d_k. Sin la escala, la softmax se satura y su Jacobiano tiende a cero.

**¿Por qué el primer paso de Adam es η·sign(g)?** Por la corrección de sesgo: en t = 1, m̂ = g y v̂ = g².

**¿Por qué RMSProp oscila sin planificador?** Su paso ≈ η·g/|g| tiene magnitud fija aunque θ esté cerca del mínimo. El coseno lleva η → 0.

**¿Por qué el LSTM salió peor que la RNN?** Más parámetros y compuertas con solo 600 iteraciones; su ventaja teórica aparece con dependencias largas y más entrenamiento. Es una limitación del presupuesto, no un error de implementación: el LSTM pasa el gradient checking.
