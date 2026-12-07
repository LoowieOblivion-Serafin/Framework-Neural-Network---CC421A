// Notas de exposición de Aarón (bloque 3, 10:00–15:00). Compilar desde entrega_final/:
//   typst compile --root .. notas/notas_exposicion_aaron.typ notas/notas_exposicion_aaron.pdf
#import "../comun/lib.typ": report
#import "../comun/meta.typ": *
#import "../comun/estilo.typ": tabla, nota

#show: doc => report(
  title: "Notas de exposición",
  subtitle: [Bloque 3 (10:00–15:00): optimizadores, atención y Transformer · Ángel Aarón Flores Alberca],
  authors: (autores.at(0),),
  curso: curso,
  profesor: profesor,
  lang: "es",
  font: "Libertinus Serif",
  font-size: 11pt,
  table-of-contents: false,
  table-of-figures: false,
  table-of-tables: false,
  footer-note: [Notas de exposición · Aarón · uso interno],
  cover-image: image("../comun/fc_logo.png", width: 40%),
  date: fecha,
  doc,
)

#set heading(numbering: "1.1.")
#show figure.where(kind: table): set figure.caption(position: top)
#let guion(body) = block(width: 100%, inset: (left: 10pt, y: 6pt), stroke: (left: 2pt + rgb("#8c1d18")), text(style: "italic", body))

Apuntes para el bloque 3 de la exposición: diapositivas 15–21 (según el contador del pie) de `entrega_final/diapositivas/diapositivas.pdf`. Las referencias son `archivo:línea` del código actual (verificadas el 06/12/2026). Toda cifra sale de un JSON de `results/`; si alguien pide la fuente, está en la tabla de la sección 1.

= Cifras para decir en voz alta

#tabla(
  [Cifras del bloque 3 y su fuente.],
  columns: (1.3fr, auto, 1.2fr),
  [*Qué*], [*Valor*], [*Fuente*],
  [Pasos hasta 10⁻⁶ en la cuadrática (κ = 25)], [Momentum 44 · SGD 110 · Adam 157], [`exp_optim_cuadratica.json`],
  [RMSProp a 300 pasos], [sin planificador 8.1·10⁻³ · con coseno 10⁻³¹], [`exp_optim_cuadratica.json`],
  [MNIST, 5 épocas, λ = 10⁻²], [Adam + L2 94.73 % · AdamW 97.69 % · Adam 97.73 %], [`exp_optimizadores_mnist.json`],
  [Norma de los pesos ‖W‖], [Adam + L2 7.8 · AdamW 36.4 · Adam 37.0], [`exp_optimizadores_mnist.json`],
  [Shakespeare, pérdida de val. (nats)], [RNN 1.952 · Transformer 1.967 · LSTM 2.112], [`exp_char_*.json`],
  [Parámetros (calculados)], [RNN 82,497 · LSTM 279,873 · Transformer 413,505], [arquitectura; no está en el JSON],
  [Recorte], [actuó en 17 iteraciones (todas ≤ 47, en el calentamiento); ‖g‖ máx 3.03], [`exp_char_rnn_recorte.json`],
  [H2 de mis módulos], [MHA 0.04 · MHA causal 0.06 · TransformerBlock 0.18 (margen)], [`results/gradcheck.md`],
)

#nota[*Cuidado con dos cifras.* (1) No digas que «el recorte no actuó»: actuó en 17 iteraciones; lo que no hubo fue explosión. (2) No cites la prueba con η = 10⁻²: no está guardada en `results/` y se retiró del informe.]

= Guion cronometrado (10:00–15:00)

Unas 670 palabras a ≈ 135 por minuto. Es un guion para hablar, no para leer.

== Diapositiva 15 (10:00–11:00) · Momentum es el más rápido; RMSProp necesita el coseno

#guion[Gracias, Álvaro. Ya sabemos arrancar la red; ahora, cómo llegar rápido al mínimo. Empezamos con un problema de juguete que concentra la dificultad: una cuadrática mal condicionada, con una dirección 25 veces más curva que la otra. SGD necesita 110 pasos para bajar de diez a la menos seis. Momentum lo hace en 44: en la dirección curva las oscilaciones se cancelan en el promedio, y en la dirección plana los gradientes se suman y la velocidad crece. Lo interesante es RMSProp: sin planificador no converge. Divide entre la raíz del promedio de g al cuadrado, así que su paso tiene siempre tamaño eta, aunque ya esté junto al mínimo, y oscila. Con el coseno, eta va a cero y la oscilación se apaga: llega a diez a la menos treinta y uno.]

Muestra: `fig4_optimizadores_cuadratica.png`. Señala las trayectorias de Momentum y de RMSProp.

== Diapositiva 16 (11:00–12:00) · Adam + L2 pierde 3 puntos; AdamW no pierde nada

#guion[En MNIST, los métodos adaptativos superan a SGD por cerca de un punto en cinco épocas. Pero el resultado clave es esta fila: con el mismo lambda de diez a la menos dos, Adam con L2 acoplada cae a 94.73 %, y AdamW se queda en 97.69 %, igual que Adam sin regularizar. ¿Por qué? Con L2, lambda por theta se suma al gradiente antes de entrar en m y v, y Adam lo divide entre la raíz de v: cada peso recibe un decaimiento distinto según la historia de su gradiente. AdamW aplica el decaimiento fuera, después de la normalización, igual para todos los pesos. La norma de los pesos lo muestra: L2 los aplasta hasta 7.8; AdamW los deja en 36. Conclusión práctica: lambda no se puede trasladar de uno a otro.]

Muestra: tabla de la diapositiva y `exp_optimizadores_mnist.png`.

== Diapositiva 17 (12:00–12:45) · Corrección de sesgo y planificadores

#guion[Dos detalles de Adam. Primero, m y v empiezan en cero, así que al inicio subestiman: se corrigen dividiendo entre uno menos beta a la t. En el primer paso, m sombrero es g y v sombrero es g al cuadrado, así que el paso vale eta por el signo de g, sin importar la escala del gradiente; hay un test que lo comprueba. Segundo, los planificadores: StepLR baja por escalones, el coseno lleva eta a cero suavemente, y el calentamiento empieza con pasos pequeños mientras m y v todavía son ruidosos.]

== Diapositiva 18 (12:45–13:30) · Atención: √d_k, máscara y ∂L/∂b_K = 0

#guion[La atención es softmax de Q por K transpuesta entre raíz de d_k, por V. ¿Por qué raíz de d_k? Porque el producto q por k suma d_k términos y su varianza crece con d_k: sin escalar, la softmax se satura, se vuelve casi one-hot y su gradiente se anula. La máscara causal pone menos infinito sobre la diagonal, y así cada posición solo ve el pasado. Y un detalle que aparece en la tabla H2: el sesgo de la clave suma la misma constante a toda una fila, y la softmax no cambia si le sumas una constante. Su gradiente es exactamente cero: por eso sale inconcluso, y se verifica aparte.]

== Diapositiva 19 (13:30–14:00) · Transformer pre-LN

#guion[El bloque Transformer es pre-LN: normalizamos antes de cada subcapa y sumamos la conexión residual. El gradiente del atajo es g más el de la subcapa: la identidad lo deja pasar intacto por toda la pila, y con la normalización antes, ese camino queda limpio.]

== Diapositiva 20 (14:00–14:35) · Shakespeare: la RNN y el Transformer empatan

#guion[Lo probamos en tiny Shakespeare, prediciendo el siguiente carácter, con 600 iteraciones. La RNN y el Transformer empatan, 1.95 y 1.97 nats: la diferencia es menor que el ruido de la validación. La LSTM queda atrás, con 2.11: tiene más del triple de parámetros y no le alcanza una pasada por el corpus para aprovechar su memoria.]

== Diapositiva 21 (14:35–15:00) · El recorte actuó, pero no hubo explosión

#guion[Por último, el recorte del gradiente: actuó en 17 iteraciones, todas durante el calentamiento, pero el gradiente nunca pasó de 3, y con y sin recorte la RNN termina casi igual. Con AdamW el paso ya está acotado. La ecuación 26 dice cuándo puede explotar, no que explote siempre. Jarem continúa con las convoluciones.]

== Si te pasas del tiempo (recorta en este orden)

+ Diapositiva 17: di solo «el primer paso de Adam vale eta por el signo de g» y pasa a la siguiente (ahorra ≈ 25 s).
+ Diapositiva 19: una sola frase sobre el atajo residual (ahorra ≈ 15 s).
+ Diapositiva 15: omite la explicación de Momentum en la dirección plana (ahorra ≈ 10 s).
+ *Nunca recortes* la fila Adam + L2 frente a AdamW ni la frase puente hacia Jarem.

== Transiciones

- *De Álvaro a ti (10:00):* «Ya sabemos cómo arrancar y cómo evitar el sobreajuste; ahora, cómo se llega rápido al mínimo y cómo se modelan secuencias con atención».
- *De ti a Jarem (15:00):* «Hasta aquí todo fueron capas densas y secuencias. Jarem presenta las convoluciones, los resultados finales y la demostración».

= Lo que tienes que poder explicar sin mirar el código

== Optimizadores (`dlcero/optim.py`)

- *Interfaz común.* `Optimizer` recorre los parámetros y llama a `_update(p, estado)` (`:14-42`). El _weight decay_ acoplado (L2) se suma al gradiente con `_coupled_grad`.
- *Adam y AdamW* (`:94-121`): `_update` en `:107-116`. Con `decoupled=False`, `g = _coupled_grad(p, wd)`, así que λθ entra en m y v. Con `decoupled=True`, el paso es `m_hat/(sqrt(v_hat)+eps) + wd*p.data` (`:113-115`), solo si `p.decay`. `AdamW` es `Adam(decoupled=True)` (`:119-121`).
- *Corrección de sesgo* (`:111-112`): `m_hat = m/(1 - b1**t)`, `v_hat = v/(1 - b2**t)`. Test: `test_adam_first_step_is_lr_times_sign` (`tests/test_components.py:89`), con gradientes 3, −10⁻³ y 50: los tres pasos valen exactamente η.
- *Adam + L2 ≠ AdamW*: `test_adamw_differs_from_adam_l2` (`tests/test_components.py:96`) y `test_adamw_decoupled_and_bias_exempt` (`tests/test_casos_limite.py:98`), que además comprueba que los sesgos no decaen.
- *Recorte* `clip_grad_norm` (`:130-141`): norma global en float64 sobre todos los parámetros; si no es finita, `FloatingPointError` (`:135-136`); si supera c, todos los gradientes se escalan por c/‖g‖, lo que conserva la dirección.
- *Planificadores:* `StepLR` (`:166`), `CosineAnnealingLR` (`:175`), `WarmupCosine` (`:187`). El calentamiento usa η₀(t + 1)/T_w, así que el primer paso ya es mayor que 0.

== Fig. 4: por qué Momentum gana y RMSProp oscila

- f(θ) = ½θᵀAθ con A = diag(1, 25). El gradiente en la dirección curva es 25 veces mayor.
- *SGD* debe usar η < 2/25 para no divergir en la dirección curva, y entonces avanza lento en la plana.
- *Momentum:* v ← βv + g. En la dirección curva, g cambia de signo y se cancela en v; en la plana, g tiene siempre el mismo signo y v crece hasta g/(1 − β): la velocidad efectiva es η/(1 − β).
- *RMSProp:* el paso es ηg/√v ≈ η·sign(g): tamaño fijo cerca del mínimo, así que rebota. Con el coseno, η → 0 y el rebote se apaga.

== Atención (`dlcero/nn/attention.py`)

- Escala `1/np.sqrt(self.dk)` (`:46`); máscara `np.triu(..., k=1)` con −∞ (`:50-51`); softmax por filas (`:52`).
- *Backward* (`:58-70`): dV = AᵀdO, dA = dO Vᵀ, dS = A ⊙ (dA − Σ(dA ⊙ A)), dQ = dS K·escala, dK = dSᵀQ·escala. Al final se suman las tres contribuciones a X (`:67-70`): es el fan-out de la Ec. 5.
- *∂L/∂b_K ≡ 0:* $S_(i j) = q_i^T (k_j + b_K) \/ sqrt(d_k)$, y el término $q_i^T b_K$ es el mismo para toda la fila i. La softmax es invariante a sumar una constante por fila, así que b_K no cambia A, ni la salida, ni la pérdida. Test: `tests/test_gradcheck.py:195-201` exige |g| < 10⁻¹².
- Máscara causal: `test_attention_rows_sum_to_one_and_causal_mask` (`tests/test_gradcheck.py:206`) y `test_causal_attention_independence` (`tests/test_casos_limite.py:72`).

== Transformer pre-LN (`dlcero/nn/attention.py:93-125`)

- `_PreLN` (`:93-105`): forward `sub(ln(x))`; backward `ln.backward(sub.backward(g))`.
- `TransformerBlock` (`:108-125`): `Sequential(Residual(_PreLN(d, MHA)), Residual(_PreLN(d, FFN)))`, con FFN = Linear(d, 4d) → GELU → Linear(4d, d).
- `LayerNorm` es de Jarem (`nn/norm.py`) y `Residual` de Amir (`nn/container.py`); tú explicas cómo se combinan.
- *Por qué pre-LN:* en post-LN la normalización queda sobre el camino residual y altera el gradiente de la identidad; en pre-LN el atajo es una suma pura (Ec. 30).

= Banco de preguntas

#let pr(q, a) = block(breakable: false, below: 0.9em)[*#q* \ #a]

#pr([¿Por qué un error relativo grande en `b_K` no es un error?], [Porque ∂L/∂b_K = 0 por estructura: b_K suma una constante a cada fila de S y la softmax es invariante a eso. La Ec. 14 divide |g − ĝ| ≈ 10⁻¹¹, puro redondeo, entre un piso de 10⁻⁸. Por eso el verificador lo marca como inconcluso y un test aparte comprueba que |g| < 10⁻¹².])

#pr([¿Qué diferencia hay entre L2 y _weight decay_ en Adam?], [Con L2, λθ entra en m y v y queda dividido entre √v̂: el decaimiento depende de la historia del gradiente de cada peso. Con AdamW se aplica fuera, con la misma fuerza para todos. Con λ = 10⁻² en MNIST: 94.73 % (‖W‖ = 7.8) frente a 97.69 % (‖W‖ = 36.4). En SGD sin momentum las dos son equivalentes; en Adam no.])

#pr([¿Por qué se divide entre √d_k?], [Para que la varianza de qᵀk sea 1 y no d_k. Sin la escala, los logits crecen con √d_k, la softmax se satura y su Jacobiano tiende a cero: el gradiente se desvanece.])

#pr([¿Por qué el primer paso de Adam es η·sign(g)?], [Por la corrección de sesgo: en t = 1, m̂ = g y v̂ = g², así que m̂/√v̂ = g/|g|. Con ε despreciable, el paso tiene tamaño η en cada coordenada.])

#pr([¿Por qué RMSProp oscila sin planificador?], [Su paso ≈ ηg/|g| tiene magnitud fija aunque θ esté cerca del mínimo. El coseno lleva η a 0 y la oscilación desaparece: de 8.1·10⁻³ a 10⁻³¹ a los 300 pasos.])

#pr([¿Por qué la LSTM salió peor que la RNN?], [Más parámetros (3.4 veces) y cuatro compuertas, con solo 600 iteraciones. Su ventaja teórica (el camino aditivo de la Ec. 27; Álvaro mostró que conserva el 4 % del gradiente a 59 pasos) aparece con dependencias largas y entrenamientos largos. La LSTM pasa el _gradient checking_ con margen 0.08: no es un error de implementación.])

#pr([¿Entonces la RNN es mejor que el Transformer?], [No se puede concluir: 1.952 frente a 1.967 es una diferencia de 0.016 nats, menor que el ruido de una validación de 5 lotes, con una sola semilla. El Transformer seguía bajando al final.])

#pr([Si el recorte casi no cambió nada, ¿para qué sirve?], [Es un seguro contra la explosión (Ec. 26). Actuó en 17 iteraciones al inicio; con AdamW y calentamiento el paso ya estaba acotado y la explosión no llegó a darse. Con SGD, o con ‖W_hh‖ > 1 como en el experimento de Álvaro, la señal crece de forma geométrica.])

#pr([¿Por qué la norma global y no recortar cada parámetro?], [Porque escalar todo el vector por el mismo factor conserva la dirección del gradiente; recortar por separado la cambiaría.])

#pr([¿Por qué pre-LN y no post-LN, como en el artículo original?], [En pre-LN el atajo residual es una suma pura y el gradiente de la identidad llega intacto a todas las capas; eso estabiliza el entrenamiento sin calentamientos largos. En post-LN la normalización queda encima del atajo.])

#pr([¿Cómo saben que el backward de la atención es correcto?], [Por el _gradient checking_: MHA (margen 0.04), MHA causal (0.06) y TransformerBlock (0.18) aprueban con margen menor que 1, y los tests de la máscara causal comprueban que cambiar el futuro no altera las salidas pasadas.])
