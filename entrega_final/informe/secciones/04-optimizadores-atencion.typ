#import "../../comun/estilo.typ": *

= Optimizadores, atención y modelos de lenguaje <sec:optim>

== Optimizadores (Tabla 6, Ec. 18–19)

Todos los optimizadores de `dlcero/optim.py` comparten la interfaz `step()`/`zero_grad()` sobre los `Parameter` del modelo. Cada uno solo define su regla de actualización `_update(p, estado)`:

#tabla(
  [Reglas de actualización por parámetro.],
  columns: (auto, 1fr),
  [*Optimizador*], [*Regla*],
  [SGD], [$theta <- theta - eta g$],
  [Momentum (bola pesada)], [$v <- beta v + g; quad theta <- theta - eta v$],
  [Nesterov], [$u <- beta u + g; quad theta <- theta - eta (g + beta u)$],
  [AdaGrad], [$s <- s + g^2; quad theta <- theta - eta g \/ (sqrt(s) + epsilon)$],
  [RMSProp], [$v <- rho v + (1 - rho) g^2; quad theta <- theta - eta g \/ (sqrt(v) + epsilon)$],
  [Adam (Ec. 18) @kingma2015adam], [$m <- beta_1 m + (1 - beta_1) g; quad v <- beta_2 v + (1 - beta_2) g^2; quad theta <- theta - eta hat(m) \/ (sqrt(hat(v)) + epsilon)$],
  [AdamW (Ec. 19) @loshchilov2019decoupled], [igual que Adam, más $theta <- theta - eta lambda theta$ fuera de m y v],
)

*Corrección de sesgo.* m y v parten de 0, así que en los primeros pasos subestiman sus valores. Se corrigen con $hat(m) = m \/ (1 - beta_1^t)$ y $hat(v) = v \/ (1 - beta_2^t)$. En t = 1, $hat(m) = g$ y $hat(v) = g^2$, de modo que el primer paso vale η·g/|g| = η·sign(g), sin importar la escala del gradiente (test `test_adam_first_step_is_lr_times_sign`).

*L2 acoplada frente a _weight decay_ desacoplado.* Con L2 acoplada, λθ se suma al gradiente _antes_ de entrar en m y v, y Adam lo divide entre $sqrt(hat(v))$. Los pesos con gradiente grande reciben poco decaimiento y los de gradiente pequeño, mucho: la regularización deja de ser uniforme. AdamW aplica λθ _después_ de la normalización adaptativa, igual para todos los pesos. Los sesgos y los γ/β de normalización se excluyen del decaimiento (`Parameter(decay=False)`). El test `test_adamw_differs_from_adam_l2` comprueba que las dos variantes dan actualizaciones distintas con el mismo λ.

=== Cuadrática mal condicionada (Fig. 4)

$f(theta) = 1/2 theta^T A theta$ con A = diag(1, 25) (κ = 25) y θ₀ = (−4, 1.5). Fuente: `results/exp_optim_cuadratica.json`.

#tabla(
  [Brecha f − f\* en la cuadrática con κ = 25 (`results/exp_optim_cuadratica.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Optimizador*], [*f − f\* tras 60 pasos*], [*f − f\* tras 300 pasos*], [*Primer paso bajo 10⁻⁶*],
  [SGD (η = 0.07)], [1.32·10⁻³], [9.8·10⁻¹⁹], [110],
  [*Momentum (η = 0.03, β = 0.7)*], [*2.28·10⁻⁸*], [3.8·10⁻⁴⁶], [*44*],
  [Nesterov (η = 0.03, β = 0.7)], [2.87·10⁻⁷], [1.9·10⁻⁴⁰], [57],
  [AdaGrad (η = 0.5)], [1.19·10⁻²], [1.1·10⁻¹²], [158],
  [RMSProp (η = 0.05, ρ = 0.9)], [5.10·10⁻¹], [*8.1·10⁻³*], [113#footnote[RMSProp sin planificador baja de 10⁻⁶ en el paso 113, pero no se queda ahí: sigue oscilando y a los 300 pasos su brecha vuelve a ser 8.1·10⁻³.]],
  [RMSProp + coseno], [5.74·10⁻¹], [1.0·10⁻³¹], [122],
  [Adam (η = 0.1)], [2.57·10⁻²], [5.5·10⁻¹³], [157],
  [Adam + coseno (η = 0.1)], [3.24·10⁻²], [2.2·10⁻⁹], [162],
)

#fig("fig4_optimizadores_cuadratica.png", [Trayectorias y convergencia de los optimizadores en la cuadrática con κ = 25.], width: 92%)

*Interpretación.*
- *Momentum es el más rápido* (44 pasos, frente a 110 de SGD). En la dirección de curvatura alta (λ = 25), las oscilaciones se cancelan en el promedio de v. En la dirección plana (λ = 1) los gradientes se suman y la velocidad efectiva crece hasta η/(1 − β).
- *RMSProp sin planificador no converge*: a los 300 pasos aún le queda 8.1·10⁻³. Divide entre $sqrt(v) approx |g|$, así que su paso tiene magnitud ≈ η en cada coordenada aunque θ esté cerca del mínimo, y oscila alrededor de él. Con el *coseno*, η → 0 y la oscilación se apaga: el mismo RMSProp llega a 10⁻³¹.
- Los métodos adaptativos (AdaGrad, Adam) no ganan en este problema. Con solo dos coordenadas y A diagonal, un Momentum bien sintonizado ya compensa el mal condicionamiento.

=== MLP en MNIST

MLP 784–256–128–10 con ReLU, lote 128, 5 épocas y la misma semilla para todos. Fuente: `results/exp_optimizadores_mnist.json`.

#tabla(
  [Optimizadores en MNIST tras 5 épocas (`results/exp_optimizadores_mnist.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Optimizador*], [*Validación (época 5)*], [*Prueba*], [*‖W‖ final*],
  [SGD (η = 0.1)], [95.98 %], [96.65 %], [29.8],
  [Momentum (η = 0.01, β = 0.9)], [96.26 %], [96.85 %], [29.8],
  [Nesterov (η = 0.01, β = 0.9)], [96.16 %], [96.89 %], [29.8],
  [AdaGrad (η = 0.01)], [97.30 %], [97.69 %], [33.1],
  [RMSProp (η = 10⁻³)], [97.42 %], [97.66 %], [38.1],
  [Adam (η = 10⁻³)], [97.66 %], [*97.73 %*], [37.0],
  [*Adam + L2 (λ = 10⁻²)*], [94.14 %], [*94.73 %*], [*7.8*],
  [*AdamW (λ = 10⁻²)*], [97.58 %], [*97.69 %*], [36.4],
)

#fig("exp_optimizadores_mnist.png", [Exactitud de validación por época de cada optimizador en MNIST.], width: 85%)

*Interpretación.* Los adaptativos superan a SGD y Momentum en ≈ 1 punto en 5 épocas. Con el mismo λ = 10⁻², *Adam + L2 pierde 3 puntos (94.73 %) y AdamW no pierde nada (97.69 %)*. La norma de los pesos es coherente con el mecanismo descrito arriba: L2 acoplada los aplasta hasta 7.8, mientras que AdamW los deja en 36.4, cerca de Adam sin regularizar. La explicación (al pasar por la normalización de Adam, el término λθ pesa tanto como el gradiente de los datos) se deduce de la Ec. 18; el experimento mide el efecto, no el mecanismo. En la práctica, λ no es transferible entre Adam + L2 y AdamW.

== Planificadores de la tasa y recorte del gradiente

#tabla(
  [Planificadores de la tasa de aprendizaje.],
  columns: (auto, 1fr),
  [*Planificador*], [*η en el paso t*],
  [`StepLR`], [$eta_0 gamma^(floor(t \/ s))$],
  [`CosineAnnealingLR`], [$eta_"min" + 1/2 (eta_0 - eta_"min")(1 + cos(pi t \/ T))$],
  [`WarmupCosine`], [lineal $eta_0 (t + 1) \/ T_w$ en los primeros $T_w$ pasos; luego coseno hasta T],
)

El calentamiento evita pasos grandes mientras m y v de Adam todavía son estimaciones ruidosas. El coseno reduce η suavemente hasta 0, lo que elimina la oscilación final (ver RMSProp arriba). Los modelos de lenguaje usan AdamW (λ = 10⁻²) con `WarmupCosine` (T_w = 50, T = 600).

*Recorte por norma global* (`clip_grad_norm`): $g <- g dot min(1, c \/ norm(g))$, con la norma calculada sobre _todos_ los parámetros a la vez para conservar la dirección del gradiente. Si la norma no es finita, se lanza un error en lugar de propagar NaN.

== Atención multi-cabeza (Ec. 28–29) <sec:atencion>

$ S = (Q K^T) / sqrt(d_k) + M, quad A = "softmax"_"filas"(S), quad O = A V, $
con $d_k = d_"model" \/ h$ por cabeza @vaswani2017attention.

- *Escala 1/√d_k.* Si q y k tienen componentes de varianza 1, qᵀk es una suma de d_k términos y tiene varianza d_k. Sin escalar, los logits crecen con √d_k, la softmax se satura (casi _one-hot_) y su Jacobiano A(δ − A) tiende a 0: el gradiente se desvanece.
- *Máscara causal.* M vale −∞ sobre la diagonal (`np.triu(..., k=1)`), y exp(−∞) = 0: la posición i solo atiende a las posiciones j ≤ i. Lo verifican `test_attention_rows_sum_to_one_and_causal_mask` y `test_causal_attention_independence` (cambiar el futuro no altera las salidas pasadas).
- *Backward (VJP).* $d V = A^T d O$, $d A = d O thin V^T$, $d S = A dot.o (d A - "rowsum"(d A dot.o A))$, $d Q = d S thin K \/ sqrt(d_k)$, $d K = d S^T Q \/ sqrt(d_k)$. Como X alimenta a Q, K y V, sus tres contribuciones se suman (fan-out, Ec. 5).
- *∂L/∂b_K ≡ 0.* b_K suma $q_i^T b_K$ a _toda la fila i_ de S, y la softmax es invariante a sumar una constante por fila. Por eso el sesgo de K no cambia la pérdida y su gradiente es exactamente 0. En la tabla H2, `Wk.b` sale _inconcluso_: el error relativo de la Ec. 14 dividiría ruido de redondeo entre el piso 10⁻⁸. Un test aparte comprueba |g| < 10⁻¹². No es un error del backward (bitácora, caso 2).

Todos los módulos de atención pasan el _gradient checking_: `MultiHeadAttention`, su versión causal y `TransformerBlock` pre-LN.

== Bloque Transformer pre-LN (Sec. 3.7.4)

$ bold(x) <- bold(x) + "MHA"("LN"(bold(x))), quad bold(x) <- bold(x) + "FFN"("LN"(bold(x))), $
con FFN = Linear(d, 4d) → GELU → Linear(4d, d).

En el código, `TransformerBlock` combina `Residual` (`nn/container.py`) con `_PreLN`, que aplica `LayerNorm` antes de cada subcapa. El atajo residual da $partial L \/ partial bold(x) = bold(g) + J_F^T bold(g)$ (Ec. 30): la identidad deja pasar el gradiente sin atenuar por toda la pila @he2016deep. Con la normalización _antes_ de la subcapa, ese camino directo queda limpio, sin normalización encima, lo que estabiliza el entrenamiento sin calentamientos largos. LayerNorm normaliza por ejemplo y por posición, no depende del lote y se comporta igual en entrenamiento y en evaluación. El modelo de lenguaje añade codificación posicional sinusoidal (sin parámetros) y un LayerNorm final.

== Modelos de lenguaje por carácter en _tiny Shakespeare_

Corpus: _tiny Shakespeare_ (1,115,394 caracteres y un vocabulario de 65, contados en el archivo descargado), con 90 % para entrenamiento y 10 % para validación. Configuración común (`config` de cada JSON): d = 128, 2 capas, secuencia de 64, lote de 32, *600 iteraciones*, AdamW (η = 3·10⁻³, λ = 10⁻²) con calentamiento y coseno, y recorte c = 1. El Transformer usa 4 cabezas.

#tabla(
  [Modelos de lenguaje por carácter en _tiny Shakespeare_ (`results/exp_char_*.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [*Modelo*], [*Parámetros*#footnote[Calculados a partir de la arquitectura; no figuran en los JSON.]], [*Pérdida val. final (nats)*], [*bits/carácter*],
  [RNN], [82,497], [*1.952*], [2.82],
  [LSTM], [279,873], [2.112], [3.05],
  [Transformer], [413,505], [1.967], [2.84],
  [RNN sin recorte], [82,497], [1.965], [2.83],
)

#tabla(
  [Pérdida de validación cada 100 iteraciones (`val_loss` de cada JSON).],
  columns: 7,
  align: (left, right, right, right, right, right, right),
  [*Modelo*], [*100*], [*200*], [*300*], [*400*], [*500*], [*600*],
  [RNN], [2.31], [2.12], [2.00], [1.96], [1.96], [1.95],
  [LSTM], [2.74], [2.31], [2.20], [2.13], [2.11], [2.11],
  [Transformer], [2.56], [2.30], [2.12], [2.00], [1.97], [1.97],
)

#grid(
  columns: 3,
  gutter: 6pt,
  figure(image("/results/figures/exp_char_rnn.png"), caption: [RNN.]),
  figure(image("/results/figures/exp_char_lstm.png"), caption: [LSTM.]),
  figure(image("/results/figures/exp_char_transformer.png"), caption: [Transformer.]),
)

*Interpretación.*
- Con este presupuesto corto (600 × 32 × 64 ≈ 1.2 millones de caracteres vistos, del orden de una pasada por el corpus de entrenamiento), *la RNN y el Transformer empatan* (1.952 y 1.967). La diferencia de 0.016 nats es menor que el ruido de la estimación: la validación usa solo 5 lotes, unos 10 mil caracteres.
- *La LSTM termina peor (2.112) y es la que más lento arranca* (2.74 a las 100 iteraciones). Tiene 3.4 veces los parámetros de la RNN y 4 compuertas por aprender. Con 600 pasos y η decayendo por el coseno, no llega a aprovechar su memoria de largo plazo. Esto *no* contradice la teoría: la ventaja de la LSTM (Ec. 27 y @sec:rnn) aparece con dependencias largas y entrenamientos largos, no en una pasada. La LSTM pasa el _gradient checking_, así que no es un error de implementación.
- El Transformer sigue bajando de forma sostenida hasta el final. Es el candidato a mejorar más con más iteraciones, pero no lo afirmamos sin esa corrida.

=== Recorte del gradiente (Ec. 26) <sec:recorte>

#tabla(
  [RNN con y sin recorte del gradiente (`results/exp_char_rnn_recorte.json`).],
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  [], [*Pérdida val. final*], [*‖g‖ máximo*], [*Iteraciones con ‖g‖ > 1*],
  [RNN con recorte (c = 1)], [1.952], [3.03], [17],
  [RNN sin recorte], [1.965], [2.70], [19],
)

#fig("exp_char_rnn_recorte.png", [Pérdida y norma del gradiente de la RNN con y sin recorte en _tiny Shakespeare_.], width: 85%)

El recorte *sí actuó* (en 17 iteraciones, al inicio, durante el calentamiento), pero *el gradiente no explotó*: la norma máxima fue ≈ 3 y las dos curvas casi coinciden. La razón es que AdamW normaliza cada paso entre $sqrt(hat(v))$ y el calentamiento mantiene η pequeño al inicio, de modo que el tamaño del paso ya está acotado. La Ec. 26 dice cuándo el producto de Jacobianos _puede_ explotar (‖W_hh‖ > 1, como en @sec:rnn), no que explote siempre; con Adam y calentamiento no ocurrió en estas corridas.
