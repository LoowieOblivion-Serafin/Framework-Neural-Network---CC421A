# Tarea de Álvaro Taipe: inicialización, recurrentes y regularización (bloque 2)

**Entrega:** lunes 7 de diciembre. **Ensayo general:** domingo 6.
**Tu frente (Tabla 7 del avance):** inicialización, recurrentes y regularización.
**Tu código:** `dlcero/init.py`, `dlcero/nn/recurrent.py`, `dlcero/nn/dropout.py`, penalizaciones L1/L2 de `dlcero/losses.py`.
**También explicas** (Tabla 7: la regularización es tuya), aunque el código está en archivos de otros: label smoothing (`losses.py`, Amir), parada temprana `EarlyStopping` (`train.py`, Amir), aumento de datos `random_crop_flip` (`data.py`, Jarem) y recorte `clip_grad_norm` (`optim.py`, Aarón). Léelos antes del ensayo: si te preguntan, tienes que poder señalar la línea.
**Tu bloque en la exposición:** 5:00–10:00 (segunda parte, después de Amir y antes de Aarón).

Marca cada casilla (`[x]`) cuando la termines y haz commit.

---

## 1. Preparar el entorno y volver a correr tus experimentos (hoy)

```powershell
git clone https://github.com/LoowieOblivion-Serafin/Framework-Neural-Network---CC421A.git
cd Framework-Neural-Network---CC421A
pip install -r requirements.txt
python -m pytest -q tests                 # debe decir: 110 passed
```

- [x] `110 passed` en tu PC.
- [x] Vuelve a correr tus dos experimentos (06/12: las cifras salieron idénticas a las tablas del punto 2) para que las cifras sean tuyas (el de varianza usa datos sintéticos; el de regularización descarga MNIST la primera vez):
  ```powershell
  python experiments/exp_varianza.py
  python experiments/exp_regularizacion.py --download
  ```
  Si alguna cifra cambia respecto a las tablas del punto 2, usa **la tuya** y corrige la tabla en este archivo.
- Ya están hechos: framework, tests (110), gradient checking (H2 25/25) y la bitácora de depuración (`docs/BITACORA_DEPURACION.md`), con el bug de la LSTM.
- Las corridas de Shakespeare con LSTM y RNN las hace **Aarón**. Tú usas su figura `results/figures/exp_char_rnn_recorte.png` (RNN con y sin recorte).

## 2. Lo que tienes que poder explicar sin mirar el código

### 2.1 Inicialización (Sec. 3.4, Ec. 15–17, Tabla 5)

- [ ] **Teorema 2:** Var[z⁽ˡ⁾] = n_{l−1}·Var[W]·𝔼[a²], adelante; atrás aparece n_l (fan-out) y 𝔼[σ′²].
- [ ] **Por qué 𝔼[a²] y no Var[a]:** con ReLU, 𝔼[a²] = ½·Var[z] y 𝔼[σ′²] = ½.
- [ ] **Los tres esquemas:**
  - LeCun: 1/n_in (lineal o tanh);
  - He: 2/n_in (ReLU);
  - Xavier: 2/(n_in + n_out), la media armónica de las condiciones hacia adelante y hacia atrás.
- [ ] **Ec. 17:** Var[z⁽ᴸ⁾] crece como χ^(L−1) con χ = n·Var[W]·c_σ. Solo χ = 1 es estable.
- [ ] **Tus números** (red ReLU de ancho 512 y 50 capas; `results/exp_varianza.json`):

  | Inicialización | χ | Varianza en la capa 50 | Lectura |
  |---|---:|---:|---|
  | N(0, 1) | 256 | ≈ 3.8·10¹²⁰ (teoría 5.2·10¹²⁰) | explota |
  | N(0, 0.01²) | 0.0256 | ≈ 1.3·10⁻⁷⁹ | se desvanece |
  | Xavier | 0.5 | ≈ 2.3·10⁻¹⁵ | se desvanece (derivada para activaciones lineales, no para ReLU) |
  | He | 1 | ≈ 2.3 (empieza en 2.0) | **estable** |

  Hacia atrás pasa lo mismo: con N(0, 1) la varianza del gradiente en la capa 1 es ≈ 4.3·10¹¹⁷.
- [ ] **Ortogonal (`init.orthogonal`):** todos los valores singulares iguales a la ganancia. Se usa para W_hh en las recurrentes.

### 2.2 RNN y BPTT (Sec. 3.7.2, Ec. 25–26)

- [ ] **BPTT** es la retropropagación sobre la red desplegada en el tiempo: los gradientes de W_xh, W_hh y b se **suman** sobre todos los pasos t.
- [ ] **Ec. 26:** ‖∂h_t/∂h_k‖ ≤ (γ‖W_hh‖)^(t−k). Es un producto de Jacobianos, así que el gradiente explota o se desvanece de forma geométrica con la distancia t − k.
- [ ] **El recorte del gradiente** (`clip_grad_norm`) arregla la explosión, no el desvanecimiento. Úsalo con la figura de Aarón que compara la RNN con y sin recorte (`exp_char_rnn_recorte.png`). Si Aarón te avisa de que el recorte no llegó a actuar (las dos curvas iguales), dilo así en la exposición: con Adam el paso ya está normalizado y en esa corrida el gradiente no explotó; la Ec. 26 dice cuándo *puede* explotar, no que explote siempre.

### 2.3 LSTM (Ec. 27) y el bug que encontró el gradient checking

- [ ] **Compuertas:** f, i, o con sigmoide; g con tanh; c_t = f ⊙ c_{t−1} + i ⊙ g; h_t = o ⊙ tanh(c_t).
- [ ] **Camino aditivo:** ∂c_t/∂c_{t−1} = f. Si f ≈ 1, el gradiente pasa casi intacto y no se desvanece como en la RNN. Por eso el sesgo de olvido se inicializa en **1** (`forget_bias=1.0` en `nn/recurrent.py`).
- [ ] **El bug (bitácora, caso 1):** en el backward estaba `di = dc*i` y `dg = dc*g`. Lo correcto es ∂c/∂i = **g** y ∂c/∂g = **i**.
  - El gradient checking dio un error relativo ≈ 1.9 incluso con T = 1.
  - Se aisló con una sola unidad: la compuerta `o` coincidía con el gradiente numérico y las compuertas `i` y `g` no.
  - Corrección: `di, dg = dc*g, dc*i`.
  - **La lección:** con el bug la red igual entrenaba. Sin el gradcheck no se habría notado.

### 2.4 Regularización (Sec. 3.6, Ec. 21–22, Prop. 2)

- [ ] **L2 = MAP con prior gaussiano** (Prop. 2); L1 = prior de Laplace (empuja pesos a 0).
- [ ] **Dropout invertido (Ec. 21):** se divide entre p_keep al entrenar, así que 𝔼[ã] = a y en eval es la identidad.
- [ ] **Label smoothing:** la Prop. 1 sigue valiendo, con gradiente ŷ − ỹ.
- [ ] **Parada temprana:** guarda el mejor modelo en validación y para tras P épocas sin mejorar.
- [ ] **Aumento de datos:** recorte aleatorio y volteo (`random_crop_flip`).
- [ ] **Tus números** (MNIST con solo N = 2000 ejemplos y 60 épocas, para forzar sobreajuste; `results/exp_regularizacion.json`):

  | Técnica | Exactitud de test | Brecha train − test |
  |---|---:|---:|
  | Sin regularización | 93.05 % | 6.95 % |
  | L2 (λ = 1e-3) | 93.16 % | 6.84 % |
  | L1 (λ = 1e-5) | 94.05 % | 5.95 % |
  | Dropout (p = 0.5) | 93.82 % | 6.18 % |
  | Label smoothing (α = 0.1) | 94.76 % | 5.24 % |
  | Parada temprana (P = 5) | 93.05 % | 6.95 % (paró en la época 18 de 60) |
  | AdamW (λ = 5e-2) | 93.13 % | 6.87 % |
  | BatchNorm | 91.82 % | 7.98 % |
  | Aumento de datos | 96.01 % | 3.64 % |
  | **Dropout + L2 + aumento** | **96.35 %** | **2.05 %** |

  Lectura: con pocos datos, lo que más ayuda es el **aumento de datos**, y la combinación reduce la brecha a menos de un tercio. Con 2000 ejemplos, BatchNorm por sí solo no regulariza.

## 3. Guion del bloque 2 (5 minutos)

Diapositivas: 6, de estilo ejecutivo (el archivo `.pptx` no se versiona; se le pasa a Amir). El guion completo de cada una está en las **notas del orador**.

| Tiempo | Diapositiva | Qué dices | Apoyo |
|---|---|---|---|
| 5:00–5:20 | 1. Portada | Las tres ideas de la sección | — |
| 5:20–6:25 | 2. La varianza debe conservarse | Teorema 2: Ec. 15 (adelante) y Ec. 16 (atrás); por qué 𝔼[a²] y no Var[a] | — |
| 6:25–7:15 | 3. Tres esquemas, una condición | Factor = 1 → LeCun (1/n_in), He (2/n_in), Xavier (2/(n_in+n_out)); versión uniforme; W_hh ortogonal | Tabla 5 |
| 7:15–8:05 | 4. Solo sobrevive χ = 1 | Ec. 17: N(0, 1) explota a 10¹²⁰, Xavier se apaga con ReLU, He se mantiene estable | `fig3_varianza_profundidad.png` |
| 8:05–9:10 | 5. La RNN multiplica, la LSTM suma | Ec. 26 vs Ec. 27: a 59 pasos 10⁻²⁰ (RNN, ‖W_hh‖ = 0.5) frente al 4 % (LSTM, b_f = 1); el bug de la LSTM que encontró el gradient checking | `exp_bptt_gradiente.png`, `docs/BITACORA_DEPURACION.md` caso 1 |
| 9:10–10:00 | 6. Regularizar es cerrar la brecha | Brechas; aumento + dropout + L2: de 6.95 a 2.05 puntos; paso a Aarón | `exp_regularizacion.json` |

- [x] Diapositivas armadas. Pásaselas a Amir para que las una al archivo común.
- [x] Experimento nuevo para la diapositiva 5: `experiments/exp_bptt_gradiente.py` (sin datos; mide con el backward del framework cuánta señal del gradiente llega a cada paso).
- [ ] Cronométrate: 5 minutos exactos. Si te pasas, recorta la parte de la RNN (Aarón también habla de recorte).

## 4. Preguntas probables que respondes tú

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué Xavier se desvanece con ReLU? ¿Qué es χ? | χ = n·Var[W]·c_σ. Xavier asume c_σ = 1 (activación lineal), pero ReLU tiene c_σ = ½, así que χ = ½ y la varianza cae como 2^(−L). He duplica la varianza para compensar. |
| ¿Por qué 𝔼[a²] y no Var[a]? | La salida de ReLU tiene media positiva; lo que se propaga es el segundo momento (Lema 1). |
| ¿Por qué la LSTM no sufre desvanecimiento como la RNN? | ∂c_t/∂c_{t−1} = f (suma, no producto con W_hh). Con f ≈ 1 el gradiente pasa casi intacto; por eso el sesgo de olvido empieza en 1. |
| ¿Cómo encontraron el bug de la LSTM? | Con el gradient checking: error ≈ 1.9 con T = 1; con una sola unidad, `o` coincidía e `i`/`g` no, así que estaban intercambiadas. |
| ¿Por qué el dropout divide entre p? | Para que 𝔼[ã] = a y en evaluación no haya que reescalar (dropout invertido). |
| ¿Por qué BatchNorm empeoró? | Con N = 2000 y lotes de 64, la media y la varianza del lote son ruidosas; BatchNorm sirve sobre todo para estabilizar y acelerar el entrenamiento, no como regularizador principal. |
| ¿Por qué la parada temprana dio lo mismo que sin regularizar? | La exactitud de validación se estanca en ~92.5 % desde la época 13, así que entrenar más no ayudaba. La parada temprana llegó a la misma exactitud de test con 18 épocas en vez de 60 (~70 % menos cómputo) y restauró el modelo de la época 13. |

## 5. Informe

Como los demás, **escribes tu propia sección** (Fase 4 del avance) y se la pasas a Amir, que la integra al documento común.

- [x] **Tu sección** y el resumen, la introducción y las conclusiones: redactados; se entregan a Amir para el documento común.
- **Lo que se pedía en la sección (borrador el sábado 5 por la mañana):** inicialización, RNN/LSTM y regularización. El material ya está en el repo: el punto 2 de este archivo, `docs/BITACORA_DEPURACION.md` (caso 1), `results/exp_varianza.json`, `results/exp_regularizacion.json` y las figuras `fig3_varianza_profundidad.png`, `exp_regularizacion.png` y `exp_char_rnn_recorte.png`.
- [x] **Introducción, resumen y conclusiones del informe** (nadie más los tiene asignados). Resumen e introducción: objetivo del proyecto, qué se implementó y los hitos H1, H2 y H3. Conclusiones: qué predicciones de la teoría se confirmaron (varianza, optimizadores, regularización) y qué no. Las cifras las tomas de `results/RESULTADOS_FINALES.md` (Jarem) y de las secciones de los demás; las limitaciones las escribe Jarem. Entrégaselos a Amir el sábado 5 por la noche.
- [x] Revisa que todas las cifras que escribas salgan de `results/`.

## 6. Cómo subir tu trabajo

```powershell
git pull
git add results Tarea-Alvaro.md
git commit -m "Alvaro: experimentos de varianza y regularizacion; bloque 2"
git push
```

No subas la carpeta `data/`. Si `git push` falla, haz `git pull` y vuelve a hacer `git push`. Si algo da error, copia el mensaje completo en el grupo antes de tocar el código: cualquier cambio en `dlcero/` debe seguir dando `110 passed`.

## Calendario

| Día | Qué |
|---|---|
| Vie 4 | Entorno; volver a correr varianza y regularización; repasar el punto 2 |
| Sáb 5 | Borrador de tu sección (mañana); introducción, resumen y conclusiones (noche); 4 diapositivas del bloque 2 |
| Dom 6 | Pasar las diapositivas a Amir; ensayo general cronometrado |
| Lun 7 | Entrega y exposición |
