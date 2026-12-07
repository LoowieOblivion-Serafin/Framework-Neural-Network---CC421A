# Tarea de Ángel Aarón Flores: optimizadores, atención y modelos de lenguaje

**Entrega:** lunes 7 de diciembre. **Ensayo general:** domingo 6.
**Tu frente (Tabla 7 del avance):** optimizadores y atención.
**Tu código:** `dlcero/optim.py`, `dlcero/nn/attention.py`. También corres todos los modelos de lenguaje de `experiments/exp_char_lm.py` (RNN, LSTM y Transformer).
**Tu bloque en la exposición:** 10:00–15:00 (optimizadores, atención, Transformer).

Marca cada casilla (`[x]`) cuando la termines y haz commit.

---

## 1. Preparar el entorno (hoy)

```powershell
git clone https://github.com/LoowieOblivion-Serafin/Framework-Neural-Network---CC421A.git
cd Framework-Neural-Network---CC421A
pip install -r requirements.txt
python -m pytest -q tests                 # debe decir: 110 passed
```

- [x] `110 passed` en tu PC (06/12, con `uv run pytest -q tests`).
- Ejecuta todo desde la raíz del repo. Los datasets se descargan en `./data/`, que **no se sube** (está en `.gitignore`).

## 2. Experimentos

- [x] Vuelve a correr los de optimizadores para que las cifras sean tuyas:
  ```powershell
  python experiments/exp_optim_cuadratica.py
  python experiments/exp_optimizadores_mnist.py --download
  ```
- [x] **Tiny Shakespeare** (≈ 1 MB; la primera corrida lo descarga):
  ```powershell
  python experiments/exp_char_lm.py --model transformer --download
  python experiments/exp_char_lm.py --model lstm
  python experiments/exp_char_lm.py --model rnn
  ```
- [x] **RNN sin recorte del gradiente** y la figura comparativa (la usa también Álvaro en su bloque). Ya no hay que renombrar nada: la corrida sin recorte se guarda como `exp_char_rnn_noclip.*` y no pisa la normal.
  ```powershell
  python experiments/exp_char_lm.py --model rnn --clip 0    # -> results/exp_char_rnn_noclip.json
  python experiments/comparar_recorte.py                    # -> results/figures/exp_char_rnn_recorte.png
  ```
  `comparar_recorte.py` imprime cuántas iteraciones superaron |g| > 1, es decir, en cuántas actuó el recorte. **Si dice que el recorte no actuó**, las dos corridas son iguales y la figura no muestra nada: avísale a Álvaro el mismo día. Con AdamW y warmup el paso ya está amortiguado, así que puede pasar. En ese caso prueben subir `--lr` (por ejemplo `--lr 1e-2`) **en las dos corridas** o cuenten en la exposición que con Adam la explosión no apareció.
- [x] Pásale a Álvaro `results/figures/exp_char_rnn_recorte.png` (o dile que haga `git pull`) antes del sábado. (La figura está en el repo; al final Álvaro usó `exp_bptt_gradiente.png` y el recorte se muestra en el bloque 3.)
- [x] **Importante:** los `results/exp_char_*.json` que hay ahora en el repo son pruebas con un texto de respaldo, no con Shakespeare. Después de cada corrida abre el JSON y comprueba que el campo `"corpus"` **ya no dice "respaldo"**.
- [x] Si tarda demasiado, baja `--iters` (por defecto 600), pero usa **el mismo valor en los tres modelos** para que la comparación sea justa.
- [x] Haz `git push` de los JSON de Shakespeare **hoy** (commit `27af405`): Jarem arma la tabla final con `final_val_loss` de cada JSON (también el de `exp_char_rnn_noclip.json`), y solo puede usar cifras que estén en `results/`.

## 3. Lo que tienes que poder explicar sin mirar el código

- [ ] **Fig. 4 (cuadrática con κ = 25):** por qué Momentum es el más rápido y por qué RMSProp oscila sin planificador y converge con coseno.
- [ ] **Adam con L2 acoplada (94.7 %) contra AdamW (97.7 %)** con el mismo λ en MNIST: en qué se diferencian (Ec. 18–19, Sec. 3.6). Mira el test que compara AdamW con Adam + L2 en `tests/test_components.py`.
- [ ] **Corrección de sesgo de Adam:** el primer paso vale η·sign(g).
- [ ] **Planificadores:** StepLR, coseno y warmup + coseno.
- [ ] **Atención (Ec. 28–29):** por qué se escala por √d_k, cómo funciona la máscara causal y **por qué ∂L/∂b_K ≡ 0**: la softmax es invariante a sumar una constante por fila. En la tabla H2 (`results/gradcheck.md`) ese tensor sale "inconcluso" y se verifica aparte.
- [ ] **Transformer pre-LN:** LayerNorm antes de cada subcapa, más la conexión residual. (`LayerNorm` está en `dlcero/nn/norm.py`, que es de Jarem, y `Residual` en `nn/container.py`, de Amir; tú explicas cómo se combinan en `TransformerBlock`.)
- [ ] **Recorte del gradiente** (`clip_grad_norm` en `optim.py`, tu código): compara la RNN con y sin `--clip` con `exp_char_rnn_recorte.png` (explosión del gradiente, Ec. 26).

Preguntas probables que respondes tú:
- ¿Por qué un gradiente relativo grande en `b_K` no es un error?
- ¿Qué diferencia hay entre L2 y weight decay en Adam?
- ¿Por qué se divide entre √d_k?

## 4. Informe y exposición

- [x] **Tu sección del informe (sábado 5):** (`docs/INFORME_SECCION_AARON.md`, integrada en `entrega_final/informe/`) optimizadores, planificadores, atención y Transformer, más la comparación RNN / LSTM / Transformer en Shakespeare.
- [x] **Tus diapositivas (domingo 6):** (`entrega_final/diapositivas/`) bloque 3, con `fig4_optimizadores_cuadratica.png`, `exp_optimizadores_mnist.png` y las nuevas `exp_char_*.png`. La figura del recorte la muestra Álvaro en el bloque 2; tú solo la mencionas, para no repetir.
- [ ] Ensayo general del domingo, cronometrado.

## 5. Cómo subir tu trabajo

```powershell
git pull
git add results Tarea-Aaron.md
git commit -m "Aaron: optimizadores y modelos de lenguaje en tiny Shakespeare"
git push
```

No subas la carpeta `data/`. Si `git push` falla, haz `git pull` y vuelve a hacer `git push`. Si algo da error, copia el mensaje completo en el grupo antes de tocar el código: cualquier cambio en `dlcero/` debe seguir dando `110 passed`.

## Calendario

| Día | Qué |
|---|---|
| Jue 3 | Entorno; Shakespeare con los 4 modelos (Transformer, LSTM, RNN, RNN sin recorte) |
| Vie 4 | Si no lo hiciste el jueves, **empieza por Shakespeare**: Jarem y Álvaro dependen de esas corridas. Figura del recorte; push de los JSON; optimizadores (resultados congelados) |
| Sáb 5 | Tu sección del informe |
| Dom 6 | Diapositivas del bloque 3 y ensayo general |
| Lun 7 | Entrega |
