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

- [ ] `110 passed` en tu PC.
- Ejecuta todo desde la raíz del repo. Los datasets se descargan en `./data/`, que **no se sube** (está en `.gitignore`).

## 2. Experimentos

- [ ] Vuelve a correr los de optimizadores para que las cifras sean tuyas:
  ```powershell
  python experiments/exp_optim_cuadratica.py
  python experiments/exp_optimizadores_mnist.py --download
  ```
- [ ] **Tiny Shakespeare** (≈ 1 MB; la primera corrida lo descarga):
  ```powershell
  python experiments/exp_char_lm.py --model transformer --download
  python experiments/exp_char_lm.py --model lstm
  python experiments/exp_char_lm.py --model rnn
  ```
- [ ] **RNN sin recorte del gradiente.** Antes de lanzarla, renombra `results/exp_char_rnn.json` a `results/exp_char_rnn_clip1.json` (y `results/figures/exp_char_rnn.png` a `exp_char_rnn_clip1.png`), porque esta corrida los sobrescribe:
  ```powershell
  python experiments/exp_char_lm.py --model rnn --clip 0
  ```
- [ ] **Importante:** los `results/exp_char_*.json` que hay ahora en el repo son pruebas con un texto de respaldo, no con Shakespeare. Después de cada corrida abre el JSON y comprueba que el campo `"corpus"` **ya no dice "respaldo"**.
- [ ] Si tarda demasiado, baja `--iters` (por defecto 600), pero usa **el mismo valor en los tres modelos** para que la comparación sea justa.
- [ ] Pásale a Jarem la pérdida de validación final de cada modelo (`final_val_loss` en cada JSON) para la tabla de resultados.

## 3. Lo que tienes que poder explicar sin mirar el código

- [ ] **Fig. 4 (cuadrática con κ = 25):** por qué Momentum es el más rápido y por qué RMSProp oscila sin planificador y converge con coseno.
- [ ] **Adam con L2 acoplada (94.7 %) contra AdamW (97.8 %)** con el mismo λ en MNIST: en qué se diferencian (Ec. 18–19, Sec. 3.6). Mira el test que compara AdamW con Adam + L2 en `tests/test_components.py`.
- [ ] **Corrección de sesgo de Adam:** el primer paso vale η·sign(g).
- [ ] **Planificadores:** StepLR, coseno y warmup + coseno.
- [ ] **Atención (Ec. 28–29):** por qué se escala por √d_k, cómo funciona la máscara causal y **por qué ∂L/∂b_K ≡ 0**: la softmax es invariante a sumar una constante por fila. En la tabla H2 (`results/gradcheck.md`) ese tensor sale "inconcluso" y se verifica aparte.
- [ ] **Transformer pre-LN:** LayerNorm antes de cada subcapa, más la conexión residual.
- [ ] **Recorte del gradiente:** compara la RNN con y sin `--clip` (explosión del gradiente, Ec. 26).

Preguntas probables que respondes tú:
- ¿Por qué un gradiente relativo grande en `b_K` no es un error?
- ¿Qué diferencia hay entre L2 y weight decay en Adam?
- ¿Por qué se divide entre √d_k?

## 4. Informe y exposición

- [ ] **Tu sección del informe (sábado 5):** optimizadores, planificadores, atención y Transformer, más la comparación RNN / LSTM / Transformer en Shakespeare.
- [ ] **Tus diapositivas (domingo 6):** bloque 3, con `fig4_optimizadores_cuadratica.png`, `exp_optimizadores_mnist.png` y las nuevas `exp_char_*.png`.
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
| Vie 4 | Optimizadores; pasar los resultados a Jarem (resultados congelados) |
| Sáb 5 | Tu sección del informe |
| Dom 6 | Diapositivas del bloque 3 y ensayo general |
| Lun 7 | Entrega |
