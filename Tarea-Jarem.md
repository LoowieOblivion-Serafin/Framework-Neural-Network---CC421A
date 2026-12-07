# Tarea de Jarem Villalobos: convolución, resultados finales y demo

**Entrega:** lunes 7 de diciembre. **Ensayo general:** domingo 6.
**Tu frente (Tabla 7 del avance):** convolución y rendimiento.
**Tu código:** `dlcero/functional.py` (im2col/col2im), `dlcero/nn/conv.py`, `dlcero/nn/norm.py` (BatchNorm; `LayerNorm` también vive ahí y la explica Aarón), y en `dlcero/data.py` el cargador de CIFAR-10 y el aumento de datos `random_crop_flip`. Los demás cargadores son de Amir (Tabla 7).
**Tu bloque en la exposición:** 15:00–20:00 (convoluciones, tabla de resultados, cierre y demo en vivo).

Marca cada casilla (`[x]`) cuando la termines y haz commit.

---

## 1. Preparar el entorno (hoy)

```powershell
git clone https://github.com/LoowieOblivion-Serafin/Framework-Neural-Network---CC421A.git
cd Framework-Neural-Network---CC421A
pip install -r requirements.txt
python -m pytest -q tests                 # debe decir: 110 passed
```

- [x] `110 passed` en tu PC.
- Ejecuta todo desde la raíz del repo. Los datasets se descargan en `./data/`, que **no se sube** (está en `.gitignore`).

## 2. Experimentos (empieza por CIFAR-10: es el que más tarda)

- [x] **CIFAR-10.** Lánzalo primero, en una terminal aparte; en NumPy puro tarda varios minutos por época:
  ```powershell
  python experiments/exp_cnn.py --dataset cifar10 --epochs 10 --n-train 20000 --download
  ```
  Si tu PC va muy lento, usa `--epochs 5` y anótalo en el informe como escala reducida.
- [x] **MNIST** con 3 épocas (la corrida actual es de 2):
  ```powershell
  python experiments/exp_cnn.py --dataset mnist --epochs 3 --download
  ```
- [x] **Fashion-MNIST:**
  ```powershell
  python experiments/exp_cnn.py --dataset fashion --epochs 5 --download
  ```
- [x] (Opcional, como comparación) MLP en Fashion-MNIST: `python experiments/exp_mnist_mlp.py --dataset fashion --download`
- [x] Comprueba que cada corrida dejó su `results/exp_cnn_<dataset>.json`. El tiempo de cada época ya queda guardado en el JSON (`history[i]["time_s"]`): tómalo de ahí, no lo anotes a mano.
- [ ] (Opcional) Si quieres capturas de Weights & Biases para el informe, corre MNIST con `--wandb` (antes: `pip install wandb` y `wandb login`). Si nadie lo hace, Amir quita del informe la afirmación de que se usó W&B. **06/12: no se usó; confirmado a Amir (ver `docs/INFORME_SECCION_JAREM.md`, notas para el integrador).**
- Cada corrida también guarda el modelo entrenado en `results/<dataset>_cnn.npz` (≈ 1 MB). Se sube con `git add results`; está bien así.

## 3. Tabla final de resultados (el viernes 4, porque la usa todo el equipo)

- [x] Crea `results/RESULTADOS_FINALES.md` con estas columnas: conjunto de datos | modelo | épocas / ejemplos | exactitud de test (pérdida de validación en Shakespeare) | archivo JSON de origen. Filas:
  - MNIST, MLP (H1): `results/h1_mnist_mlp.json`, que vuelve a correr Amir.
  - MNIST, Fashion-MNIST y CIFAR-10 con CNN: tus corridas.
  - Shakespeare con RNN, LSTM y Transformer, más la RNN sin recorte: `final_val_loss` de `results/exp_char_rnn.json`, `exp_char_lstm.json`, `exp_char_transformer.json` y `exp_char_rnn_noclip.json`, que sube Aarón. Haz `git pull` y comprueba que el campo `"corpus"` dice "tiny Shakespeare" y no "respaldo".
- [x] **Cada cifra sale de un JSON de `results/`.** No copies números de otro lado. Si a la hora de cerrar la tabla falta el JSON de alguien, deja la fila como "pendiente" y súbela igual: no bloquees al resto.
- [x] Añade las limitaciones: velocidad de NumPy puro (segundos por época de CIFAR, de `time_s`), escala reducida en CIFAR, sin GPU. Álvaro las usa para las conclusiones.

## 4. Lo que tienes que poder explicar sin mirar el código

- [ ] **im2col/col2im (Ec. 23–24):** cómo la convolución se vuelve un producto de matrices, por qué col2im es el *adjunto* de im2col y por qué suma en las ventanas que se solapan. Lee `test_conv2d_matches_naive_loop` en `tests/test_gradcheck.py`.
- [ ] **BatchNorm (Ec. 22):** diferencia entre train y eval, `running_mean`/`running_var`, por qué regulariza y por qué da error con un solo ejemplo en entrenamiento (`docs/BITACORA_DEPURACION.md`, caso 8).
- [ ] **CIFAR-10:** la validación se separa *antes* de calcular la media y la desviación de normalización, para que no haya fuga de datos (bitácora, caso 18).
- [ ] MaxPool: el gradiente solo pasa por la posición del máximo.

Preguntas probables que respondes tú:
- ¿Qué hace col2im y por qué es el adjunto de im2col?
- ¿BatchNorm en train vs eval? ¿Por qué regulariza?
- ¿Por qué tan lento comparado con PyTorch?

## 5. Informe y exposición

- [x] **Tu sección del informe (sábado 5):** CNN, normalización y resultados finales por conjunto de datos, con la tabla del punto 3. (Borrador del 06/12 en `docs/INFORME_SECCION_JAREM.md`.)
- [ ] **Tus diapositivas (domingo 6):** bloque 4, más la **demo en vivo**: `python -m pytest -q tests`, que corre los 110 tests en unos 2 s. Pruébala antes en la PC con la que se va a exponer.
- [ ] Ensayo general del domingo, cronometrado.

## 6. Cómo subir tu trabajo

```powershell
git pull
git add results Tarea-Jarem.md
git commit -m "Jarem: CNN en MNIST, Fashion y CIFAR-10; tabla de resultados"
git push
```

No subas la carpeta `data/`. Si `git push` falla, haz `git pull` y vuelve a hacer `git push`. Si algo da error, copia el mensaje completo en el grupo antes de tocar el código: cualquier cambio en `dlcero/` debe seguir dando `110 passed`.

## Calendario

| Día | Qué |
|---|---|
| Jue 3 | Entorno; **lanzar CIFAR-10**; MNIST y Fashion |
| Vie 4 | Si no lanzaste CIFAR el jueves, **lánzalo ya** (es lo que más tarda de todo el proyecto); MNIST y Fashion en paralelo; `results/RESULTADOS_FINALES.md` (resultados congelados) |
| Sáb 5 | Tu sección del informe |
| Dom 6 | Diapositivas del bloque 4, demo y ensayo general |
| Lun 7 | Entrega |
