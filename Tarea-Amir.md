# Tarea de Amir Canto: núcleo, verificación e integración del informe

**Entrega:** lunes 7 de diciembre. **Ensayo general:** domingo 6 (lo coordinas tú).
**Tu frente (Tabla 7 del avance):** núcleo e integración.
**Tu código:** `dlcero/core.py`, `dlcero/nn/linear.py`, `dlcero/nn/container.py`, `dlcero/nn/activation.py`, `dlcero/losses.py`, `dlcero/train.py`, `dlcero/utils/gradcheck.py` y los cargadores de MNIST / Fashion-MNIST / Shakespeare de `dlcero/data.py` (Tabla 7). La parte de CIFAR-10 y el aumento de datos de `data.py` los explica Jarem.
**Tu bloque en la exposición:** 0:00–5:00 (motivación, diseño, gradient checking, H1 y H2). Además moderas las preguntas.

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

## 2. Experimentos

- [x] Vuelve a correr H2 y H1 (06/12: H2 25/25 PASS; H1 = 98.39 %, no 98.45 %: la corrida no es reproducible bit a bit):
  ```powershell
  python experiments/reporte_gradcheck.py          # debe decir: 25/25 módulos PASS
  python experiments/exp_mnist_mlp.py --download   # H1: ~98.4 %, unos minutos
  ```
  Si tu exactitud de H1 difiere un poco de 98.45 %, usa **la tuya**.

## 3. Lo que tienes que poder explicar sin mirar el código (tu bloque es el más preguntado)

- [ ] **`backward` = producto vector–Jacobiano (Ec. 5):** cada módulo guarda en caché lo que necesita en `forward`; `Sequential` recorre las capas en orden inverso; los gradientes de los parámetros se acumulan con `+=` (fan-out).
- [ ] **Capa densa (Ec. 12–13), con la convención fila = ejemplo:** dW = Δᵀ A, db = suma de Δ, dA = Δ W.
- [ ] **Softmax + entropía cruzada fusionadas (Prop. 1):** el gradiente es `softmax(z) − y`, y se centran los logits para que no haya cancelación (con logits [1e16, 1e16] la pérdida daba 0 en vez de ln 2; bitácora, caso 7).
- [ ] **Gradient checking (Ec. 14)**, en `dlcero/utils/gradcheck.py`:
  - por qué diferencias centradas, en float64 y con h = 1e-5;
  - los tres estados **PASS / FAIL / INCONCLUSIVE** y por qué hacen falta: con f(x) = x + 1e12, un backward nulo pasaba si las diferencias bajo el redondeo se contaban como exactas (bitácora, casos 12–13);
  - la columna "margen" de `results/gradcheck.md` (menor que 1 = aprueba);
  - los **controles negativos** (`BuggyTanh`, `BuggyLinear` en `tests/test_components.py`): prueban que el gradcheck sí detecta errores de hasta 0.1 %.
- [ ] **El error de la LSTM** (bitácora, caso 1). Lo cuenta Álvaro, pero tú moderas y debes conocerlo.

Preguntas probables que respondes tú:
- ¿Cómo saben que el backward es correcto? ¿Por qué diferencias centradas y float64?
- ¿Qué pasa si el gradiente es tan pequeño que no se puede medir?
- ¿Por qué fusionar softmax y entropía cruzada?

## 4. Integrar el informe (sábado 5 y domingo 6: tu tarea principal)

- [ ] **Tu sección:** diseño del framework, retropropagación y verificación (H1 y H2).
- [ ] Junta las secciones de Jarem (CNN y resultados), Aarón (optimizadores, atención y Shakespeare) y Álvaro (inicialización, RNN/LSTM y regularización). **Cada uno escribe la suya**; tú solo las integras y unificas el formato.
- [ ] Integra también el **resumen, la introducción y las conclusiones**, que escribe Álvaro (te los pasa el sábado 5 por la noche).
- [ ] **Anexo de verificación:** la tabla H2 (`results/gradcheck.md`) y la bitácora de depuración.
- [ ] Comprueba que **todas las cifras** del informe salen de `results/` (sobre todo de `results/RESULTADOS_FINALES.md`, que arma Jarem).
- [ ] **Weights & Biases:** la Sec. 3.8 del avance dice que los experimentos se registran en W&B. Si nadie llega a correr con `--wandb` (solo lo aceptan `exp_mnist_mlp.py` y `exp_cnn.py`), el informe **no** debe decir que se usó: di que cada corrida guarda su historial completo en `results/*.json` (`HistoryLogger`) y que `WandbLogger` está implementado y se activa con `--wandb`.
- [ ] **Cronograma:** el avance fijaba H3 (resultados congelados) el 29 de noviembre; se congelaron el 4 de diciembre. Dilo en el informe, con una línea sobre la causa.
- [ ] Une las diapositivas de los 4 bloques en un solo archivo con el mismo formato.
- [ ] Coordina el **ensayo general del domingo**, cronometrado: 20 min de exposición + 5 de preguntas. El orden: Amir (0–5), Álvaro (5–10), Aarón (10–15), Jarem (15–20).

## 5. Cómo subir tu trabajo

```powershell
git pull
git add results Tarea-Amir.md
git commit -m "Amir: H1/H2 y avance del informe"
git push
```

No subas la carpeta `data/`. Si `git push` falla, haz `git pull` y vuelve a hacer `git push`. Si algo da error, copia el mensaje completo en el grupo antes de tocar el código: cualquier cambio en `dlcero/` debe seguir dando `110 passed`.

## Calendario

| Día | Qué |
|---|---|
| Jue 3 | Entorno; H1 y H2; estudiar el núcleo y el gradcheck |
| Vie 4 | Si no lo hiciste el jueves, **H1 primero** y haz push del JSON hoy (Jarem lo necesita para la tabla); esqueleto del informe (resultados congelados) |
| Sáb 5 | Tu sección; integrar las de Jarem, Aarón y Álvaro, y el resumen, la introducción y las conclusiones |
| Dom 6 | Unir las diapositivas; ensayo general |
| Lun 7 | Entrega |
