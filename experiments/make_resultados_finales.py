"""Genera results/RESULTADOS_FINALES.md a partir de los JSON de results/.

Cada cifra sale de un JSON; nada se copia a mano. Una fila queda como "pendiente" si falta su
JSON o, en Shakespeare, si el corpus no es tiny Shakespeare (corrida con el corpus de respaldo).
Se puede volver a ejecutar despues de `git pull` cuando lleguen los JSON de los demas.

Uso:
    python experiments/make_resultados_finales.py
"""
import json
import os

from _common import RESULTS, ROOT

PEND = "pendiente"


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{100 * x:.2f} %"


def n_ejemplos(cfg, total):
    n = cfg.get("n_train") or 0
    return f"{n:,}" if n else f"todo ({total:,})"


# (conjunto, modelo, JSON, total de entrenamiento tras separar validacion)
CLASIF = [
    ("MNIST", "MLP (H1)", "h1_mnist_mlp.json", 55000),
    ("MNIST", "CNN", "exp_cnn_mnist.json", 55000),
    ("Fashion-MNIST", "CNN", "exp_cnn_fashion.json", 55000),
    ("CIFAR-10", "CNN", "exp_cnn_cifar10.json", 45000),
]
OPCIONAL = [("Fashion-MNIST", "MLP (comparacion)", "h1_fashion_mlp.json", 55000)]

SHAKES = [
    ("Shakespeare", "RNN", "exp_char_rnn.json"),
    ("Shakespeare", "LSTM", "exp_char_lstm.json"),
    ("Shakespeare", "Transformer", "exp_char_transformer.json"),
    ("Shakespeare", "RNN sin recorte", "exp_char_rnn_noclip.json"),
]


def fila_clasif(ds, modelo, fname, total):
    d = load(fname)
    if d is None:
        return f"| {ds} | {modelo} | {PEND} | {PEND} | `results/{fname}` (falta) |"
    cfg = d["config"]
    return (f"| {ds} | {modelo} | {cfg['epochs']} / {n_ejemplos(cfg, total)} | "
            f"{pct(d['test_acc'])} | `results/{fname}` |")


def fila_shakes(ds, modelo, fname):
    d = load(fname)
    if d is None:
        return f"| {ds} | {modelo} | {PEND} | {PEND} | `results/{fname}` (falta) |"
    if "tiny Shakespeare" not in d.get("corpus", ""):
        return (f"| {ds} | {modelo} | {PEND} | {PEND} | `results/{fname}` "
                f"(corpus: \"{d.get('corpus', '?')}\", no es tiny Shakespeare) |")
    cfg = d["config"]
    return (f"| {ds} | {modelo} | {cfg['iters']} iter. (lote {cfg['batch']}) | "
            f"{d['final_val_loss']:.4f} (perdida de val.) | `results/{fname}` |")


def maquinas():
    """CPU donde se midieron los tiempos (campo `maquina` del JSON; las corridas antiguas no lo tienen)."""
    cpus = {}
    for ds in ("mnist", "fashion", "cifar10"):
        d = load(f"exp_cnn_{ds}.json")
        if d is not None:
            cpus.setdefault(d.get("maquina", {}).get("cpu", "no registrado"), []).append(ds)
    return cpus


def tiempos():
    out = []
    for ds, nombre in [("mnist", "MNIST"), ("fashion", "Fashion-MNIST"), ("cifar10", "CIFAR-10")]:
        d = load(f"exp_cnn_{ds}.json")
        if d is None or not d.get("history"):
            out.append(f"- {nombre}: {PEND}")
            continue
        t = [h["time_s"] for h in d["history"]]
        n = d["config"].get("n_train") or 0
        esc = f", {n:,} ejemplos de entrenamiento" if n else ""
        out.append(f"- {nombre}: {sum(t) / len(t):.1f} s por epoca en promedio "
                   f"(min {min(t):.1f}, max {max(t):.1f}; {len(t)} epocas{esc}) "
                   f"[`exp_cnn_{ds}.json`, campo `history[i][\"time_s\"]`]")
    return out


def main():
    L = ["# Resultados finales", "",
         "Generado por `experiments/make_resultados_finales.py`. Cada cifra sale del JSON indicado en "
         "la ultima columna; una fila \"pendiente\" significa que ese JSON falta o no es valido todavia.", "",
         "## Clasificacion de imagenes (exactitud de test)", "",
         "| Conjunto de datos | Modelo | Epocas / ejemplos | Exactitud de test | JSON de origen |",
         "|---|---|---|---|---|"]
    L += [fila_clasif(*r) for r in CLASIF]
    if any(load(r[2]) is not None for r in OPCIONAL):
        L += [fila_clasif(*r) for r in OPCIONAL]
    L += ["", "## Modelado de lenguaje por caracter (tiny Shakespeare)", "",
          "| Conjunto de datos | Modelo | Iteraciones | Perdida de validacion final | JSON de origen |",
          "|---|---|---|---|---|"]
    L += [fila_shakes(*r) for r in SHAKES]
    cpus = maquinas()
    donde = "; ".join(f"{cpu} ({', '.join(ds)})" for cpu, ds in cpus.items()) or PEND
    L += ["", "**Constantes del generador (no son campos del JSON):** el total de ejemplos de "
          "entrenamiento tras separar 5,000 de validacion (55,000 en MNIST y Fashion-MNIST, 45,000 en "
          "CIFAR-10) y la semilla 0, que `exp_cnn.py` y `exp_mnist_mlp.py` fijan en el codigo. En la CNN "
          "la validacion usa solo los primeros 2,000 de esos 5,000 ejemplos (`exp_cnn.py`).", ""]
    L += ["## Limitaciones", "",
          f"- **Velocidad (NumPy puro, solo CPU; campo `maquina.cpu` del JSON: {donde}):** los tiempos "
          "dependen de la maquina y no son comparables con corridas hechas en otra computadora."]
    L += ["  " + t for t in tiempos()]
    L += ["- **Escala reducida en CIFAR-10:** se entrena con un subconjunto (campo `n_train` del JSON) y "
          "pocas epocas; la exactitud no es comparable con la de modelos entrenados con todo el conjunto.",
          "- **Sin GPU:** toda la convolucion pasa por `im2col` y un producto de matrices en CPU; "
          "no hay nucleos fusionados ni paralelismo de GPU como en PyTorch.",
          "- **Una sola semilla (0):** no se reportan barras de error entre semillas.", "",
          "## Reproducir", "", "```",
          "python experiments/exp_cnn.py --dataset cifar10 --epochs 10 --n-train 20000 --download",
          "python experiments/exp_cnn.py --dataset mnist --epochs 3 --download",
          "python experiments/exp_cnn.py --dataset fashion --epochs 5 --download",
          "python experiments/graficar_cnn.py          # -> results/figures/exp_cnn_curvas.png",
          "python experiments/make_resultados_finales.py", "```", ""]
    out = os.path.join(RESULTS, "RESULTADOS_FINALES.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"-> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
