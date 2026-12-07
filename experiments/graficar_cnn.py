"""Curvas de entrenamiento de la CNN (perdida y exactitud por epoca) a partir de results/exp_cnn_*.json.

No entrena nada: lee el campo `history` que guarda `exp_cnn.py` y dibuja una columna por conjunto
de datos (MNIST, Fashion-MNIST, CIFAR-10). Los conjuntos sin JSON se omiten.

Uso:
    python experiments/graficar_cnn.py      # -> results/figures/exp_cnn_curvas.png
"""
import json
import os

from _common import RESULTS, plt, savefig

CONJUNTOS = [("mnist", "MNIST"), ("fashion", "Fashion-MNIST"), ("cifar10", "CIFAR-10")]


def main():
    datos = []
    for ds, nombre in CONJUNTOS:
        path = os.path.join(RESULTS, f"exp_cnn_{ds}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                datos.append((nombre, json.load(f)))
    if not datos:
        raise SystemExit("No hay results/exp_cnn_*.json; corre antes experiments/exp_cnn.py")

    fig, ax = plt.subplots(2, len(datos), figsize=(4.2 * len(datos), 6.2), squeeze=False)
    for j, (nombre, d) in enumerate(datos):
        h = d["history"]
        ep = [r["epoch"] for r in h]
        a1, a2 = ax[0, j], ax[1, j]
        a1.plot(ep, [r["train_loss"] for r in h], "o-", label="entrenamiento (en línea)")
        a1.plot(ep, [r["val_loss"] for r in h], "s-", label="validación")
        a1.set(title=f"{nombre}: pérdida", xlabel="época")
        a2.plot(ep, [100 * r["train_acc"] for r in h], "o-", label="entrenamiento (en línea)")
        a2.plot(ep, [100 * r["val_acc"] for r in h], "s-", label="validación")
        a2.axhline(100 * d["test_acc"], color="gray", ls="--", lw=1,
                   label=f"prueba: {100 * d['test_acc']:.2f} %")
        a2.set(title=f"{nombre}: exactitud (%)", xlabel="época")
        for a in (a1, a2):
            a.set_xticks(ep)
        a1.legend(fontsize=8)
        a2.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "exp_cnn_curvas.png")


if __name__ == "__main__":
    main()
