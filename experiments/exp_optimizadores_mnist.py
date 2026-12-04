"""Experimento 3: velocidad relativa de los optimizadores (Tabla 6) en un MLP sobre MNIST.

Misma red, misma semilla e hiperparametros por defecto de la Tabla 6; se compara
la perdida de entrenamiento por iteracion y la exactitud de validacion por epoca.
Incluye Adam con L2 acoplada frente a AdamW (decaimiento desacoplado, Seccion 3.6).

Uso: python experiments/exp_optimizadores_mnist.py [--epochs 5] [--dataset fashion]
"""
import argparse

import numpy as np
from _common import plt, save_json, savefig

import dlcero as dl
from dlcero import nn, optim
from dlcero.data import DataLoader, load_fashion_mnist, load_mnist
from dlcero.losses import CrossEntropyLoss
from dlcero.train import evaluate

OPTS = {
    "SGD (η=0.1)": lambda p: optim.SGD(p, lr=0.1),
    "Momentum (η=0.01, β=0.9)": lambda p: optim.SGD(p, lr=0.01, momentum=0.9),
    "Nesterov (η=0.01, β=0.9)": lambda p: optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True),
    "AdaGrad (η=0.01)": lambda p: optim.AdaGrad(p, lr=0.01),
    "RMSProp (η=1e-3)": lambda p: optim.RMSProp(p, lr=1e-3),
    "Adam (η=1e-3)": lambda p: optim.Adam(p, lr=1e-3),
    "Adam + L2 (λ=1e-2)": lambda p: optim.Adam(p, lr=1e-3, weight_decay=1e-2),
    "AdamW (λ=1e-2)": lambda p: optim.AdamW(p, lr=1e-3, weight_decay=1e-2),
}


def build():
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, 10, init="xavier_normal"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    loader = load_mnist if args.dataset == "mnist" else load_fashion_mnist
    (Xtr, ytr), val, (Xte, yte) = loader(download=args.download)
    loss_fn = CrossEntropyLoss()
    results = {}
    for name, make in OPTS.items():
        dl.manual_seed(0)                      # misma inicializacion y mismo orden de lotes
        model = build()
        opt = make(model.parameters())
        curve, val_acc = [], []
        for _ in range(args.epochs):
            for xb, yb in DataLoader(Xtr, ytr, batch_size=128):
                opt.zero_grad()
                loss = loss_fn(model.forward(xb), yb)
                model.backward(loss_fn.backward())
                opt.step()
                curve.append(loss)
            val_acc.append(evaluate(model, loss_fn, *val)[1])
        test_acc = evaluate(model, loss_fn, Xte, yte)[1]
        wnorm = float(np.sqrt(sum(np.sum(p.data.astype(np.float64) ** 2)
                                  for p in model.parameters() if p.decay)))
        results[name] = {"train_loss": curve, "val_acc": val_acc, "test_acc": test_acc,
                         "weight_norm": wnorm}
        print(f"{name:26s} val={['%.4f' % a for a in val_acc]} test={test_acc:.4f} ||W||={wnorm:.1f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    k = 50
    for name, r in results.items():
        c = np.convolve(r["train_loss"], np.ones(k) / k, mode="valid")
        a1.semilogy(c, lw=1.1, label=name)
        a2.plot(range(1, args.epochs + 1), r["val_acc"], "o-", ms=3, label=name)
    a1.set(title=f"Pérdida de entrenamiento (media móvil {k} it.)", xlabel="iteración")
    a2.set(title="Exactitud de validación", xlabel="época")
    a1.legend(fontsize=7); a2.legend(fontsize=7)
    savefig(fig, f"exp_optimizadores_{args.dataset}.png")
    save_json(f"exp_optimizadores_{args.dataset}.json",
              {k: {kk: vv for kk, vv in v.items() if kk != "train_loss"} for k, v in results.items()})


if __name__ == "__main__":
    main()
