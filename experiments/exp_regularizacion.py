"""Experimento 4 (Seccion 3.6): efecto de la regularizacion sobre la brecha de generalizacion.

Para provocar sobreajuste se entrena un MLP ancho con solo N=2000 ejemplos de MNIST.
Brecha = exactitud(train, modo eval) - exactitud(test). Variantes:
ninguna, L2, L1, dropout, label smoothing, parada temprana, AdamW (decay desacoplado),
BatchNorm, aumento de datos (desplazamientos) y una combinacion.

Uso: python experiments/exp_regularizacion.py [--n-train 2000] [--epochs 60]
"""
import argparse

import numpy as np
from _common import plt, save_json, savefig

import dlcero as dl
from dlcero import nn, optim
from dlcero.data import DataLoader, load_mnist
from dlcero.losses import CrossEntropyLoss
from dlcero.train import EarlyStopping, evaluate, fit


def mlp(p_keep=1.0, bn=False):
    def block(n_in, n_out):
        b = [nn.Linear(n_in, n_out)]
        if bn:
            b.append(nn.BatchNorm1d(n_out))
        b.append(nn.ReLU())
        if p_keep < 1:
            b.append(nn.Dropout(p_keep))
        return b
    return nn.Sequential(*block(784, 512), *block(512, 512), nn.Linear(512, 10, init="xavier_normal"))


def shift_augment(x, max_shift=2):
    """Desplazamientos aleatorios de +-2 pixeles (preservan la etiqueta)."""
    imgs = x.reshape(-1, 28, 28)
    out = np.empty_like(imgs)
    r = dl.rng()
    dx, dy = r.integers(-max_shift, max_shift + 1, (2, len(x)))
    for k in range(len(x)):
        out[k] = np.roll(np.roll(imgs[k], dy[k], 0), dx[k], 1)
    return out.reshape(len(x), -1)


VARIANTS = {
    "Sin regularización": dict(),
    "L2 (λ=1e-3)": dict(l2=1e-3),
    "L1 (λ=1e-5)": dict(l1=1e-5),
    "Dropout (p=0.5)": dict(p_keep=0.5),
    "Label smoothing (α=0.1)": dict(ls=0.1),
    "Parada temprana (P=5)": dict(es=True),
    "AdamW (λ=5e-2)": dict(adamw=5e-2),
    "BatchNorm": dict(bn=True),
    "Aumento de datos": dict(aug=True),
    "Dropout + L2 + aumento": dict(p_keep=0.5, l2=1e-3, aug=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    (Xtr, ytr), val, (Xte, yte) = load_mnist(download=args.download)
    Xs, ys = Xtr[:args.n_train], ytr[:args.n_train]
    results = {}
    for name, v in VARIANTS.items():
        dl.manual_seed(0)
        model = mlp(v.get("p_keep", 1.0), v.get("bn", False))
        if "adamw" in v:
            opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=v["adamw"])
        else:
            opt = optim.Adam(model.parameters(), lr=1e-3)
        loader = DataLoader(Xs, ys, batch_size=64, transform=shift_augment if v.get("aug") else None)
        hist = fit(model, CrossEntropyLoss(v.get("ls", 0.0)), opt, loader, val_data=val,
                   epochs=args.epochs, l1=v.get("l1", 0.0), l2=v.get("l2", 0.0),
                   early_stopping=EarlyStopping(patience=5) if v.get("es") else None, verbose=False)
        _, tr_acc = evaluate(model, CrossEntropyLoss(), Xs, ys)
        _, te_acc = evaluate(model, CrossEntropyLoss(), Xte, yte)
        results[name] = {"train_acc": tr_acc, "test_acc": te_acc, "gap": tr_acc - te_acc,
                         "epochs_run": len(hist), "val_curve": [h["val_acc"] for h in hist]}
        print(f"{name:26s} train={tr_acc:.4f} test={te_acc:.4f} brecha={tr_acc - te_acc:+.4f} "
              f"epocas={len(hist)}")

    fig, ax = plt.subplots(figsize=(9, 4))
    names = list(results)
    gaps = [results[n]["gap"] * 100 for n in names]
    tests = [results[n]["test_acc"] * 100 for n in names]
    y = np.arange(len(names))
    ax.barh(y - 0.2, gaps, 0.4, label="brecha train−test (pp)")
    ax2 = ax.twiny()
    ax2.plot(tests, y, "ko", label="exactitud test (%)")
    ax.set_yticks(y, names); ax.invert_yaxis()
    ax.set_xlabel("brecha (puntos porcentuales)"); ax2.set_xlabel("exactitud de prueba (%)")
    ax.legend(loc="lower right", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    ax.set_title(f"MNIST con N={args.n_train}: regularización vs. brecha de generalización", pad=28)
    savefig(fig, "exp_regularizacion.png")
    save_json("exp_regularizacion.json", {"config": vars(args), "results": results})


if __name__ == "__main__":
    main()
