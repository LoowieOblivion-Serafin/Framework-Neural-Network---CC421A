"""Hito H1: MLP en MNIST (o Fashion-MNIST) con exactitud de prueba >= 98 % (MNIST).

Uso:
    python experiments/exp_mnist_mlp.py                       # MNIST, 15 epocas
    python experiments/exp_mnist_mlp.py --dataset fashion --download
    python experiments/exp_mnist_mlp.py --wandb               # registra en Weights & Biases
"""
import argparse

import numpy as np
from _common import make_logger, plt, save_json, savefig

import dlcero as dl
from dlcero import nn, optim
from dlcero.data import DataLoader, load_fashion_mnist, load_mnist
from dlcero.losses import CrossEntropyLoss
from dlcero.train import EarlyStopping, evaluate, fit


def build(hidden=(512, 256), p_keep=0.8):
    layers, n_in = [], 784
    for h in hidden:
        layers += [nn.Linear(n_in, h, init="he_normal"), nn.ReLU(), nn.Dropout(p_keep)]
        n_in = h
    layers.append(nn.Linear(n_in, 10, init="xavier_normal"))
    return nn.Sequential(*layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dl.manual_seed(args.seed)
    loader = load_mnist if args.dataset == "mnist" else load_fashion_mnist
    (Xtr, ytr), val, (Xte, yte) = loader(flatten=True, download=args.download)
    model = build()
    print(model, f"\nparametros: {model.num_parameters():,}")

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    train_loader = DataLoader(Xtr, ytr, batch_size=args.batch)
    sched = optim.WarmupCosine(opt, warmup=len(train_loader), T_max=args.epochs * len(train_loader))
    loss_fn = CrossEntropyLoss(label_smoothing=args.label_smoothing)
    logger, hist = make_logger(args, vars(args))

    history = fit(model, loss_fn, opt, train_loader, val_data=val, epochs=args.epochs,
                  scheduler=sched, early_stopping=EarlyStopping(patience=5), logger=logger)
    test_loss, test_acc = evaluate(model, CrossEntropyLoss(), Xte, yte)
    print(f"\n[{args.dataset}] exactitud de prueba = {test_acc:.4f}  (perdida {test_loss:.4f})")
    if args.dataset == "mnist":
        print("H1 CUMPLIDO" if test_acc >= 0.98 else "H1 NO cumplido")
    logger.finish()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = [h["epoch"] for h in history]
    a1.plot(ep, [h["train_loss"] for h in history], label="train")
    a1.plot(ep, [h["val_loss"] for h in history], label="val"); a1.set(title="Pérdida", xlabel="época")
    a2.plot(ep, [h["train_acc"] for h in history], label="train")
    a2.plot(ep, [h["val_acc"] for h in history], label="val"); a2.set(title="Exactitud", xlabel="época")
    a1.legend(); a2.legend()
    savefig(fig, f"h1_{args.dataset}_mlp_curvas.png")
    model.save(f"results/{args.dataset}_mlp.npz")
    save_json(f"h1_{args.dataset}_mlp.json", {"config": vars(args), "test_acc": test_acc,
                                               "test_loss": test_loss, "history": history,
                                               "n_params": model.num_parameters()})


if __name__ == "__main__":
    main()
