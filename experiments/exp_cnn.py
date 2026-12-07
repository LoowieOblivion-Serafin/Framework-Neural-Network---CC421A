"""Experimento 5: CNN (Conv2d via im2col + BatchNorm2d + MaxPool) en MNIST / Fashion-MNIST / CIFAR-10.

Uso:
    python experiments/exp_cnn.py --dataset mnist --epochs 3
    python experiments/exp_cnn.py --dataset fashion --epochs 5 --download
    python experiments/exp_cnn.py --dataset cifar10 --epochs 10 --n-train 20000 --download   # escala reducida
"""
import argparse

from _common import machine_info, make_logger, save_json

import dlcero as dl
from dlcero import nn, optim
from dlcero.data import (DataLoader, load_cifar10, load_fashion_mnist, load_mnist,
                         random_crop_flip)
from dlcero.losses import CrossEntropyLoss
from dlcero.train import EarlyStopping, evaluate, fit


def small_cnn(c_in, side, n_classes=10, width=16):
    """conv-bn-relu-pool x2 -> densa. side = 28 (MNIST) o 32 (CIFAR)."""
    s = side // 4
    return nn.Sequential(
        nn.Conv2d(c_in, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.7),
        nn.Linear(2 * width * s * s, 128), nn.ReLU(),
        nn.Linear(128, n_classes, init="xavier_normal"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion", "cifar10"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=0, help="0 = todo el conjunto")
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()
    dl.manual_seed(0)

    if args.dataset == "cifar10":
        (Xtr, ytr), val, test = load_cifar10(download=args.download)
        c_in, side, aug = 3, 32, random_crop_flip
    else:
        loader = load_mnist if args.dataset == "mnist" else load_fashion_mnist
        (Xtr, ytr), val, test = loader(flatten=False, download=args.download)
        c_in, side, aug = 1, 28, None
    if args.n_train:
        Xtr, ytr = Xtr[:args.n_train], ytr[:args.n_train]
    val = (val[0][:2000], val[1][:2000])            # validacion rapida

    model = small_cnn(c_in, side, width=args.width)
    print(model, f"\nparametros: {model.num_parameters():,}")
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(Xtr, ytr, batch_size=64, transform=aug)
    sched = optim.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    logger, _ = make_logger(args, vars(args))
    hist = fit(model, CrossEntropyLoss(), opt, train_loader, val_data=val, epochs=args.epochs,
               scheduler=sched, clip=5.0, early_stopping=EarlyStopping(patience=4), logger=logger)
    test_loss, test_acc = evaluate(model, CrossEntropyLoss(), *test, batch_size=500)
    print(f"\n[{args.dataset}] CNN exactitud de prueba = {test_acc:.4f}")
    logger.finish()
    model.save(f"results/{args.dataset}_cnn.npz")
    save_json(f"exp_cnn_{args.dataset}.json", {"config": vars(args), "test_acc": test_acc,
                                               "test_loss": test_loss, "maquina": machine_info(),
                                               "history": hist})


if __name__ == "__main__":
    main()
