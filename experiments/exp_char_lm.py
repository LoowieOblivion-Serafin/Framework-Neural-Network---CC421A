"""Experimento 6: modelado de lenguaje por caracter (tiny Shakespeare) con RNN, LSTM o Transformer.

Sin el archivo de tiny Shakespeare (y sin --download) usa como corpus de respaldo
el codigo fuente del propio framework, solo para comprobar que la perdida baja.

Uso:
    python experiments/exp_char_lm.py --model lstm --download
    python experiments/exp_char_lm.py --model transformer --download
    python experiments/exp_char_lm.py --model rnn --clip 0      # observar explosion sin recorte

Salidas: results/exp_char_<modelo>.json y figures/exp_char_<modelo>.png con el recorte por
defecto (--clip 1). Con otro valor se agrega un sufijo (_noclip para --clip 0, _clip<c> en otro
caso), asi que la corrida sin recorte no sobrescribe la normal. Para la figura comparativa:
    python experiments/comparar_recorte.py
"""
import argparse
import glob
import math
import os

import numpy as np
from _common import ROOT, plt, save_json, savefig

import dlcero as dl
from dlcero import nn, optim
from dlcero.core import Module
from dlcero.data import char_batches, load_shakespeare
from dlcero.functional import softmax
from dlcero.losses import CrossEntropyLoss
from dlcero.optim import clip_grad_norm


class CharModel(Module):
    """Embedding -> (RNN | LSTM | Transformer x N) -> Linear a logits por posicion."""

    def __init__(self, vocab, kind="lstm", d=128, n_layers=2, n_heads=4, seq_len=64):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, d)
        if kind == "rnn":
            body = [nn.RNN(d, d) for _ in range(n_layers)]
        elif kind == "lstm":
            body = [nn.LSTM(d, d) for _ in range(n_layers)]
        else:
            body = [nn.PositionalEncoding(d, seq_len)] + \
                   [nn.TransformerBlock(d, n_heads, causal=True) for _ in range(n_layers)] + [nn.LayerNorm(d)]
        self.body = nn.Sequential(*body)
        self.head = nn.Linear(d, vocab, init="xavier_uniform")

    def forward(self, idx):
        return self.head.forward(self.body.forward(self.emb.forward(idx)))

    def backward(self, g):
        self.emb.backward(self.body.backward(self.head.backward(g)))


def load_corpus(download):
    try:
        text, stoi, itos = load_shakespeare(download=download)
        return text, stoi, itos, "tiny Shakespeare"
    except FileNotFoundError:
        files = sorted(glob.glob(os.path.join(ROOT, "dlcero", "**", "*.py"), recursive=True))
        text = "\n".join(open(f, encoding="utf-8").read() for f in files)
        chars = sorted(set(text))
        return text, {c: i for i, c in enumerate(chars)}, chars, "respaldo: codigo de dlcero"


def sample(model, stoi, itos, prompt, n, seq_len, temperature=0.8):
    model.eval()
    ids = [stoi.get(c, 0) for c in prompt]
    r = dl.rng()
    for _ in range(n):
        ctx = np.array([ids[-seq_len:]])
        p = softmax(model.forward(ctx)[0, -1].astype(np.float64) / temperature)
        ids.append(int(r.choice(len(p), p=p)))
    model.train()
    return "".join(itos[i] for i in ids)


def run_suffix(clip, default=1.0):
    """'' con el recorte por defecto; '_noclip' sin recorte; '_clip<c>' con otro umbral."""
    if clip == default:
        return ""
    return "_noclip" if clip <= 0 else f"_clip{clip:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lstm", choices=["rnn", "lstm", "transformer"])
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--clip", type=float, default=1.0, help="0 desactiva el recorte")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    dl.manual_seed(0)

    text, stoi, itos, source = load_corpus(args.download)
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(0.9 * len(ids))
    tr_ids, va_ids = ids[:split], ids[split:]
    print(f"corpus: {source}, {len(text):,} caracteres, vocabulario {len(itos)}")

    model = CharModel(len(itos), args.model, args.d, args.layers, seq_len=args.seq)
    print(f"modelo {args.model}: {model.num_parameters():,} parametros")
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = optim.WarmupCosine(opt, warmup=50, T_max=args.iters)
    loss_fn = CrossEntropyLoss()
    log = {"iter": [], "train_loss": [], "grad_norm": [], "val_iter": [], "val_loss": []}
    for it, (xb, yb) in enumerate(char_batches(tr_ids, args.batch, args.seq, args.iters), 1):
        opt.zero_grad()
        loss = loss_fn(model.forward(xb), yb)
        model.backward(loss_fn.backward())
        gn = clip_grad_norm(model.parameters(), args.clip) if args.clip > 0 else \
            math.sqrt(sum(float(np.sum(p.grad.astype(np.float64) ** 2)) for p in model.parameters()))
        opt.step(); sched.step()
        log["iter"].append(it); log["train_loss"].append(loss); log["grad_norm"].append(gn)
        if it % 100 == 0 or it == args.iters:
            model.eval()
            vl = np.mean([loss_fn(model.forward(x), y)
                          for x, y in char_batches(va_ids, args.batch, args.seq, 5)])
            model.train()
            log["val_iter"].append(it); log["val_loss"].append(float(vl))
            print(f"it {it:5d}  train {loss:.3f}  val {vl:.3f}  ({vl / math.log(2):.3f} bits/char)  "
                  f"|g|={gn:.2f}")

    txt = sample(model, stoi, itos, text[:20], 300, args.seq)
    print("\n--- muestra ---\n" + txt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.plot(log["iter"], log["train_loss"], lw=0.8, label="train")
    a1.plot(log["val_iter"], log["val_loss"], "o-", label="val"); a1.legend()
    a1.set(title=f"{args.model}: entropía cruzada", xlabel="iteración")
    a2.semilogy(log["iter"], log["grad_norm"], lw=0.8)
    a2.set(title="norma global del gradiente (antes del recorte)", xlabel="iteración")
    name = f"exp_char_{args.model}{run_suffix(args.clip)}"
    savefig(fig, f"{name}.png")
    save_json(f"{name}.json", {"config": vars(args), "corpus": source,
                               "final_val_loss": log["val_loss"][-1], "sample": txt,
                               "val_loss": log["val_loss"], "val_iter": log["val_iter"],
                               "iter": log["iter"], "train_loss": log["train_loss"],
                               "grad_norm": log["grad_norm"]})


if __name__ == "__main__":
    main()
