"""Figura comparativa: RNN por caracter con y sin recorte del gradiente (Ec. 26, Sec. 3.6).

Lee las dos corridas de exp_char_lm.py y las dibuja en los mismos ejes:
    python experiments/exp_char_lm.py --model rnn            # -> results/exp_char_rnn.json
    python experiments/exp_char_lm.py --model rnn --clip 0   # -> results/exp_char_rnn_noclip.json
    python experiments/comparar_recorte.py                   # -> figures/exp_char_rnn_recorte.png

Con --model lstm compara las corridas de la LSTM.
"""
import argparse
import json
import os
import sys

from _common import RESULTS, plt, save_json, savefig


def load_run(name):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        sys.exit(f"Falta {os.path.relpath(path)}: corre primero exp_char_lm.py (ver el docstring).")
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    if "grad_norm" not in run:
        sys.exit(f"{name}.json es de una version anterior de exp_char_lm.py (no guarda grad_norm). "
                 "Vuelve a correr esa configuracion.")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rnn", choices=["rnn", "lstm"])
    args = ap.parse_args()

    runs = {"con recorte (c = 1)": load_run(f"exp_char_{args.model}"),
            "sin recorte": load_run(f"exp_char_{args.model}_noclip")}
    corpora = {r["corpus"] for r in runs.values()}
    iters = {r["config"]["iters"] for r in runs.values()}
    if len(corpora) > 1 or len(iters) > 1:
        print(f"AVISO: las corridas no son comparables (corpus {corpora}, iters {iters}).")
    for r in runs.values():
        if r["corpus"].startswith("respaldo"):
            print("AVISO: una corrida usa el corpus de respaldo, no tiny Shakespeare.")
            break

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for (label, r), color in zip(runs.items(), ["tab:blue", "tab:red"]):
        a1.plot(r["iter"], r["train_loss"], lw=0.6, alpha=0.5, color=color)
        a1.plot(r["val_iter"], r["val_loss"], "o-", color=color, label=f"{label} (val)")
        a2.semilogy(r["iter"], r["grad_norm"], lw=0.8, color=color, label=label)
    a1.set(title=f"{args.model.upper()}: entropía cruzada (línea fina: train)", xlabel="iteración")
    a2.set(title="norma global del gradiente (antes del recorte)", xlabel="iteración")
    a2.axhline(1.0, ls="--", color="gray", lw=0.8)
    a1.legend(); a2.legend()
    savefig(fig, f"exp_char_{args.model}_recorte.png")

    c = runs["con recorte (c = 1)"]["config"]["clip"]
    summary = {}
    for label, r in runs.items():
        g = r["grad_norm"]
        summary[label] = {"final_val_loss": r["final_val_loss"], "max_grad_norm": max(g),
                          f"n_iters_grad_norm_gt_{c:g}": sum(x > c for x in g),
                          "corpus": r["corpus"], "iters": r["config"]["iters"]}
        print(f"{label:>20}: val final {r['final_val_loss']:.3f}  |g| máx {max(g):.2f}  "
              f"iteraciones con |g| > {c:g}: {summary[label][f'n_iters_grad_norm_gt_{c:g}']}")
    if summary["con recorte (c = 1)"][f"n_iters_grad_norm_gt_{c:g}"] == 0:
        print(f"AVISO: |g| nunca supero {c:g}: el recorte no actuo y las dos corridas son iguales.")
    save_json(f"exp_char_{args.model}_recorte.json", summary)


if __name__ == "__main__":
    main()
