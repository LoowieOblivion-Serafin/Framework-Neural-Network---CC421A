"""BPTT: como viaja el gradiente hacia atras en el tiempo (Ec. 26 y Ec. 27).

La perdida depende solo del ultimo estado, L = <h_T, G>. Con el backward del
framework se mide ||dL/dx_t|| para cada paso t: es la senal que recibe una
entrada que esta a T - t pasos del final. La Ec. 26 predice una caida (o un
crecimiento) geometrica con la distancia, gobernada por ||W_hh||; la LSTM tiene
el camino aditivo dc_t/dc_{t-1} = f_t y con sesgo de olvido alto la senal
sobrevive. No necesita datos: entradas gaussianas y semilla fija.

Uso: python experiments/exp_bptt_gradiente.py
Salida: results/exp_bptt_gradiente.json, results/figures/exp_bptt_gradiente.png
"""
import numpy as np
from _common import plt, save_json, savefig

import dlcero as dl
from dlcero import init, nn

T, M, NX, NH = 60, 32, 16, 64          # pasos, lote, entrada, estado
X_SCALE = 0.5


def grad_vs_distance(model, x, G):
    """||dL/dx_t|| (media sobre el lote) con L = <h_T, G>; devuelve indice por distancia T-1-t."""
    model.zero_grad()
    H = model.forward(x)
    dH = np.zeros_like(H)
    dH[:, -1] = G
    dx = model.backward(dH)
    norms = np.linalg.norm(dx, axis=2).mean(axis=0)     # (T,)
    return norms[::-1]                                   # posicion 0 = ultimo paso


def main():
    dl.set_default_dtype(np.float64)
    r = np.random.default_rng(0)
    x = r.standard_normal((M, T, NX)) * X_SCALE
    G = r.standard_normal((M, NH))
    dist = np.arange(T)
    out = {"config": {"T": T, "batch": M, "n_x": NX, "n_h": NH, "x_scale": X_SCALE},
           "rnn": {}, "lstm": {}}

    # (a) RNN tanh: W_hh = ganancia * ortogonal => todos sus valores singulares = ganancia
    for gain in (0.5, 0.9, 1.0, 1.5, 3.0):
        dl.manual_seed(0)
        rnn = nn.RNN(NX, NH)
        rnn.W_hh.data[...] = init.orthogonal((NH, NH), gain=gain)
        g = grad_vs_distance(rnn, x, G)
        out["rnn"][f"ganancia {gain}"] = g.tolist()

    # (b) LSTM: el camino aditivo depende del sesgo de olvido
    for fb in (-2.0, 0.0, 1.0, 3.0):
        dl.manual_seed(0)
        lstm = nn.LSTM(NX, NH, forget_bias=fb)
        g = grad_vs_distance(lstm, x, G)
        out["lstm"][f"sesgo olvido {fb:+g}"] = g.tolist()

    # cifras para la exposicion: senal a 10, 30 y 59 pasos relativa al ultimo paso
    summary = {}
    for fam in ("rnn", "lstm"):
        for k, g in out[fam].items():
            g = np.array(g)
            summary[f"{fam} {k}"] = {f"d={d}": float(g[d] / g[0]) for d in (10, 30, T - 1)}
    out["relativo_al_ultimo_paso"] = summary

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for k, g in out["rnn"].items():
        ax[0].semilogy(dist, g, label=k)
    ax[0].set_title("RNN tanh, $W_{hh}$ = ganancia $\\times$ ortogonal")
    for k, g in out["lstm"].items():
        ax[1].semilogy(dist, g, label=k)
    ax[1].set_title("LSTM: camino aditivo $c_t = f_t \\odot c_{t-1} + \\dots$")
    for a in ax:
        a.set_xlabel("distancia al final  T − t  (pasos)")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    ax[0].set_ylabel(r"$\|\partial L / \partial x_t\|$  (media del lote)")
    fig.suptitle("BPTT: la señal del gradiente en función de la distancia temporal (Ec. 26–27)")
    fig.tight_layout()
    savefig(fig, "exp_bptt_gradiente.png")
    save_json("exp_bptt_gradiente.json", out)
    for k, v in summary.items():
        print(f"{k:28s} " + "  ".join(f"{d}: {x:.2e}" for d, x in v.items()))


if __name__ == "__main__":
    main()
