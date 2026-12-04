"""Experimento 1 (Seccion 3.4, Figura 3): propagacion de la varianza con la profundidad.

Red ReLU de 50 capas y ancho 512. Se mide Var[z^(l)] hacia adelante y Var[delta^(l)]
hacia atras para N(0,1), N(0,0.01^2), Xavier y He, y se compara con la prediccion
Var[z^(l)] = Var[z^(1)] * chi^(l-1), chi = n Var[W] c_sigma (Ec. 17), c_sigma = 1/2.

Uso: python experiments/exp_varianza.py
"""
import numpy as np
from _common import plt, save_json, savefig

import dlcero as dl
from dlcero import init as I
from dlcero import nn

dl.set_default_dtype(np.float64)       # N(0,1) llega a ~1e120: hace falta float64
dl.manual_seed(0)

DEPTH, WIDTH, M = 50, 512, 512
SCHEMES = {
    "N(0,1)": lambda s: I.normal(s, 1.0),
    "N(0,0.01²)": lambda s: I.normal(s, 0.01),
    "Xavier": I.xavier_normal,
    "He": I.he_normal,
}
VARW = {"N(0,1)": 1.0, "N(0,0.01²)": 1e-4, "Xavier": 2 / (2 * WIDTH), "He": 2 / WIDTH}


def run(init_fn):
    linears = [nn.Linear(WIDTH, WIDTH, init=init_fn) for _ in range(DEPTH)]
    relus = [nn.ReLU() for _ in range(DEPTH)]
    x = dl.rng().standard_normal((M, WIDTH))
    fwd = []
    a = x
    for lin, act in zip(linears, relus):
        z = lin.forward(a)
        fwd.append(float(z.var()))
        a = act.forward(z)
    # hacia atras: delta^(L) ~ N(0,1) y se propaga con los backward del framework
    g = dl.rng().standard_normal(a.shape)
    bwd = [0.0] * DEPTH
    for l in reversed(range(DEPTH)):
        g = relus[l].backward(g)          # delta^(l) = dL/dz^(l)
        bwd[l] = float(g.var())
        g = linears[l].backward(g)
    return fwd, bwd


def main():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    layers = np.arange(1, DEPTH + 1)
    for name, fn in SCHEMES.items():
        fwd, bwd = run(fn)
        chi = WIDTH * VARW[name] * 0.5
        theory = fwd[0] * chi ** (layers - 1)
        out[name] = {"chi": chi, "var_forward": fwd, "var_backward": bwd,
                     "theory_forward": theory.tolist(),
                     "ratio_last_measured_vs_theory": fwd[-1] / theory[-1]}
        l, = axes[0].semilogy(layers, fwd, "o-", ms=3, label=f"{name} (χ={chi:.3g})")
        axes[0].semilogy(layers, theory, "--", color=l.get_color(), alpha=0.6)
        axes[1].semilogy(layers, bwd, "o-", ms=3, color=l.get_color(), label=name)
        print(f"{name:12s} chi={chi:8.4g}  Var[z1]={fwd[0]:.3g}  Var[z50]={fwd[-1]:.3g}  "
              f"teoria={theory[-1]:.3g}  Var[d1]={bwd[0]:.3g}  Var[d50]={bwd[-1]:.3g}")
    axes[0].set(title="Hacia adelante: Var[z⁽ˡ⁾] (línea discontinua = Ec. 17)", xlabel="capa l")
    axes[1].set(title="Hacia atrás: Var[δ⁽ˡ⁾]", xlabel="capa l")
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    savefig(fig, "fig3_varianza_profundidad.png")
    save_json("exp_varianza.json", out)


if __name__ == "__main__":
    main()
