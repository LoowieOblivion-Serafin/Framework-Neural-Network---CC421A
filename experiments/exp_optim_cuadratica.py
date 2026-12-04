"""Experimento 2 (Seccion 3.5, Figura 4): optimizadores en una cuadratica mal condicionada.

f(theta) = 1/2 theta^T A theta, A = diag(1, 25) (kappa = 25), theta_0 = (-4, 1.5).
Hiperparametros del avance: SGD eta=0.07, Momentum eta=0.03 beta=0.7,
RMSProp eta=0.05 rho=0.9, Adam eta=0.1. Se anaden Nesterov, AdaGrad y
Adam + coseno para comprobar que un planificador decreciente corrige la oscilacion.

Uso: python experiments/exp_optim_cuadratica.py
"""
import numpy as np
from _common import plt, save_json, savefig

import dlcero as dl
from dlcero import optim
from dlcero.core import Parameter

dl.set_default_dtype(np.float64)
A = np.array([1.0, 25.0])
THETA0 = [-4.0, 1.5]
STEPS = 300

CONFIGS = {
    "SGD (η=0.07)": lambda p: optim.SGD(p, lr=0.07),
    "Momentum (η=0.03, β=0.7)": lambda p: optim.SGD(p, lr=0.03, momentum=0.7),
    "Nesterov (η=0.03, β=0.7)": lambda p: optim.SGD(p, lr=0.03, momentum=0.7, nesterov=True),
    "AdaGrad (η=0.5)": lambda p: optim.AdaGrad(p, lr=0.5),
    "RMSProp (η=0.05, ρ=0.9)": lambda p: optim.RMSProp(p, lr=0.05, rho=0.9),
    "Adam (η=0.1)": lambda p: optim.Adam(p, lr=0.1),
}


def run(make, cosine=False):
    p = Parameter(np.array(THETA0))
    opt = make([p])
    sched = optim.CosineAnnealingLR(opt, T_max=STEPS) if cosine else None
    traj, gap = [p.data.copy()], [0.5 * np.sum(A * p.data ** 2)]
    for _ in range(STEPS):
        p.grad[:] = A * p.data
        opt.step()
        if sched:
            sched.step()
        traj.append(p.data.copy())
        gap.append(0.5 * np.sum(A * p.data ** 2))
    return np.array(traj), np.array(gap)


def main():
    runs = {k: run(v) for k, v in CONFIGS.items()}
    runs["Adam + coseno (η=0.1)"] = run(CONFIGS["Adam (η=0.1)"], cosine=True)
    runs["RMSProp + coseno"] = run(CONFIGS["RMSProp (η=0.05, ρ=0.9)"], cosine=True)

    colors = {name: f"C{i}" for i, name in enumerate(runs)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs, ys = np.meshgrid(np.linspace(-4.5, 1.5, 200), np.linspace(-1.8, 1.8, 200))
    ax1.contour(xs, ys, 0.5 * (A[0] * xs ** 2 + A[1] * ys ** 2), levels=25, cmap="Greys", alpha=0.5)
    main4 = ["SGD (η=0.07)", "Momentum (η=0.03, β=0.7)", "RMSProp (η=0.05, ρ=0.9)", "Adam (η=0.1)"]
    for name in main4:
        tr, _ = runs[name]
        ax1.plot(tr[:61, 0], tr[:61, 1], ".-", ms=3, lw=1, label=name, color=colors[name])
    ax1.set(title="Trayectorias (60 pasos), A = diag(1, 25)", xlabel="θ₁", ylabel="θ₂")
    ax1.legend(fontsize=7)
    for name, (_, gap) in runs.items():
        ax2.semilogy(np.maximum(gap, 1e-30), lw=1.3, label=name, color=colors[name],
                     ls="--" if "coseno" in name else "-")
    ax2.set(title="f(θₜ) − f* (300 pasos)", xlabel="paso t", ylim=(1e-20, 1e2))
    ax2.legend(fontsize=7)
    savefig(fig, "fig4_optimizadores_cuadratica.png")

    summary = {}
    for name, (tr, gap) in runs.items():
        summary[name] = {"gap_60": float(gap[60]), "gap_300": float(gap[-1]),
                         "first_step_below_1e-6": int(np.argmax(gap < 1e-6)) if np.any(gap < 1e-6) else None}
        print(f"{name:28s} f-f* @60={gap[60]:.2e}  @300={gap[-1]:.2e}  "
              f"pasos hasta 1e-6={summary[name]['first_step_below_1e-6']}")
    save_json("exp_optim_cuadratica.json", summary)


if __name__ == "__main__":
    main()
