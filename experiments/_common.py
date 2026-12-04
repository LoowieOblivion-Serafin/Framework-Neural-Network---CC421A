"""Utilidades comunes de los experimentos: rutas, guardado de resultados y figuras."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


def save_json(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
    print(f"-> {os.path.relpath(path, ROOT)}")
    return path


def savefig(fig, name):
    path = os.path.join(FIGURES, name)
    fig.savefig(path)
    print(f"-> {os.path.relpath(path, ROOT)}")
    return path


def make_logger(args, config):
    """PrintLogger siempre; WandbLogger si se pasa --wandb."""
    from dlcero.train import HistoryLogger, MultiLogger, WandbLogger
    hist = HistoryLogger()
    if getattr(args, "wandb", False):
        return MultiLogger(hist, WandbLogger(config=config)), hist
    return hist, hist
