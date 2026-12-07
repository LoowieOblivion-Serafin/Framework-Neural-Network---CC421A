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


def machine_info():
    """CPU, sistema y versiones, para que los tiempos por epoca de un JSON digan donde se midieron."""
    import platform

    import numpy as np
    cpu = platform.processor() or "desconocido"
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        elif os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), cpu)
        elif sys.platform == "darwin":
            import subprocess
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # noqa: BLE001  (el nombre del CPU es informativo; nunca debe romper la corrida)
        pass
    return {"cpu": cpu, "nucleos_logicos": os.cpu_count(), "sistema": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__}


def make_logger(args, config):
    """PrintLogger siempre; WandbLogger si se pasa --wandb."""
    from dlcero.train import HistoryLogger, MultiLogger, WandbLogger
    hist = HistoryLogger()
    if getattr(args, "wandb", False):
        return MultiLogger(hist, WandbLogger(config=config)), hist
    return hist, hist
