"""Bucle de entrenamiento (Algoritmo 1), evaluacion, parada temprana y registro desacoplado."""
from __future__ import annotations

import math
import time

import numpy as np

from .losses import l1_penalty, l2_penalty
from .optim import clip_grad_norm, grad_norm


# ----------------------------------------------------------------------------
# Registro: interfaz minima; wandb es opcional
# ----------------------------------------------------------------------------
class Logger:
    def log(self, metrics: dict, step: int | None = None) -> None:
        pass

    def finish(self) -> None:
        pass


class PrintLogger(Logger):
    def __init__(self, every: int = 1):
        self.every = every

    def log(self, metrics, step=None):
        if "epoch" in metrics and metrics["epoch"] % self.every == 0:
            txt = " | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in metrics.items())
            print(txt, flush=True)


class HistoryLogger(Logger):
    """Guarda todo en memoria (para graficar sin dependencias)."""

    def __init__(self):
        self.history: list[dict] = []

    def log(self, metrics, step=None):
        self.history.append(dict(metrics))

    def series(self, key):
        return [h[key] for h in self.history if key in h]


class WandbLogger(Logger):
    """Envoltorio de Weights & Biases. Si wandb no esta instalado se degrada a no-op."""

    def __init__(self, project: str = "dlcero", config: dict | None = None, **kw):
        try:
            import wandb
            self.run = wandb.init(project=project, config=config or {}, **kw)
            self.wandb = wandb
        except Exception as e:  # pragma: no cover
            print(f"[WandbLogger] wandb no disponible ({e}); se desactiva el registro.")
            self.run = None

    def log(self, metrics, step=None):
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_histograms(self, model, step=None):
        if self.run is None:
            return
        hist = {}
        for name, p in model.named_parameters():
            hist[f"w/{name}"] = self.wandb.Histogram(p.data)
            hist[f"g/{name}"] = self.wandb.Histogram(p.grad)
        self.run.log(hist, step=step)

    def finish(self):
        if self.run is not None:
            self.run.finish()


class MultiLogger(Logger):
    def __init__(self, *loggers):
        self.loggers = loggers

    def log(self, metrics, step=None):
        for lg in self.loggers:
            lg.log(metrics, step)

    def finish(self):
        for lg in self.loggers:
            lg.finish()


# ----------------------------------------------------------------------------
class EarlyStopping:
    """Guarda el mejor modelo en validacion y detiene tras `patience` epocas sin mejora."""

    def __init__(self, patience: int = 5, mode: str = "max", min_delta: float = 0.0,
                 monitor: str = "val_acc"):
        if patience < 1 or mode not in ("max", "min"):
            raise ValueError("patience >= 1 y mode en {'max', 'min'}")
        # la metrica vigilada es explicita (antes fit() siempre usaba val_acc)
        self.monitor = monitor
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best = -math.inf if mode == "max" else math.inf
        self.best_state = None
        self.bad_epochs = 0
        self.best_epoch = 0

    def update(self, value: float, model, epoch: int) -> bool:
        if not math.isfinite(value):
            self.bad_epochs += 1
            return self.bad_epochs >= self.patience
        better = (value > self.best + self.min_delta) if self.mode == "max" else (value < self.best - self.min_delta)
        if better:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            self.best_state = model.state_dict()
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience      # True = detener

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def _modes(model):
    return [(m, m.training) for m in model.modules()]


def _restore_modes(saved):
    for m, t in saved:
        m.training = t


def predict(model, X, batch_size: int = 1000):
    saved = _modes(model)                       # se restaura el modo original
    model.eval()
    try:
        outs = [model.forward(X[s:s + batch_size]) for s in range(0, len(X), batch_size)]
    finally:
        _restore_modes(saved)
    return np.concatenate(outs, axis=0)


def evaluate(model, loss_fn, X, y, batch_size: int = 1000):
    """Devuelve (perdida media por etiqueta, exactitud por etiqueta).

    Con logits (m, T, C) cada token es una etiqueta: la exactitud se divide entre
    m*T, no entre m (si no, podria superar el 100 %).
    """
    if len(X) == 0:
        raise ValueError("evaluate: conjunto vacio")
    saved = _modes(model)
    model.eval()
    tot_loss, correct, n_labels = 0.0, 0, 0
    try:
        for s in range(0, len(X), batch_size):
            xb, yb = X[s:s + batch_size], y[s:s + batch_size]
            logits = model.forward(xb)
            k = int(np.size(yb))
            tot_loss += loss_fn.forward(logits, yb) * k
            correct += int(np.sum(np.argmax(logits, axis=-1) == yb))
            n_labels += k
    finally:
        _restore_modes(saved)
    return tot_loss / n_labels, correct / n_labels


def fit(model, loss_fn, optimizer, train_loader, val_data=None, epochs: int = 10,
        scheduler=None, scheduler_per: str = "step", clip: float | None = None,
        l1: float = 0.0, l2: float = 0.0, early_stopping: EarlyStopping | None = None,
        logger: Logger | None = None, verbose: bool = True):
    """Algoritmo 1: zero_grad -> forward -> perdida -> backward -> penalizacion -> recorte -> step.

    Notas:
    * train_loss/train_acc son metricas *online* (dropout activo, BN con estadisticas
      del lote, parametros cambiando); para una brecha homogenea usa evaluate() sobre
      el conjunto de entrenamiento, como hace exp_regularizacion.py.
    * l2/l1 aqui y weight_decay acoplado en el optimizador se suman: usa solo uno.
    * grad_norm registrado = norma del ultimo mini-lote antes del recorte.
    * fit() no llama a logger.finish(): el que crea el logger lo cierra.
    """
    if clip is not None and clip <= 0:
        raise ValueError("clip debe ser > 0 o None")
    logger = logger or Logger()
    params = model.parameters()
    step = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, run_correct, seen, n_labels, gnorm = 0.0, 0, 0, 0, 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model.forward(xb)
            loss = loss_fn.forward(logits, yb)
            model.backward(loss_fn.backward())
            loss += l2_penalty(params, l2) + l1_penalty(params, l1)
            gnorm = clip_grad_norm(params, clip) if clip is not None else grad_norm(params)
            optimizer.step()
            if scheduler is not None and scheduler_per == "step":
                scheduler.step()
            step += 1
            k = int(np.size(yb))
            run_loss += loss * k
            run_correct += int(np.sum(np.argmax(logits, axis=-1) == yb))
            seen += len(xb)
            n_labels += k
        if scheduler is not None and scheduler_per == "epoch":
            scheduler.step()
        rec = {"epoch": epoch, "train_loss": run_loss / n_labels, "train_acc": run_correct / n_labels,
               "lr": optimizer.lr, "grad_norm": gnorm, "time_s": time.time() - t0}
        if val_data is not None:
            vl, va = evaluate(model, loss_fn, *val_data)
            rec.update(val_loss=vl, val_acc=va, gap=rec["train_acc"] - va)
        history.append(rec)
        logger.log(rec, step=step)
        if verbose:
            PrintLogger().log(rec)
        if early_stopping is not None and val_data is not None:
            if early_stopping.update(rec[early_stopping.monitor], model, epoch):
                if verbose:
                    print(f"Parada temprana en epoca {epoch}; mejor epoca {early_stopping.best_epoch}")
                break
    if early_stopping is not None:
        early_stopping.restore(model)
    return history
