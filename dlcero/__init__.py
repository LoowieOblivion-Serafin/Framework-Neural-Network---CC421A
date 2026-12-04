"""dlcero: framework de redes neuronales desde cero (solo NumPy).

Cada backward es un producto vector-Jacobiano derivado a mano en el avance
del proyecto y verificado con gradient checking (utils/gradcheck.py).
"""
from . import data, functional, init, losses, nn, optim, train, utils
from .core import (Module, Parameter, get_default_dtype, manual_seed, rng,
                   set_default_dtype)

__version__ = "1.0.0"
__all__ = ["Module", "Parameter", "set_default_dtype", "get_default_dtype", "manual_seed",
           "rng", "nn", "functional", "init", "losses", "optim", "train", "data", "utils"]
