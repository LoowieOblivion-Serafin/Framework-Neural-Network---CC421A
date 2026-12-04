"""Cargadores de MNIST, Fashion-MNIST, CIFAR-10 y tiny Shakespeare, DataLoader y aumento de datos.

Los archivos se buscan primero en `data_dir` (por defecto ./data) y, para MNIST,
en la cache de Keras (~/.keras/datasets/mnist.npz). Solo se descarga si
download=True: la descarga es una decision explicita del usuario.
"""
from __future__ import annotations

import gzip
import os
import pickle
import tarfile
import urllib.request

import numpy as np

from .core import get_default_dtype, rng

DATA_DIR = os.environ.get("DLCERO_DATA", os.path.join(os.getcwd(), "data"))

URLS = {
    "mnist": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
    "fashion": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "cifar10": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def _fetch(url: str, dest: str, download: bool) -> str:
    if os.path.exists(dest):
        return dest
    if not download:
        raise FileNotFoundError(f"No existe {dest}. Ejecuta con download=True o coloca el archivo ahi "
                                f"(fuente: {url}).")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Descargando {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _prep_images(x, flatten: bool):
    x = x.astype(get_default_dtype()) / 255.0
    if flatten:
        return x.reshape(x.shape[0], -1)
    return x[:, None] if x.ndim == 3 else x     # (m, 1, 28, 28) o (m, 3, 32, 32)


def _split_val(x, y, n_val: int, seed: int = 0):
    if len(x) != len(y) or n_val >= len(x):
        raise ValueError("_split_val: X e y del mismo largo y n_val < len(X)")
    if n_val <= 0:
        return (x, y), None
    idx = np.random.default_rng(seed).permutation(len(x))
    va, tr = idx[:n_val], idx[n_val:]
    return (x[tr], y[tr]), (x[va], y[va])


def load_mnist(flatten=True, n_val=5000, data_dir=DATA_DIR, download=False):
    """Devuelve (train, val, test) como tuplas (X, y). val sale del conjunto de entrenamiento."""
    candidates = [os.path.join(data_dir, "mnist.npz"),
                  os.path.join(os.path.expanduser("~"), ".keras", "datasets", "mnist.npz")]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        path = _fetch(URLS["mnist"], candidates[0], download)
    with np.load(path) as f:
        xtr, ytr, xte, yte = f["x_train"], f["y_train"], f["x_test"], f["y_test"]
    xtr, xte = _prep_images(xtr, flatten), _prep_images(xte, flatten)
    train, val = _split_val(xtr, ytr.astype(np.int64), n_val)
    return train, val, (xte, yte.astype(np.int64))


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_fashion_mnist(flatten=True, n_val=5000, data_dir=DATA_DIR, download=False):
    d = os.path.join(data_dir, "fashion")
    names = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    xtr, ytr, xte, yte = (_read_idx(_fetch(URLS["fashion"] + n, os.path.join(d, n), download))
                          for n in names)
    xtr, xte = _prep_images(xtr, flatten), _prep_images(xte, flatten)
    train, val = _split_val(xtr, ytr.astype(np.int64), n_val)
    return train, val, (xte, yte.astype(np.int64))


def load_cifar10(n_val=5000, data_dir=DATA_DIR, download=False):
    """Imagenes (m, 3, 32, 32) normalizadas por canal."""
    d = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(d):
        tgz = _fetch(URLS["cifar10"], os.path.join(data_dir, "cifar-10-python.tar.gz"), download)
        with tarfile.open(tgz) as tar:
            tar.extractall(data_dir, filter="data")

    def load(name):
        with open(os.path.join(d, name), "rb") as f:
            b = pickle.load(f, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32), np.array(b[b"labels"], dtype=np.int64)

    parts = [load(f"data_batch_{i}") for i in range(1, 6)]
    xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
    xte, yte = load("test_batch")
    xtr, xte = _prep_images(xtr, False), _prep_images(xte, False)
    # separar validacion ANTES de estimar media y desviacion (sin fuga)
    (xtr, ytr), val = _split_val(xtr, ytr, n_val)
    mean = xtr.mean(axis=(0, 2, 3), keepdims=True)
    std = np.maximum(xtr.std(axis=(0, 2, 3), keepdims=True), 1e-8)
    norm = lambda a: (a - mean) / std  # noqa: E731
    val = (norm(val[0]), val[1]) if val is not None else None
    return (norm(xtr), ytr), val, (norm(xte), yte)


def load_shakespeare(data_dir=DATA_DIR, download=False):
    """Devuelve (texto, stoi, itos). ~1.1 M caracteres."""
    path = _fetch(URLS["shakespeare"], os.path.join(data_dir, "tinyshakespeare.txt"), download)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    return text, stoi, chars


# ----------------------------------------------------------------------------
# Iteracion por mini-lotes y aumento de datos
# ----------------------------------------------------------------------------
class DataLoader:
    """Baraja y parte (X, y) en mini-lotes de tamano m (Algoritmo 1, linea 3)."""

    def __init__(self, X, y, batch_size=128, shuffle=True, transform=None, drop_last=False):
        if len(X) != len(y) or batch_size < 1:
            raise ValueError("DataLoader: len(X) == len(y) y batch_size >= 1")
        self.X, self.y = X, y
        self.bs, self.shuffle, self.transform, self.drop_last = batch_size, shuffle, transform, drop_last

    def __len__(self):
        n = len(self.X)
        return n // self.bs if self.drop_last else -(-n // self.bs)

    def __iter__(self):
        n = len(self.X)
        idx = rng().permutation(n) if self.shuffle else np.arange(n)
        for s in range(0, n, self.bs):
            b = idx[s:s + self.bs]
            if self.drop_last and len(b) < self.bs:
                break
            xb = self.X[b]
            if self.transform is not None:
                xb = self.transform(xb)
            yield xb, self.y[b]


def random_crop_flip(x, pad: int = 4):
    """Aumento para CIFAR-10: recorte aleatorio con relleno y volteo horizontal."""
    m, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    out = np.empty_like(x)
    r = rng()
    di = r.integers(0, 2 * pad + 1, size=m)
    dj = r.integers(0, 2 * pad + 1, size=m)
    flip = r.random(m) < 0.5
    for k in range(m):
        img = xp[k, :, di[k]:di[k] + H, dj[k]:dj[k] + W]
        out[k] = img[:, :, ::-1] if flip[k] else img
    return out


def char_batches(ids: np.ndarray, batch_size: int, seq_len: int, n_batches: int):
    """Ventanas aleatorias para modelado de lenguaje: x = ids[s:s+T], y = ids[s+1:s+T+1]."""
    if len(ids) < seq_len + 1:
        raise ValueError("char_batches: el corpus debe tener al menos seq_len + 1 simbolos")
    r = rng()
    for _ in range(n_batches):
        # inicios validos s = 0 .. N-T-1  =>  extremo exclusivo N-T
        starts = r.integers(0, len(ids) - seq_len, size=batch_size)
        x = np.stack([ids[s:s + seq_len] for s in starts])
        y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
        yield x, y
