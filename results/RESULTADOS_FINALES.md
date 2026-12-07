# Resultados finales

Generado por `experiments/make_resultados_finales.py`. Cada cifra sale del JSON indicado en la ultima columna; una fila "pendiente" significa que ese JSON falta o no es valido todavia.

## Clasificacion de imagenes (exactitud de test)

| Conjunto de datos | Modelo | Epocas / ejemplos | Exactitud de test | JSON de origen |
|---|---|---|---|---|
| MNIST | MLP (H1) | 15 / todo (55,000) | 98.39 % | `results/h1_mnist_mlp.json` |
| MNIST | CNN | 3 / todo (55,000) | 98.89 % | `results/exp_cnn_mnist.json` |
| Fashion-MNIST | CNN | 5 / todo (55,000) | 91.20 % | `results/exp_cnn_fashion.json` |
| CIFAR-10 | CNN | 10 / 20,000 | 65.87 % | `results/exp_cnn_cifar10.json` |
| Fashion-MNIST | MLP (comparacion) | 15 / todo (55,000) | 89.58 % | `results/h1_fashion_mlp.json` |

## Modelado de lenguaje por caracter (tiny Shakespeare)

| Conjunto de datos | Modelo | Iteraciones | Perdida de validacion final | JSON de origen |
|---|---|---|---|---|
| Shakespeare | RNN | 600 iter. (lote 32) | 1.9515 (perdida de val.) | `results/exp_char_rnn.json` |
| Shakespeare | LSTM | 600 iter. (lote 32) | 2.1119 (perdida de val.) | `results/exp_char_lstm.json` |
| Shakespeare | Transformer | 600 iter. (lote 32) | 1.9672 (perdida de val.) | `results/exp_char_transformer.json` |
| Shakespeare | RNN sin recorte | 600 iter. (lote 32) | 1.9649 (perdida de val.) | `results/exp_char_rnn_noclip.json` |

**Constantes del generador (no son campos del JSON):** el total de ejemplos de entrenamiento tras separar 5,000 de validacion (55,000 en MNIST y Fashion-MNIST, 45,000 en CIFAR-10) y la semilla 0, que `exp_cnn.py` y `exp_mnist_mlp.py` fijan en el codigo. En la CNN la validacion usa solo los primeros 2,000 de esos 5,000 ejemplos (`exp_cnn.py`).

## Limitaciones

- **Velocidad (NumPy puro, solo CPU; campo `maquina.cpu` del JSON: AMD Ryzen 7 5700X 8-Core Processor (mnist, fashion, cifar10)):** los tiempos dependen de la maquina y no son comparables con corridas hechas en otra computadora.
  - MNIST: 71.9 s por epoca en promedio (min 70.1, max 73.7; 3 epocas) [`exp_cnn_mnist.json`, campo `history[i]["time_s"]`]
  - Fashion-MNIST: 70.6 s por epoca en promedio (min 68.7, max 73.4; 5 epocas) [`exp_cnn_fashion.json`, campo `history[i]["time_s"]`]
  - CIFAR-10: 46.8 s por epoca en promedio (min 40.2, max 56.6; 10 epocas, 20,000 ejemplos de entrenamiento) [`exp_cnn_cifar10.json`, campo `history[i]["time_s"]`]
- **Escala reducida en CIFAR-10:** se entrena con un subconjunto (campo `n_train` del JSON) y pocas epocas; la exactitud no es comparable con la de modelos entrenados con todo el conjunto.
- **Sin GPU:** toda la convolucion pasa por `im2col` y un producto de matrices en CPU; no hay nucleos fusionados ni paralelismo de GPU como en PyTorch.
- **Una sola semilla (0):** no se reportan barras de error entre semillas.

## Reproducir

```
python experiments/exp_cnn.py --dataset cifar10 --epochs 10 --n-train 20000 --download
python experiments/exp_cnn.py --dataset mnist --epochs 3 --download
python experiments/exp_cnn.py --dataset fashion --epochs 5 --download
python experiments/graficar_cnn.py          # -> results/figures/exp_cnn_curvas.png
python experiments/make_resultados_finales.py
```
