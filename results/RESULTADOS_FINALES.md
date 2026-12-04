# Resultados finales

Generado por `experiments/make_resultados_finales.py`. Cada cifra sale del JSON indicado en la ultima columna; una fila "pendiente" significa que ese JSON falta o no es valido todavia.

## Clasificacion de imagenes (exactitud de test)

| Conjunto de datos | Modelo | Epocas / ejemplos | Exactitud de test | JSON de origen |
|---|---|---|---|---|
| MNIST | MLP (H1) | 15 / todo (55,000) | 98.45 % | `results/h1_mnist_mlp.json` |
| MNIST | CNN | 3 / todo (55,000) | 98.89 % | `results/exp_cnn_mnist.json` |
| Fashion-MNIST | CNN | 5 / todo (55,000) | 91.20 % | `results/exp_cnn_fashion.json` |
| CIFAR-10 | CNN | 10 / 20,000 | 65.87 % | `results/exp_cnn_cifar10.json` |
| Fashion-MNIST | MLP (comparacion) | 15 / todo (55,000) | 89.58 % | `results/h1_fashion_mlp.json` |

## Modelado de lenguaje por caracter (tiny Shakespeare)

| Conjunto de datos | Modelo | Iteraciones | Perdida de validacion final | JSON de origen |
|---|---|---|---|---|
| Shakespeare | RNN | pendiente | pendiente | `results/exp_char_rnn.json` (corpus: "respaldo: codigo de dlcero", no es tiny Shakespeare) |
| Shakespeare | LSTM | pendiente | pendiente | `results/exp_char_lstm.json` (corpus: "respaldo: codigo de dlcero", no es tiny Shakespeare) |
| Shakespeare | Transformer | pendiente | pendiente | `results/exp_char_transformer.json` (corpus: "respaldo: codigo de dlcero", no es tiny Shakespeare) |
| Shakespeare | RNN sin recorte | pendiente | pendiente | `results/exp_char_rnn_noclip.json` (falta) |

## Limitaciones

- **Velocidad (NumPy puro, solo CPU):**
  - MNIST: 60.1 s por epoca en promedio (min 59.6, max 60.8; 3 epocas) [`exp_cnn_mnist.json`, campo `history[i]["time_s"]`]
  - Fashion-MNIST: 60.5 s por epoca en promedio (min 59.3, max 62.4; 5 epocas) [`exp_cnn_fashion.json`, campo `history[i]["time_s"]`]
  - CIFAR-10: 34.4 s por epoca en promedio (min 33.0, max 37.5; 10 epocas, 20,000 ejemplos de entrenamiento) [`exp_cnn_cifar10.json`, campo `history[i]["time_s"]`]
- **Escala reducida en CIFAR-10:** se entrena con un subconjunto (campo `n_train` del JSON) y pocas epocas; la exactitud no es comparable con la de modelos entrenados con todo el conjunto.
- **Sin GPU:** toda la convolucion pasa por `im2col` y un producto de matrices en CPU; no hay nucleos fusionados ni paralelismo de GPU como en PyTorch.
- **Una sola semilla (0):** no se reportan barras de error entre semillas.

## Reproducir

```
python experiments/exp_cnn.py --dataset cifar10 --epochs 10 --n-train 20000 --download
python experiments/exp_cnn.py --dataset mnist --epochs 3 --download
python experiments/exp_cnn.py --dataset fashion --epochs 5 --download
python experiments/make_resultados_finales.py
```
