import torch
from fully_connected_basics.datasets import get_mnist_loaders
from fully_connected_basics.datasets import get_cifar_loaders
from fully_connected_basics.models import FullyConnectedModel
from fully_connected_basics.trainer import train_model
from fully_connected_basics.utils import plot_training_history, count_parameters
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_mnist_loader, test_mnist_loader = get_mnist_loaders(batch_size=64)
train_cifar_loader, test_cifar_loader = get_cifar_loaders(batch_size=64)


def get_layers(sizes, dropout_rate=0.2):
    layers = []
    for size in sizes:
        layers.extend([
            {"type": "linear", "size": size},
            {"type": "batch_norm"},
            {"type": "relu"},
            {"type": "dropout", "rate": dropout_rate},
        ])
    res = {
        "layers": layers,
        "sizes": sizes
    }
    return res

# layers_set = []
# layers_set.append(get_layers([64, 32, 16]))
# layers_set.append(get_layers([256, 128, 64]))
# layers_set.append(get_layers([1024, 512, 256]))
# layers_set.append(get_layers([2048, 1024, 512]))

layers_set = []
layers_set.append(get_layers([1024, 512, 256])) # сужение
layers_set.append(get_layers([512, 1024, 256])) # расширение с дальнейшим сужением
layers_set.append(get_layers([256, 1024, 512])) # сужение с дальнейшим расщирением
layers_set.append(get_layers([256, 256, 256])) # одна ширина
layers_set.append(get_layers([512, 512, 512])) # одна ширина
layers_set.append(get_layers([256, 512, 1024])) # расширение

def get_best_layers(layers_set):
    results = []
    for layers in layers_set:

        model_mnist = FullyConnectedModel(
            input_size=784,
            num_classes=10,
            layers=layers["layers"]
        ).to(device)

        print(f"Model parameters: {count_parameters(model_mnist)}")
        history = train_model(model_mnist, train_mnist_loader, test_mnist_loader, epochs=5, device=device)
        cur_acc = history["test_accs"][-1]

        results.append({
            "layers": layers["sizes"],
            "accuracy": cur_acc,
            "loss": history["test_losses"][-1]
        })

    results.sort(key=lambda item: item["accuracy"], reverse=True)
    return results

results = get_best_layers(layers_set)

best = results[0]
print(f"Best layers config: {best['layers']}")
print(f"Best accuracy: {best['accuracy']}")
print("All results (sorted):")
for r in results:
    print(f"  {r['layers']} -> {r['accuracy']:.4f}")

# Результаты
# Best layers config: [512, 512, 512]
# Best accuracy: 0.9823
# All results (sorted):
#   [512, 512, 512] -> 0.9823
#   [1024, 512, 256] -> 0.9822
#   [256, 1024, 512] -> 0.9813
#   [512, 1024, 256] -> 0.9810
#   [256, 512, 1024] -> 0.9809
#   [256, 256, 256] -> 0.9806

def plot_layers_heatmap(results):
    def _layer_name(r):
        for k in ("layer", "name", "layer_name", "id"):
            if k in r:
                return r[k]

    layer_names = [_layer_name(r) for r in results]
    accuracy = [r["accuracy"] for r in results]
    loss = [r["loss"] for r in results]

    data = np.array([accuracy, loss], dtype=float)

    ptp = np.ptp(data, axis=1, keepdims=True)
    norm = (data - data.min(axis=1, keepdims=True)) / np.where(ptp == 0, 1, ptp)

    fig, ax = plt.subplots(figsize=(max(6, len(layer_names) * 0.8), 2.5))
    sns.heatmap(
        norm,
        annot=data, fmt=".3f",
        xticklabels=layer_names, yticklabels=["accuracy", "loss"],
        cmap="viridis", cbar_kws={"label": "normalized"},
        ax=ax,
    )
    ax.set_title("Accuracy / Loss")
    fig.tight_layout()
    plt.show()
    return fig, ax

plot_layers_heatmap(results)