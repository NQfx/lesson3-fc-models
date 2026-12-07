import torch
from fully_connected_basics.datasets import get_mnist_loaders
from fully_connected_basics.datasets import get_cifar_loaders
from fully_connected_basics.models import FullyConnectedModel
from fully_connected_basics.trainer import train_model
from fully_connected_basics.utils import plot_training_history, count_parameters
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_mnist_loader, test_mnist_loader = get_mnist_loaders(batch_size=64)

def get_layers(sizes, dropout_rate=0.2, batch_norm=False, activation="relu", l2=0.0):
    layers = []
    for size in sizes:
        cur_layers = []
        cur_layers.append({"type": "linear", "size": size})
        if batch_norm:
            cur_layers.append({"type": "batch_norm"})
        cur_layers.append({"type": activation})
        if dropout_rate > 0:
            cur_layers.append({"type": "dropout", "rate": dropout_rate})
        layers.extend(cur_layers)

    res = {
        "layers": layers,
        "sizes": sizes,
        "drop_out": dropout_rate,
        "batch_norm": batch_norm,
        "activation": activation,
        "l2":l2
    }
    return res

sizes = [1024, 512, 256]

layers_set = []
layers_set.append(get_layers(sizes, dropout_rate=0, batch_norm=False))

layers_set.append(get_layers(sizes, dropout_rate=0.1, batch_norm=False))
layers_set.append(get_layers(sizes, dropout_rate=0.3, batch_norm=False))
layers_set.append(get_layers(sizes, dropout_rate=0.5, batch_norm=False))

layers_set.append(get_layers(sizes, dropout_rate=0, batch_norm=True))
layers_set.append(get_layers(sizes, dropout_rate=0.3, batch_norm=True))

layers_set.append(get_layers(sizes, dropout_rate=0.3, batch_norm=True, l2=0.0001))

def get_best_layers(layers_set):
    results = []
    for layers in layers_set:
        model_mnist = FullyConnectedModel(
            input_size=784,
            num_classes=10,
            layers=layers["layers"]
        ).to(device)

        print(f"Model parameters: {count_parameters(model_mnist)}")
        history = train_model(
            model_mnist, train_mnist_loader, test_mnist_loader,
            epochs=5, device=str(device), weight_decay=layers["l2"],
        )
        cur_acc = history["test_accs"][-1]

        results.append({
            "layers": layers["sizes"],
            "dropout": layers["drop_out"],
            "batch_norm": layers["batch_norm"],
            "l2": layers["l2"],
            "activation": layers["activation"],
            "accuracy": cur_acc,
            "loss": history["test_losses"][-1],
            "model": model_mnist
        })

    results.sort(key=lambda item: item["accuracy"], reverse=True)
    return results


def print_results_table(results):
    header = (
        f"{'#':>2} | {'sizes':<18} | {'dropout':>7} | {'batch_norm':>10} | "
        f"{'l2':>6} | {'act':<8} | {'acc':>8} | {'loss':>8}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for i, r in enumerate(results, 1):
        print(
            f"{i:>2} | {str(r['layers']):<18} | {r['dropout']:>7} | "
            f"{str(r['batch_norm']):>10} | {r['l2']:>6} | {r['activation']:<8} | "
            f"{r['accuracy']:>8.4f} | {r['loss']:>8.4f}"
        )
    print(sep)

def hidden_layer_stats(model: nn.Module, percentiles=(0.05, 0.95)):
    w = torch.cat([
        m.weight.detach().flatten().cpu()
        for m in model.modules() if isinstance(m, nn.Linear)
    ])
    lo, hi = torch.quantile(w, torch.tensor(percentiles))
    return {
        "mean": w.mean().item(),
        "variance": w.var(unbiased=False).item(),
        "std": w.std(unbiased=False).item(),
        "min": w.min().item(),
        "max": w.max().item(),
        "p_lo": lo.item(),
        "p_hi": hi.item(),
    }

def print_hidden_layer_stats(result):
    stats = hidden_layer_stats(result["model"])
    header = f"{'metric':<14} | {'value':>12}"
    sep = "-" * len(header)
    print(f"dropout={result['dropout']} batch_norm={result['batch_norm']} "
          f"l2={result['l2']} act={result['activation']} acc={result['accuracy']:.4f}")
    print(sep)
    print(header)
    print(sep)
    for k, v in stats.items():
        val = f"{v:>12.6f}" if isinstance(v, float) else f"{v:>12}"
        print(f"{k:<14} | {val}")
    print(sep)


results = get_best_layers(layers_set)
print_results_table(results)

for i, r in enumerate(results):
    print(
        f"{'#':>2} | {'sizes':<18} | {'dropout':>7} | {'batch_norm':>10} | "
        f"{'l2':>6} | {'act':<8} | {'acc':>8} | {'loss':>8}"
    )
    print(
            f"{i:>2} | {str(r['layers']):<18} | {r['dropout']:>7} | "
            f"{str(r['batch_norm']):>10} | {r['l2']:>6} | {r['activation']:<8} | "
            f"{r['accuracy']:>8.4f} | {r['loss']:>8.4f}"
        )
    print_hidden_layer_stats(r)

