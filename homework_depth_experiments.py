import torch
from fully_connected_basics.datasets import get_mnist_loaders
from fully_connected_basics.datasets import get_cifar_loaders
from fully_connected_basics.models import FullyConnectedModel
from fully_connected_basics.trainer import train_model
from fully_connected_basics.utils import plot_training_history, count_parameters

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_mnist_loader, test_mnist_loader = get_mnist_loaders(batch_size=64)
train_cifar_loader, test_cifar_loader = get_cifar_loaders(batch_size=64)


layer = {"type": "linear", "size": 512}
relu = {"type": "relu"}
batch_norm = {"type": "batch_norm"}
drop_out = {"type": "dropout", "rate": 0.2}

layers_num = int(input("Количество скрытых слоев:"))
layers = [layer, batch_norm, relu, drop_out]*layers_num
print(layers)

if input("MNIST: "):
    model_mnist = FullyConnectedModel(
        input_size=784,
        num_classes=10,
        layers=layers
    ).to(device)
    print(f"Model parameters: {count_parameters(model_mnist)}")
    history = train_model(model_mnist, train_mnist_loader, test_mnist_loader, epochs=5, device=str(device))
    plot_training_history(history)

if input("CIFAR: "):
    model_cifar = FullyConnectedModel(
        input_size=3072,
        num_classes=10,
        layers=layers
    ).to(device)
    print(f"Model parameters: {count_parameters(model_cifar)}")
    history = train_model(model_cifar, train_cifar_loader, train_cifar_loader, epochs=5, device=str(device))
    plot_training_history(history)
