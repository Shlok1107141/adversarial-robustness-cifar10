import os

import torch
import torch.nn as nn
import torchvision
from robustbench.utils import load_model

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616)


def resnet18_cifar():
    """ResNet-18 for 32x32 inputs (3x3 stem, no max-pool) that takes [0, 1] images and normalizes inside,
    the same input convention as the RobustBench models."""
    net = torchvision.models.resnet18(num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    net.maxpool = nn.Identity()

    class Normalized(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
            self.net = net

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    return Normalized()


def get_model(name, model_dir, device):
    own = os.path.join(model_dir, "own", f"{name}.pt")  # models trained by scripts/train.py
    if os.path.exists(own):
        model = resnet18_cifar()
        model.load_state_dict(torch.load(own, map_location="cpu"))
    else:
        model = load_model(model_name=name, model_dir=model_dir, dataset="cifar10", threat_model="Linf")
    return model.to(device).eval()  # eval mode: BatchNorm uses running stats, no dropout
