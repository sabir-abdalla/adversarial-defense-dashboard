from __future__ import annotations

import torch
from torch import nn

NUM_CLASSES = 10
INPUT_SIZE = 32

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _conv_block(channels_in: int, channels_out: int) -> nn.Sequential:
    """3x3 convolution -> batch norm -> ReLU, padding preserved."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


class SmallCifarCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        self.features = nn.Sequential(
            _conv_block(3, 24),
            nn.MaxPool2d(2),
            _conv_block(24, 48),
            _conv_block(48, 48),
            nn.MaxPool2d(2),
            _conv_block(48, 96),
            _conv_block(96, 96),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96 * 4 * 4, 192),
            nn.ReLU(inplace=True),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  
        x = (x - self.mean) / self.std
        return self.classifier(self.features(x))


def build_model(num_classes: int = NUM_CLASSES) -> SmallCifarCNN:
    return SmallCifarCNN(num_classes=num_classes)
