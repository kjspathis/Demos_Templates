"""
Model definitions for the GAN demo.

Implements a lightweight fully-connected generator and discriminator that work
with flattened MNIST digits. The architecture mirrors the classic GAN paper
setup and intentionally uses small networks to keep the training loop concise.
"""

from typing import Tuple

import torch
from torch import nn


class Generator(nn.Module):
    """
    Simple generator that maps latent vectors to 1x28x28 digit images.
    """

    def __init__(self, latent_dim: int, hidden_dims: Tuple[int, ...] = (128, 256, 512)):
        super().__init__()
        layers = []
        input_dim = latent_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 28 * 28))
        layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        img = self.model(z)
        return img.view(z.size(0), 1, 28, 28)


class Discriminator(nn.Module):
    """
    Simple discriminator that scores 1x28x28 digit images.
    """

    def __init__(self, hidden_dims: Tuple[int, ...] = (512, 256)):
        super().__init__()
        layers = []
        input_dim = 28 * 28
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        flat = img.view(img.size(0), -1)
        return self.model(flat)


def weights_init(module: nn.Module) -> None:
    """
    Apply the DCGAN weight initialization scheme in-place.
    """

    classname = module.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm1d") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


__all__ = ["Generator", "Discriminator", "weights_init"]
