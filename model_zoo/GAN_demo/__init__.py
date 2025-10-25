"""
End-to-end GAN training demo.

This package contains utilities for loading MNIST data, defining generator and
discriminator networks, and running a training loop to fit a vanilla GAN.
"""

from .data import get_dataloader
from .models import Discriminator, Generator, weights_init

__all__ = ["get_dataloader", "Generator", "Discriminator", "weights_init"]
