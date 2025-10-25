"""
Data loading utilities for the GAN demo.

This module exposes a single helper, `get_dataloader`, that downloads the
MNIST dataset and returns a torch DataLoader ready for training.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloader(
    data_dir: str,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    download: bool = True,
) -> DataLoader:
    """
    Build the dataloader used for training the GAN.

    Args:
        data_dir: Directory where the MNIST dataset will be stored.
        batch_size: Number of samples per batch.
        num_workers: Worker processes used for background data loading.
        pin_memory: Enable pinned memory to speed up host to GPU transfers.
        download: Whether to download the dataset if it is missing.

    Returns:
        A PyTorch DataLoader yielding normalized MNIST digits.
    """

    root = Path(data_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    dataset = datasets.MNIST(
        root=str(root),
        train=True,
        transform=transform,
        download=download,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


__all__ = ["get_dataloader"]
