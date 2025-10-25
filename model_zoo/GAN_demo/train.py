"""
Train a vanilla GAN on MNIST digits.

Example:
    python -m model_zoo.GAN_demo.train \
        --data-dir ./data \
        --epochs 20 \
        --batch-size 128 \
        --sample-dir ./samples
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torchvision.utils import save_image

from .data import get_dataloader
from .models import Discriminator, Generator, weights_init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a vanilla GAN on MNIST.")
    parser.add_argument("--data-dir", type=str, default="./data", help="dataset root directory")
    parser.add_argument("--epochs", type=int, default=20, help="number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="size of each training batch")
    parser.add_argument("--latent-dim", type=int, default=100, help="dimension of the latent vector")
    parser.add_argument("--lr", type=float, default=2e-4, help="learning rate for both optimizers")
    parser.add_argument("--beta1", type=float, default=0.5, help="beta1 for Adam optimizers")
    parser.add_argument("--beta2", type=float, default=0.999, help="beta2 for Adam optimizers")
    parser.add_argument("--num-workers", type=int, default=4, help="data loader worker processes")
    parser.add_argument("--sample-dir", type=str, default="", help="directory for generated sample grids")
    parser.add_argument("--checkpoint-dir", type=str, default="", help="directory for saving generator checkpoints")
    parser.add_argument("--device", type=str, default="", help="override autodetected device, e.g. cpu or cuda:0")
    parser.add_argument("--no-cuda", action="store_true", help="force training on CPU even if CUDA is available")
    parser.add_argument("--log-interval", type=int, default=100, help="batches between training logs")
    return parser.parse_args()


def prepare_device(requested_device: str, no_cuda: bool) -> torch.device:
    if requested_device:
        return torch.device(requested_device)

    if no_cuda:
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_samples(samples: torch.Tensor, sample_dir: Path, step: int) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    grid_path = sample_dir / f"sample_{step:07d}.png"
    # Rescale from [-1, 1] to [0, 1]
    save_image(samples, str(grid_path), normalize=True, value_range=(-1, 1))


def save_checkpoint(generator: Generator, checkpoint_dir: Path, epoch: int) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"generator_epoch_{epoch:03d}.pt"
    torch.save(generator.state_dict(), checkpoint_path)


def train() -> None:
    args = parse_args()
    device = prepare_device(args.device, args.no_cuda)

    dataloader = get_dataloader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    generator = Generator(latent_dim=args.latent_dim).to(device)
    discriminator = Discriminator().to(device)

    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    step = 0
    fixed_noise = torch.randn(64, args.latent_dim, device=device)
    sample_dir = Path(args.sample_dir) if args.sample_dir else None
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None

    for epoch in range(1, args.epochs + 1):
        for batch_idx, (real_imgs, _) in enumerate(dataloader, start=1):
            real_imgs = real_imgs.to(device)
            batch_size = real_imgs.size(0)

            valid = torch.ones(batch_size, 1, device=device)
            fake = torch.zeros(batch_size, 1, device=device)

            # Train Generator: maximize log(D(G(z)))
            optimizer_g.zero_grad()
            z = torch.randn(batch_size, args.latent_dim, device=device)
            generated_imgs = generator(z)
            g_loss = criterion(discriminator(generated_imgs), valid)
            g_loss.backward()
            optimizer_g.step()

            # Train Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            optimizer_d.zero_grad()
            real_loss = criterion(discriminator(real_imgs), valid)
            fake_loss = criterion(discriminator(generated_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) * 0.5
            d_loss.backward()
            optimizer_d.step()

            if step % args.log_interval == 0:
                print(
                    f"Epoch [{epoch}/{args.epochs}] "
                    f"Step [{batch_idx}/{len(dataloader)}] "
                    f"D Loss: {d_loss.item():.4f} "
                    f"G Loss: {g_loss.item():.4f}"
                )

            if sample_dir is not None and step % args.log_interval == 0:
                with torch.no_grad():
                    samples = generator(fixed_noise).cpu()
                save_samples(samples, sample_dir, step)

            step += 1

        if checkpoint_dir is not None:
            save_checkpoint(generator, checkpoint_dir, epoch)


if __name__ == "__main__":
    train()
