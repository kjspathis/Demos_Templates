## GAN Demo

This demo shows a compact, end-to-end pipeline for training a vanilla Generative Adversarial Network (GAN) on the MNIST dataset using PyTorch. It covers:

- Preparing and normalizing the dataset (`data.py`)
- Defining the generator and discriminator (`models.py`)
- Running the adversarial training loop (`train.py`)

### Quickstart

```bash
python -m model_zoo.GAN_demo.train \
  --data-dir ./data \
  --epochs 20 \
  --batch-size 128 \
  --sample-dir ./samples \
  --checkpoint-dir ./checkpoints
```

### Files

- `data.py` – Builds an MNIST dataloader with standard preprocessing.
- `models.py` – Contains lightweight fully-connected generator and discriminator modules.
- `train.py` – Orchestrates the training loop, logging, sample generation, and checkpointing.

You can tweak hyperparameters such as the latent dimension, learning rate, and optimization settings via command-line flags. Generated sample grids and checkpoints will be written to the folders you provide.
