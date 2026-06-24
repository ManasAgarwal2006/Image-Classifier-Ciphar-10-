"""
Data Loading & Augmentation
============================
CIFAR-10 dataset helpers with train/val transforms and a convenience
function that returns ready-to-use DataLoaders.

CIFAR-10 channel statistics (computed over the full training set):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ── Per-channel mean / std ────────────────────────────────────────────────────
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def get_train_transform(
    *,
    hflip: bool = True,
    crop_padding: int = 4,
    color_jitter: float = 0.2,
    random_erasing: bool = False,
) -> transforms.Compose:
    """
    Build training-time augmentation pipeline.

    Parameters
    ----------
    hflip          : Random horizontal flip (p=0.5).
    crop_padding   : Padding before random 32×32 crop.
    color_jitter   : Strength for brightness/contrast/saturation jitter.
                     Set to 0 to disable.
    random_erasing : Randomly zero-out a rectangle patch (Cutout-style).
    """
    tf_list = []

    if hflip:
        tf_list.append(transforms.RandomHorizontalFlip())

    if crop_padding > 0:
        tf_list.append(transforms.RandomCrop(32, padding=crop_padding))

    if color_jitter > 0:
        tf_list.append(
            transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
            )
        )

    tf_list += [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]

    if random_erasing:
        tf_list.append(transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)))

    return transforms.Compose(tf_list)


def get_val_transform() -> transforms.Compose:
    """Minimal val/test pipeline — just tensor conversion and normalisation."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_loaders(
    data_dir: str | Path = "./data",
    batch_size: int = 128,
    val_batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = True,
    val_split: float | None = None,
    **train_transform_kwargs,
) -> tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 and return (train_loader, val_loader).

    Parameters
    ----------
    data_dir           : Directory to store / load the dataset.
    batch_size         : Mini-batch size for training.
    val_batch_size     : Mini-batch size for validation (larger = faster).
    num_workers        : DataLoader worker processes.
    pin_memory         : Pin host memory for faster GPU transfers.
    val_split          : If given (0–1), carve a fraction off the training
                         set as a validation set instead of using the
                         official test split.
    **train_transform_kwargs : Forwarded to get_train_transform().
    """
    data_dir = Path(data_dir)

    train_transform = get_train_transform(**train_transform_kwargs)
    val_transform   = get_val_transform()

    if val_split is not None:
        # Use a held-out slice of the training data
        full_train = datasets.CIFAR10(data_dir, train=True,
                                      download=True, transform=train_transform)
        n_val  = int(len(full_train) * val_split)
        n_train = len(full_train) - n_val
        train_ds, val_ds = random_split(
            full_train, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        # Apply val transform to the validation slice
        val_ds.dataset = datasets.CIFAR10(data_dir, train=True,
                                          download=False, transform=val_transform)
    else:
        train_ds = datasets.CIFAR10(data_dir, train=True,
                                    download=True, transform=train_transform)
        val_ds   = datasets.CIFAR10(data_dir, train=False,
                                    download=True, transform=val_transform)

    loader_kwargs = dict(num_workers=num_workers, pin_memory=pin_memory)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=val_batch_size,
                              shuffle=False, **loader_kwargs)

    return train_loader, val_loader


def denormalise(tensor: torch.Tensor) -> torch.Tensor:
    """
    Reverse Normalize() so a tensor can be visualised with matplotlib.
    tensor shape: (C, H, W) or (N, C, H, W)
    """
    mean = torch.tensor(CIFAR10_MEAN, device=tensor.device)
    std  = torch.tensor(CIFAR10_STD,  device=tensor.device)
    if tensor.dim() == 4:
        mean = mean[None, :, None, None]
        std  = std[ None, :, None, None]
    else:
        mean = mean[:, None, None]
        std  = std[ :, None, None]
    return (tensor * std + mean).clamp(0, 1)
