"""
Visualisation Utilities
========================
Helpers for inspecting data, plotting training curves, and showing
per-class predictions.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from .data import denormalise

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def show_batch(loader: DataLoader, n: int = 32, save_to: str | Path | None = None) -> None:
    """
    Display (or save) a grid of n sample images from a DataLoader.
    The images are denormalised before display.
    """
    imgs, labels = next(iter(loader))
    imgs   = denormalise(imgs[:n])          # (n, C, H, W) in [0, 1]
    grid   = imgs.permute(0, 2, 3, 1).numpy()   # (n, H, W, C)
    cols   = min(8, n)
    rows   = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    axes      = np.array(axes).flatten()

    for ax, img, lbl in zip(axes, grid, labels.numpy()):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(CLASSES[lbl], fontsize=8)
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    plt.suptitle("Sample batch", fontsize=11, y=1.01)
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_to}")
    else:
        plt.show()
    plt.close()


def plot_history(
    history: dict[str, list[float]],
    save_to: str | Path | None = None,
) -> None:
    """
    Plot training / validation loss and accuracy curves from a history dict
    produced by Trainer.fit().
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Loss
    ax1.plot(epochs, history["train_loss"], label="Train loss",  color="#7F77DD")
    ax1.plot(epochs, history["val_loss"],   label="Val loss",    color="#D85A30", linestyle="--")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train acc", color="#1D9E75")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]],   label="Val acc",   color="#D85A30", linestyle="--")
    ax2.set_title("Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training history", fontsize=12)
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_to}")
    else:
        plt.show()
    plt.close()


@torch.no_grad()
def show_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n: int = 32,
    save_to: str | Path | None = None,
) -> None:
    """
    Show n predictions with ground truth. Correct = green border, wrong = red.
    """
    model.eval()
    imgs, labels = next(iter(loader))
    imgs_dev   = imgs[:n].to(device)
    logits     = model(imgs_dev)
    preds      = logits.argmax(1).cpu()
    probs      = torch.softmax(logits, dim=1).cpu()

    disp_imgs = denormalise(imgs[:n]).permute(0, 2, 3, 1).numpy()
    cols      = min(8, n)
    rows      = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.2))
    axes      = np.array(axes).flatten()

    for ax, img, pred, true, prob in zip(axes, disp_imgs, preds, labels[:n], probs):
        ax.imshow(np.clip(img, 0, 1))
        correct = pred.item() == true.item()
        color   = "#2ECC71" if correct else "#E74C3C"
        title   = f"{CLASSES[pred]}\n{prob[pred]:.0%}"
        ax.set_title(title, fontsize=7.5, color=color)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[n:]:
        ax.axis("off")

    plt.suptitle("Predictions  (green = correct, red = wrong)", fontsize=10, y=1.01)
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_to}")
    else:
        plt.show()
    plt.close()
