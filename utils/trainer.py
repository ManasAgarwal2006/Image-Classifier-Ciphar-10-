"""
Training Engine
===============
train_epoch() and evaluate() functions plus a Trainer class that wires
together the full training loop with logging, checkpointing, and early
stopping.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader


# ── Low-level epoch functions ─────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> tuple[float, float]:
    """
    Run one training epoch.

    Returns
    -------
    (avg_loss, accuracy)  — averaged over the full dataset.
    """
    model.train()
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(imgs)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        bs           = imgs.size(0)
        total_loss  += loss.item() * bs
        correct     += (logits.detach().argmax(1) == labels).sum().item()
        total       += bs

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate on a DataLoader.

    Returns
    -------
    (avg_loss, accuracy)
    """
    model.eval()
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits     = model(imgs)
        loss       = criterion(logits, labels)
        bs         = imgs.size(0)
        total_loss += loss.item() * bs
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += bs

    return total_loss / total, correct / total


# ── High-level Trainer ────────────────────────────────────────────────────────

class Trainer:
    """
    Orchestrates the full training loop.

    Parameters
    ----------
    model            : The neural network.
    optimizer        : e.g. torch.optim.Adam(...)
    criterion        : Loss function, typically nn.CrossEntropyLoss().
    scheduler        : LR scheduler (stepped every epoch, after optimiser).
    device           : Target device.
    checkpoint_dir   : Where to save best-model checkpoints.
    use_amp          : Enable automatic mixed precision (GPU only).
    patience         : Early-stop after this many epochs with no val improvement.
                       Set to None to disable.
    log_fn           : Optional callable(str) for custom logging; defaults to print.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        scheduler: _LRScheduler | None = None,
        device: torch.device | None = None,
        checkpoint_dir: str | Path = "./checkpoints",
        use_amp: bool = False,
        patience: int | None = 10,
        log_fn: Callable[[str], None] | None = None,
    ):
        self.model          = model
        self.optimizer      = optimizer
        self.criterion      = criterion
        self.scheduler      = scheduler
        self.device         = device or torch.device("cpu")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.patience       = patience
        self.log            = log_fn or print

        self.scaler = (
            torch.cuda.amp.GradScaler()
            if use_amp and self.device.type == "cuda"
            else None
        )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.history: dict[str, list[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
            "lr":         [],
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs: int = 50,
    ) -> dict[str, list[float]]:
        """
        Train for `epochs` epochs and return the history dict.
        Best checkpoint is saved to checkpoint_dir/best.pth.
        """
        best_val_acc   = 0.0
        epochs_no_impr = 0

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()

            tr_loss, tr_acc = train_epoch(
                self.model, train_loader, self.optimizer,
                self.criterion, self.device, self.scaler,
            )
            vl_loss, vl_acc = evaluate(
                self.model, val_loader, self.criterion, self.device,
            )

            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            # Record history
            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(vl_loss)
            self.history["val_acc"].append(vl_acc)
            self.history["lr"].append(current_lr)

            elapsed = time.perf_counter() - t0
            self.log(
                f"Epoch {epoch:03d}/{epochs}  "
                f"train loss {tr_loss:.4f}  acc {tr_acc:.3f}  |  "
                f"val loss {vl_loss:.4f}  acc {vl_acc:.3f}  |  "
                f"lr {current_lr:.2e}  [{elapsed:.1f}s]"
            )

            # Checkpoint if improved
            if vl_acc > best_val_acc:
                best_val_acc   = vl_acc
                epochs_no_impr = 0
                self._save_checkpoint("best.pth", epoch, vl_acc)
                self.log(f"  ✓ New best val acc: {vl_acc:.4f} — checkpoint saved.")
            else:
                epochs_no_impr += 1
                if self.patience and epochs_no_impr >= self.patience:
                    self.log(f"  Early stopping triggered (no improvement for {self.patience} epochs).")
                    break

        self.log(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
        return self.history

    def load_best(self) -> None:
        """Load the best checkpoint back into self.model."""
        path = self.checkpoint_dir / "best.pth"
        if not path.exists():
            raise FileNotFoundError(f"No checkpoint found at {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.log(f"Loaded best checkpoint (epoch {ckpt['epoch']}, val_acc {ckpt['val_acc']:.4f})")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _save_checkpoint(self, filename: str, epoch: int, val_acc: float) -> None:
        torch.save(
            {
                "epoch":       epoch,
                "val_acc":     val_acc,
                "model_state": self.model.state_dict(),
                "optim_state": self.optimizer.state_dict(),
            },
            self.checkpoint_dir / filename,
        )
