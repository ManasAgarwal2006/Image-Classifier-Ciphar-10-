"""
train.py — CIFAR-10 training entrypoint
========================================
Run from the project root:

    python train.py                          # defaults
    python train.py --epochs 100 --lr 3e-4  # custom hparams
    python train.py --no-aug                 # disable augmentation
    python train.py --amp                    # mixed-precision (GPU only)

After training, the best checkpoint is saved to ./checkpoints/best.pth
and training curves are plotted to ./outputs/history.png.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models import CIFAR10Net
from utils  import get_loaders, Trainer, plot_history


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CIFAR-10 CNN")

    # Data
    p.add_argument("--data-dir",    default="./data",        help="Dataset root")
    p.add_argument("--batch-size",  type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)

    # Augmentation
    aug = p.add_argument_group("augmentation")
    aug.add_argument("--no-aug",           action="store_true", help="Disable all augmentation")
    aug.add_argument("--no-hflip",         action="store_true")
    aug.add_argument("--no-crop",          action="store_true")
    aug.add_argument("--no-jitter",        action="store_true")
    aug.add_argument("--random-erasing",   action="store_true")

    # Optimiser / scheduler
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--patience",    type=int,   default=15,  help="Early-stop patience (0 = off)")

    # Hardware
    p.add_argument("--amp",         action="store_true", help="Automatic mixed precision")
    p.add_argument("--device",      default="auto",      help="cpu | cuda | auto")

    # I/O
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--output-dir",     default="./outputs")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Augmentation kwargs
    aug_kwargs: dict = {}
    if args.no_aug:
        aug_kwargs = dict(hflip=False, crop_padding=0, color_jitter=0.0)
    else:
        aug_kwargs = dict(
            hflip          = not args.no_hflip,
            crop_padding   = 0 if args.no_crop else 4,
            color_jitter   = 0.0 if args.no_jitter else 0.2,
            random_erasing = args.random_erasing,
        )

    # Data
    train_loader, val_loader = get_loaders(
        data_dir       = args.data_dir,
        batch_size     = args.batch_size,
        num_workers    = args.num_workers,
        pin_memory     = device.type == "cuda",
        **aug_kwargs,
    )
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # Model
    model = CIFAR10Net().to(device)
    print(f"Parameters: {model.count_parameters():,}")

    # Optimiser + scheduler
    optimizer = optim.Adam(
        model.parameters(),
        lr           = args.lr,
        weight_decay = args.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5,
    )

    # Trainer
    trainer = Trainer(
        model          = model,
        optimizer      = optimizer,
        criterion      = nn.CrossEntropyLoss(label_smoothing=0.1),
        scheduler      = scheduler,
        device         = device,
        checkpoint_dir = args.checkpoint_dir,
        use_amp        = args.amp,
        patience       = args.patience or None,
    )

    # Train
    history = trainer.fit(train_loader, val_loader, epochs=args.epochs)

    # Plot
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_history(history, save_to=out_dir / "history.png")


if __name__ == "__main__":
    main()
