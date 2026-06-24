"""
evaluate.py — Load a checkpoint and evaluate on the test set
=============================================================

    python evaluate.py                                      # use ./checkpoints/best.pth
    python evaluate.py --checkpoint checkpoints/best.pth
    python evaluate.py --show-predictions                   
"""

import argparse

import torch

from models import CIFAR10Net
from utils  import get_loaders, evaluate, show_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate CIFAR-10 checkpoint")
    p.add_argument("--checkpoint",        default="./checkpoints/best.pth")
    p.add_argument("--data-dir",          default="./data")
    p.add_argument("--batch-size",        type=int, default=256)
    p.add_argument("--num-workers",       type=int, default=4)
    p.add_argument("--device",            default="auto")
    p.add_argument("--show-predictions",  action="store_true")
    p.add_argument("--save-predictions",  default=None,
                   help="Path to save prediction grid image")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    _, val_loader = get_loaders(
        data_dir    = args.data_dir,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        pin_memory  = device.type == "cuda",
    )

    model = CIFAR10Net().to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint — epoch {ckpt['epoch']}, saved val_acc {ckpt['val_acc']:.4f}")

    import torch.nn as nn
    loss, acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
    print(f"Test loss : {loss:.4f}")
    print(f"Test acc  : {acc * 100:.2f}%")

    if args.show_predictions or args.save_predictions:
        show_predictions(
            model, val_loader, device,
            n=32,
            save_to=args.save_predictions,
        )


if __name__ == "__main__":
    main()
