# CIFAR-10 Image Classifier — PyTorch

A clean, well-structured PyTorch project for CIFAR-10 classification, covering:

- **CNNs** — two convolutional blocks with BatchNorm and Dropout
- **Data augmentation** — configurable transforms pipeline
- **Training loops** — modular epoch functions + a full Trainer class
- **Checkpointing** — saves best model automatically
- **Early stopping** — configurable patience
- **Mixed precision** — optional AMP support
- **Visualisation** — batch preview, training curves, prediction grid

Expected val accuracy: **~88–91%** after 50 epochs with default settings.

---

## Project structure

```
cifar10_project/
├── models/
│   ├── __init__.py
│   └── cnn.py            # CIFAR10Net architecture
├── utils/
│   ├── __init__.py
│   ├── data.py           # Transforms, DataLoaders
│   ├── trainer.py        # train_epoch, evaluate, Trainer
│   └── visualise.py      # show_batch, plot_history, show_predictions
├── data/                 # Auto-downloaded by torchvision
├── checkpoints/          # best.pth saved here
├── outputs/              # history.png saved here
├── train.py              # Training entrypoint
├── evaluate.py           # Evaluation / inference
├── requirements.txt
└── README.md
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train with defaults (50 epochs, lr=1e-3, all augmentations on)
python train.py

# 3. Evaluate best checkpoint
python evaluate.py

# 4. Visualise predictions
python evaluate.py --show-predictions
```

---

## Training options

```bash
python train.py --help

# Common overrides:
python train.py --epochs 100 --lr 3e-4
python train.py --no-aug                  # disable all augmentation
python train.py --random-erasing          # add RandomErasing on top of defaults
python train.py --amp                     # mixed-precision (CUDA only)
python train.py --patience 0              # disable early stopping
```

---

## Architecture

```
Input  (3 × 32 × 32)
  │
  ├─ ConvBlock 1
  │    Conv2d(3→32, 3×3) → BN → ReLU
  │    Conv2d(32→32, 3×3) → BN → ReLU
  │    MaxPool2d(2×2) → Dropout2d(0.25)
  │    Output: 32 × 16 × 16
  │
  ├─ ConvBlock 2
  │    Conv2d(32→64, 3×3) → BN → ReLU
  │    Conv2d(64→64, 3×3) → BN → ReLU
  │    MaxPool2d(2×2) → Dropout2d(0.25)
  │    Output: 64 × 8 × 8
  │
  └─ Classifier head
       Flatten → Linear(4096→512) → BN → ReLU → Dropout(0.5)
       Linear(512→10)
```

~1.2 M parameters.

---

## Data augmentation

Default pipeline for training:

| Transform | Parameters | Effect |
|-----------|-----------|--------|
| `RandomHorizontalFlip` | p=0.5 | Left-right symmetry |
| `RandomCrop` | size=32, padding=4 | Translation invariance |
| `ColorJitter` | b/c/s ±0.2 | Lighting robustness |
| `Normalize` | CIFAR-10 mean/std | Zero-mean unit-variance |

Optional extras: `--random-erasing` (Cutout-style occlusion robustness).

---

## Training details

| Hyperparameter | Default |
|----------------|---------|
| Optimiser | Adam |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR schedule | CosineAnnealingLR (η_min=1e-5) |
| Loss | CrossEntropyLoss (label_smoothing=0.1) |
| Batch size | 128 |
| Early stopping | patience=15 |

---

## Extending this project

- **Deeper model**: swap `CIFAR10Net` for a ResNet-18 from `torchvision.models`
- **Better aug**: add `AutoAugment(policy=AutoAugmentPolicy.CIFAR10)`
- **Cosine warmup**: replace `CosineAnnealingLR` with `OneCycleLR`
- **Per-class metrics**: use `torchmetrics.Accuracy(average='none', num_classes=10)`
