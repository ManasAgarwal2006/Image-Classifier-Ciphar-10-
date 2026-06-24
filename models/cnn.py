"""
CIFAR-10 CNN Model
==================
Two convolutional blocks followed by a fully-connected classifier head.
Each block: Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU → MaxPool2d → Dropout2d
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """A reusable conv-bn-relu-conv-bn-relu-pool-dropout block."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CIFAR10Net(nn.Module):
    """
    Lightweight CNN for CIFAR-10 (10-class image classification).

    Input:  (N, 3, 32, 32)
    Output: (N, 10)  — raw logits, pass through CrossEntropyLoss

    Architecture
    ------------
    Block 1:  3  → 32 channels,  32×32 → 16×16
    Block 2:  32 → 64 channels,  16×16 →  8×8
    FC head:  4096 → 512 → 10
    """

    CLASSES = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    def __init__(self, num_classes: int = 10, dropout_conv: float = 0.25,
                 dropout_fc: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3,  32, dropout=dropout_conv),
            ConvBlock(32, 64, dropout=dropout_conv),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_fc),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (class_indices, probabilities) for a batch."""
        self.eval()
        probs = torch.softmax(self(x), dim=1)
        return probs.argmax(dim=1), probs

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CIFAR10Net()
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    print(f"Output shape : {out.shape}")           # (4, 10)
    print(f"Parameters   : {model.count_parameters():,}")
