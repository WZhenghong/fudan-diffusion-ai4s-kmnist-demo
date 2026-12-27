"""Kuzushiji-MNIST (KMNIST) dataset loader and ancient-manuscript damage mask utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

# Official Kuzushiji-MNIST 10 classical hiragana character classes
KMNIST_CLASSES: Tuple[Tuple[int, str, str], ...] = (
    (0, "o", "お"),
    (1, "ki", "き"),
    (2, "su", "す"),
    (3, "tsu", "つ"),
    (4, "na", "な"),
    (5, "ha", "は"),
    (6, "ma", "ま"),
    (7, "ya", "や"),
    (8, "re", "れ"),
    (9, "wo", "を"),
)

KMNIST_LABELS_DISPLAY = [f"{idx}:{kana} ({romaji})" for idx, romaji, kana in KMNIST_CLASSES]
KMNIST_LABELS_SHORT = [f"{kana} ({romaji})" for _, romaji, kana in KMNIST_CLASSES]


class KMNISTDiffusionDataset(Dataset):
    """In-memory normalized KMNIST dataset returning float32 tensors in [-1, 1]."""

    _FAST_MIRRORS = [
        "https://hf-mirror.com/datasets/tanganke/kmnist/resolve/756d43e894032ce8838db8b32e7500c9c3b5d050/raw/",
        "https://huggingface.co/datasets/tanganke/kmnist/resolve/756d43e894032ce8838db8b32e7500c9c3b5d050/raw/",
        "http://codh.rois.ac.jp/kmnist/dataset/kmnist/",
    ]

    def __init__(self, root: str | Path = "./data", train: bool = True, download: bool = True) -> None:
        datasets.KMNIST.mirrors = self._FAST_MIRRORS
        raw = datasets.KMNIST(root=str(root), train=train, download=download)
        # Convert uint8 (N, 28, 28) -> float32 (N, 1, 28, 28) in [-1, 1] once for fast epochs
        self.images = (raw.data.float().unsqueeze(1) / 255.0) * 2.0 - 1.0
        self.labels = raw.targets.long()

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def get_kmnist_dataloaders(
    data_dir: str | Path = "./data",
    batch_size: int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and test DataLoaders for KMNIST."""
    train_ds = KMNISTDiffusionDataset(root=data_dir, train=True, download=True)
    test_ds = KMNISTDiffusionDataset(root=data_dir, train=False, download=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def make_one_hot(labels: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    """Convert integer class indices (B,) to float32 one-hot vectors (B, num_classes)."""
    return torch.nn.functional.one_hot(labels.long(), num_classes=num_classes).float()


def make_inpaint_mask(
    batch_size: int,
    height: int = 28,
    width: int = 28,
    mode: str = "right_half",
    device: torch.device | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Create binary inpainting mask M in {0, 1}: 1 = known region, 0 = damaged/missing region.

    Supported modes:
      - right_half: right 50% of the character is damaged
      - bottom_half: bottom 50% of the character is damaged
      - center_box: central 12x12 stroke region is missing
      - wormhole: 3 random circular/elliptical bookworm holes inside the character area
    """
    mask = torch.ones((batch_size, 1, height, width), dtype=torch.float32)

    if mode == "right_half":
        mask[:, :, :, width // 2 :] = 0.0
    elif mode == "bottom_half":
        mask[:, :, height // 2 :, :] = 0.0
    elif mode == "center_box":
        h0, h1 = height // 2 - 6, height // 2 + 6
        w0, w1 = width // 2 - 6, width // 2 + 6
        mask[:, :, h0:h1, w0:w1] = 0.0
    elif mode == "wormhole":
        gen = torch.Generator().manual_seed(seed)
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=torch.float32),
            torch.arange(width, dtype=torch.float32),
            indexing="ij",
        )
        for b in range(batch_size):
            n_holes = 3
            for _ in range(n_holes):
                cy = torch.randint(6, height - 6, (1,), generator=gen).item()
                cx = torch.randint(6, width - 6, (1,), generator=gen).item()
                ry = torch.empty(1).uniform_(3.2, 4.8, generator=gen).item()
                rx = torch.empty(1).uniform_(3.2, 4.8, generator=gen).item()
                hole = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
                mask[b, 0, hole] = 0.0
    else:
        raise ValueError(f"Unknown mask mode: {mode}")

    if device is not None:
        mask = mask.to(device)
    return mask
