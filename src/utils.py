"""Utility helpers for device management, reproducibility, and visualization."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available torch device (cuda -> mps -> cpu)."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerator kernels for accurate wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_matplotlib_style() -> None:
    """Configure publication-grade Matplotlib styling with CJK & Hiragana support."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "PingFang SC",
                "Hiragino Sans GB",
                "Hiragino Sans",
                "Songti SC",
                "Arial Unicode MS",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def denorm_images(x: torch.Tensor) -> torch.Tensor:
    """Map images from [-1, 1] back to [0, 1]."""
    return ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)


def save_image_grid(
    images: torch.Tensor,
    save_path: str | Path,
    nrow: int = 10,
    title: str | None = None,
    col_labels: Sequence[str] | None = None,
    row_labels: Sequence[str] | None = None,
    invert_ink: bool = True,
    dpi: int = 300,
) -> None:
    """Save a batch of (N, 1, H, W) images in [-1, 1] as a clean annotated grid."""
    setup_matplotlib_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    imgs = denorm_images(images.detach().cpu()).numpy()
    n = imgs.shape[0]
    ncols = min(nrow, n)
    nrows = (n + ncols - 1) // ncols

    fig_w = max(4.0, ncols * 0.85)
    fig_h = max(2.2, nrows * 0.85 + (0.55 if title else 0.25))
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)

    cmap = "gray_r" if invert_ink else "gray"
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx < n:
            ax.imshow(imgs[idx, 0], cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.6)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

        if r == 0 and col_labels is not None and c < len(col_labels):
            ax.set_title(col_labels[c], fontsize=9.5, pad=4)
        if c == 0 and row_labels is not None and r < len(row_labels):
            ax.set_ylabel(
                row_labels[r],
                fontsize=9.5,
                rotation=0,
                ha="right",
                va="center",
                labelpad=8,
            )

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)

    plt.tight_layout(rect=(0, 0, 1, 0.94 if title else 1.0))
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
