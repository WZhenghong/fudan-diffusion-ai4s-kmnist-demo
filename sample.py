"""Inference & visualization CLI for Kuzushiji-MNIST Conditional Diffusion Model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import (
    KMNIST_CLASSES,
    KMNIST_LABELS_SHORT,
    KMNISTDiffusionDataset,
    make_inpaint_mask,
    make_one_hot,
)
from src.diffusion import GaussianDiffusion
from src.model import ConditionalUnet
from src.utils import (
    denorm_images,
    get_device,
    save_image_grid,
    set_seed,
    setup_matplotlib_style,
    synchronize_device,
)


def load_diffusion_checkpoint(
    weights_path: str | Path,
    device: torch.device,
) -> Tuple[ConditionalUnet, GaussianDiffusion, Dict[str, Any]]:
    """Load a self-describing diffusion checkpoint safely using weights_only=True."""
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    model = ConditionalUnet(
        in_channels=int(cfg.get("in_channels", 1)),
        n_feat=int(cfg["n_feat"]),
        num_classes=int(cfg.get("num_classes", 10)),
        cond_dim=int(cfg.get("cond_dim", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    diffusion = GaussianDiffusion(
        timesteps=int(cfg["timesteps"]),
        schedule=str(cfg["schedule"]),
        num_classes=int(cfg.get("num_classes", 10)),
    ).to(device)
    diffusion.eval()
    return model, diffusion, ckpt


def render_damaged_rgb(img_01: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Render intact strokes as black ink on white paper, and damaged mask as warm vermilion tint."""
    ink = 1.0 - img_01  # white paper (1.0), black ink (0.0)
    rgb = np.stack([ink, ink, ink], axis=-1)
    damaged = mask_01 < 0.5
    # Soft terracotta/parchment tint to clearly indicate missing manuscript region
    rgb[damaged, 0] = 0.96
    rgb[damaged, 1] = 0.80
    rgb[damaged, 2] = 0.76
    return rgb


def run_grid_mode(
    model: ConditionalUnet,
    diffusion: GaussianDiffusion,
    device: torch.device,
    sampler: str,
    steps: int,
    cfg_scale: float,
    n_per_class: int,
    out_path: str | Path,
    seed: int,
) -> None:
    set_seed(seed)
    labels = torch.arange(10).repeat(n_per_class)
    c = make_one_hot(labels, num_classes=10).to(device)
    shape = (labels.shape[0], 1, 28, 28)

    synchronize_device(device)
    t0 = time.perf_counter()
    if sampler == "ddpm":
        imgs = diffusion.sample_ddpm(model, shape=shape, c=c, cfg_scale=cfg_scale)
    else:
        imgs = diffusion.sample_ddim(model, shape=shape, c=c, steps=steps, eta=0.0, cfg_scale=cfg_scale)
    synchronize_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    title = (
        f"KMNIST 古籍草书条件生成 | {sampler.upper()} "
        f"({diffusion.timesteps if sampler == 'ddpm' else steps} 步, CFG w={cfg_scale:.1f})"
    )
    row_labels = [f"样本 #{i + 1}" for i in range(n_per_class)]
    save_image_grid(imgs, out_path, nrow=10, title=title, col_labels=KMNIST_LABELS_SHORT, row_labels=row_labels)
    print(f"[Sample:grid] Generated {shape[0]} images in {elapsed_ms:.1f} ms -> {out_path}")


def run_interpolate_mode(
    model: ConditionalUnet,
    diffusion: GaussianDiffusion,
    device: torch.device,
    cls_a: int,
    cls_b: int,
    interp_steps: int,
    n_rows: int,
    steps: int,
    cfg_scale: float,
    out_path: str | Path,
    seed: int,
) -> None:
    set_seed(seed)
    alphas = np.linspace(0.0, 1.0, interp_steps)
    e_a = make_one_hot(torch.tensor([cls_a]), num_classes=10)[0]
    e_b = make_one_hot(torch.tensor([cls_b]), num_classes=10)[0]

    # Share the same initial Gaussian noise across each row so only condition changes
    row_noises = torch.randn((n_rows, 1, 28, 28))
    x_init = row_noises.repeat_interleave(interp_steps, dim=0)
    conds = torch.stack([(1.0 - a) * e_a + a * e_b for a in alphas], dim=0).float()
    c_all = conds.repeat(n_rows, 1)

    synchronize_device(device)
    t0 = time.perf_counter()
    imgs = diffusion.sample_ddim(
        model,
        shape=x_init.shape,
        c=c_all,
        steps=steps,
        eta=0.0,
        cfg_scale=cfg_scale,
        x_init=x_init,
    )
    synchronize_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    _, rom_a, kana_a = KMNIST_CLASSES[cls_a]
    _, rom_b, kana_b = KMNIST_CLASSES[cls_b]
    col_labels = [f"α={a:.2f}" for a in alphas]
    row_labels = [f"噪声 #{i + 1}" for i in range(n_rows)]
    title = f"草书笔画语义插值：{kana_a}({rom_a}) → {kana_b}({rom_b})  [DDIM-{steps}步, CFG w={cfg_scale:.1f}]"
    save_image_grid(imgs, out_path, nrow=interp_steps, title=title, col_labels=col_labels, row_labels=row_labels)
    print(f"[Sample:interpolate] Generated {imgs.shape[0]} images in {elapsed_ms:.1f} ms -> {out_path}")


def run_inpaint_mode(
    model: ConditionalUnet,
    diffusion: GaussianDiffusion,
    device: torch.device,
    mask_type: str,
    cfg_scale: float,
    resample_steps: int,
    data_dir: str | Path,
    out_path: str | Path,
    seed: int,
) -> None:
    setup_matplotlib_style()
    set_seed(seed)
    test_ds = KMNISTDiffusionDataset(root=data_dir, train=False, download=True)

    # Pick one clear real test glyph per class (0..9)
    chosen_imgs = []
    chosen_labels = []
    for cls_idx in range(10):
        indices = torch.where(test_ds.labels == cls_idx)[0]
        chosen_imgs.append(test_ds.images[indices[2]])
        chosen_labels.append(cls_idx)

    x_ref = torch.stack(chosen_imgs, dim=0).to(device)
    labels = torch.tensor(chosen_labels, dtype=torch.long, device=device)
    c = make_one_hot(labels, num_classes=10).to(device)
    mask = make_inpaint_mask(10, mode=mask_type, device=device, seed=seed)

    x_init = torch.randn_like(x_ref)
    synchronize_device(device)
    t0 = time.perf_counter()
    restored_uncond = diffusion.sample_inpaint(
        model, x_ref=x_ref, mask=mask, c=None, cfg_scale=0.0, resample_steps=resample_steps, x_init=x_init
    )
    restored_cond = diffusion.sample_inpaint(
        model, x_ref=x_ref, mask=mask, c=c, cfg_scale=cfg_scale, resample_steps=resample_steps, x_init=x_init
    )
    synchronize_device(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ref_01 = denorm_images(x_ref.cpu()).numpy()
    mask_np = mask.cpu().numpy()
    uncond_01 = denorm_images(restored_uncond.cpu()).numpy()
    cond_01 = denorm_images(restored_cond.cpu()).numpy()

    fig, axes = plt.subplots(4, 10, figsize=(10.2, 4.7))
    row_titles = ["原始古籍真值", "残损掩码输入", "无条件修复", f"条件引导修复\n(w={cfg_scale:.1f})"]

    for col in range(10):
        axes[0, col].imshow(ref_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axes[1, col].imshow(render_damaged_rgb(ref_01[col, 0], mask_np[col, 0]), interpolation="nearest")
        axes[2, col].imshow(uncond_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axes[3, col].imshow(cond_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axes[0, col].set_title(KMNIST_LABELS_SHORT[col], fontsize=9.5, pad=4)

        for row in range(4):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.6)
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=9.5, rotation=0, ha="right", va="center", labelpad=8)

    mask_cn = {
        "right_half": "右半残缺",
        "bottom_half": "下半漫漶",
        "wormhole": "随机虫蛀",
        "center_box": "中心墨损",
    }.get(mask_type, mask_type)
    fig.suptitle(f"古籍残损字迹扩散修复演示（{mask_cn}，RePaint U={resample_steps}）", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0.06, 0, 1, 0.94))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Sample:inpaint] Restored 10 glyphs ({mask_type}) in {elapsed_ms:.1f} ms -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample / Interpolate / Inpaint with trained KMNIST Diffusion Model.")
    parser.add_argument("--weights", type=str, default="weights/kmnist_ddpm_best.pth", help="Path to .pth checkpoint")
    parser.add_argument("--mode", type=str, choices=["grid", "interpolate", "inpaint"], default="grid")
    parser.add_argument("--sampler", type=str, choices=["ddpm", "ddim"], default="ddim")
    parser.add_argument("--steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--cfg", type=float, default=2.0, help="Classifier-free guidance scale w")
    parser.add_argument("--n_per_class", type=int, default=4, help="Samples per class in grid mode")
    parser.add_argument("--cls_a", type=int, default=0, help="Start class index for interpolate mode")
    parser.add_argument("--cls_b", type=int, default=6, help="End class index for interpolate mode")
    parser.add_argument("--interp_steps", type=int, default=9, help="Interpolation steps")
    parser.add_argument("--mask_type", type=str, choices=["right_half", "bottom_half", "wormhole", "center_box"], default="wormhole")
    parser.add_argument("--resample_steps", type=int, default=3, help="RePaint harmonization steps U")
    parser.add_argument("--data_dir", type=str, default="./data", help="Dataset directory (used by inpaint mode)")
    parser.add_argument("--out", type=str, default="outputs/sample_output.png", help="Output figure path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    args = parser.parse_args()

    device = get_device(args.device)
    model, diffusion, _ = load_diffusion_checkpoint(args.weights, device)

    if args.mode == "grid":
        run_grid_mode(
            model, diffusion, device,
            sampler=args.sampler, steps=args.steps, cfg_scale=args.cfg,
            n_per_class=args.n_per_class, out_path=args.out, seed=args.seed,
        )
    elif args.mode == "interpolate":
        run_interpolate_mode(
            model, diffusion, device,
            cls_a=args.cls_a, cls_b=args.cls_b, interp_steps=args.interp_steps,
            n_rows=4, steps=args.steps, cfg_scale=args.cfg, out_path=args.out, seed=args.seed,
        )
    else:
        run_inpaint_mode(
            model, diffusion, device,
            mask_type=args.mask_type, cfg_scale=args.cfg, resample_steps=args.resample_steps,
            data_dir=args.data_dir, out_path=args.out, seed=args.seed,
        )


if __name__ == "__main__":
    main()
