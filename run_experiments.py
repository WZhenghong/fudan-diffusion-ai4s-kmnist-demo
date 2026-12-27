"""End-to-end automated experiment pipeline generating all metrics and publication figures for the technical report."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sample import load_diffusion_checkpoint, render_damaged_rgb
from src.dataset import (
    KMNIST_CLASSES,
    KMNIST_LABELS_SHORT,
    KMNISTDiffusionDataset,
    get_kmnist_dataloaders,
    make_inpaint_mask,
    make_one_hot,
)
from src.diffusion import GaussianDiffusion, build_beta_schedule
from src.evaluator import (
    compute_frechet_distance,
    evaluate_generated_samples,
    extract_real_features,
    train_or_load_evaluator,
)
from src.utils import denorm_images, get_device, set_seed, setup_matplotlib_style, synchronize_device
from train import train_model


def generate_eval_batch(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    device: torch.device,
    sampler: str = "ddim",
    steps: int = 50,
    cfg_scale: float = 2.0,
    n_per_class: int = 100,
    batch_size: int = 100,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a balanced set of (10 * n_per_class) images across all 10 KMNIST classes."""
    gen = torch.Generator().manual_seed(seed)
    all_labels = torch.arange(10).repeat_interleave(n_per_class)
    total = all_labels.shape[0]
    all_noises = torch.randn((total, 1, 28, 28), generator=gen)

    imgs_list = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        yb = all_labels[start:end]
        cb = make_one_hot(yb, num_classes=10).to(device)
        xb_init = all_noises[start:end].to(device)
        if sampler == "ddpm":
            out = diffusion.sample_ddpm(model, shape=xb_init.shape, c=cb, cfg_scale=cfg_scale, x_init=xb_init)
        else:
            out = diffusion.sample_ddim(
                model, shape=xb_init.shape, c=cb, steps=steps, eta=0.0, cfg_scale=cfg_scale, x_init=xb_init
            )
        imgs_list.append(out.cpu())

    return torch.cat(imgs_list, dim=0), all_labels


def plot_fig1_training_dynamics(
    loss_history: List[float],
    snapshots: Dict[int, torch.Tensor],
    save_path: Path,
) -> None:
    setup_matplotlib_style()
    snap_epochs = sorted(snapshots.keys())
    n_rows = len(snap_epochs)

    fig = plt.figure(figsize=(13.2, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.85], wspace=0.18, top=0.86)

    # Left: Training MSE Loss curve
    ax_loss = fig.add_subplot(gs[0, 0])
    epochs_x = np.arange(1, len(loss_history) + 1)
    ax_loss.plot(epochs_x, loss_history, color="#1F4E79", linewidth=2.2, marker="o", markersize=3.5, label="训练 MSE 损失")
    ax_loss.fill_between(epochs_x, loss_history, min(loss_history) * 0.92, color="#1F4E79", alpha=0.08)
    for ep in snap_epochs:
        if ep <= len(loss_history):
            ax_loss.scatter([ep], [loss_history[ep - 1]], color="#C0392B", s=38, zorder=5)
    ax_loss.scatter([], [], color="#C0392B", s=38, label="可视化采样快照节点")
    ax_loss.set_title("(a) 主模型训练损失收敛曲线", fontsize=11, fontweight="bold", pad=12)
    ax_loss.set_xlabel("训练轮次 (Epoch)")
    ax_loss.set_ylabel("噪声预测 MSE 损失")
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Right: Epoch progression grid (5 x 10)
    sub_gs = gs[0, 1].subgridspec(n_rows, 10, wspace=0.06, hspace=0.08)
    for r, ep in enumerate(snap_epochs):
        imgs = denorm_images(snapshots[ep]).numpy()
        for c in range(10):
            ax = fig.add_subplot(sub_gs[r, c])
            ax.imshow(imgs[c, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.5)
            if r == 0:
                ax.set_title(KMNIST_LABELS_SHORT[c], fontsize=8.5, pad=4)
            if c == 0:
                ax.set_ylabel(f"Ep {ep:02d}", fontsize=9, rotation=0, ha="right", va="center", labelpad=6)

    fig.text(0.67, 0.96, "(b) 同初始噪声下古籍字形随训练轮次的演进过程", ha="center", fontsize=11, fontweight="bold")
    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_hyperparam_ablation(
    schedule_results: List[Dict[str, Any]],
    capacity_results: List[Dict[str, Any]],
    save_path: Path,
    ablation_epochs: int = 10,
) -> None:
    setup_matplotlib_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # Panel (a): Theoretical alpha_bar_t curve for Linear vs Cosine (T=500)
    ax = axes[0]
    t_norm = np.linspace(0.0, 1.0, 500)
    for sched, color, ls, label in [
        ("linear", "#D95F02", "--", "Linear 调度"),
        ("cosine", "#1B6CA8", "-", "Cosine 调度"),
    ]:
        betas = build_beta_schedule(500, sched)
        alpha_bar = torch.cumprod(1.0 - betas, dim=0).numpy()
        ax.plot(t_norm, alpha_bar, color=color, linestyle=ls, linewidth=2.2, label=label)
    ax.set_title("(a) 噪声调度信噪保留曲线 ($\\bar{\\alpha}_t$)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("归一化扩散时间步 $t/T$")
    ax.set_ylabel("信号保留系数 $\\bar{\\alpha}_t$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white")

    # Panel (b): Schedule & Timesteps T -> FKD & Cond-Acc
    ax = axes[1]
    labels_b = [f"{r['schedule'].capitalize()}\nT={r['timesteps']}" for r in schedule_results]
    fkds_b = [r["fkd"] for r in schedule_results]
    accs_b = [r["cond_acc"] for r in schedule_results]
    colors_b = ["#E67E22" if r["schedule"] == "linear" else "#2980B9" for r in schedule_results]
    x_pos = np.arange(len(labels_b))
    bars = ax.bar(x_pos, fkds_b, width=0.52, color=colors_b, alpha=0.88, edgecolor="#333333", linewidth=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylim(0, max(fkds_b) * 1.20)
    ax.set_ylabel("FKD 距离 (↓ 越低越好)", color="#1F4E79")
    ax.set_title(f"(b) 噪声调度与扩散步数 $T$ 消融 ({ablation_epochs} Ep)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, fkds_b):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(fkds_b) * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(x_pos, accs_b, color="#C0392B", marker="s", linewidth=1.8, markersize=5, label="Cond-Acc (%)")
    ax_r.set_ylabel("条件准确率 Cond-Acc (% ↑)", color="#C0392B")
    ax_r.tick_params(axis="y", labelcolor="#C0392B")
    ax_r.set_ylim(88.0, 102.5)

    # Panel (c): Model capacity n_feat -> FKD & Cond-Acc
    ax = axes[2]
    labels_c = [f"C={r['n_feat']}\n({r['num_params']/1e6:.2f}M)" for r in capacity_results]
    fkds_c = [r["fkd"] for r in capacity_results]
    accs_c = [r["cond_acc"] for r in capacity_results]
    x_c = np.arange(len(labels_c))
    bars_c = ax.bar(x_c, fkds_c, width=0.45, color=["#7FB3D5", "#2980B9", "#154360"], alpha=0.9, edgecolor="#333333", linewidth=0.6)
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, fontsize=8.5)
    ax.set_ylim(0, max(fkds_c) * 1.26)
    ax.set_ylabel("FKD 距离 (↓ 越低越好)", color="#1F4E79")
    ax.set_title("(c) U-Net 通道容量消融 (Cosine, T=500)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars_c, fkds_c):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 0.52,
            f"FKD\n{val:.2f}",
            ha="center",
            va="center",
            fontsize=8.2,
            color="white",
            fontweight="bold",
        )

    ax_rc = ax.twinx()
    ax_rc.spines["top"].set_visible(False)
    ax_rc.plot(x_c, accs_c, color="#C0392B", marker="o", linewidth=2.0, markersize=6.0)
    for xi, acc_v in zip(x_c, accs_c):
        ax_rc.text(xi, acc_v + 0.8, f"{acc_v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#C0392B", fontweight="bold")
    ax_rc.set_ylabel("条件准确率 Cond-Acc (% ↑)", color="#C0392B")
    ax_rc.tick_params(axis="y", labelcolor="#C0392B")
    ax_rc.set_ylim(82.0, 103.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_ddpm_vs_ddim(
    sampler_results: List[Dict[str, Any]],
    visual_rows: List[tuple[str, torch.Tensor]],
    save_path: Path,
) -> None:
    setup_matplotlib_style()
    fig = plt.figure(figsize=(13.0, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], hspace=0.34, wspace=0.26, top=0.90)

    # Top row: visual comparison grid across samplers from identical initial noise
    n_rows = len(visual_rows)
    sub_gs = gs[0, :].subgridspec(n_rows, 10, wspace=0.06, hspace=0.08)
    for r, (label, tensor_imgs) in enumerate(visual_rows):
        imgs = denorm_images(tensor_imgs).numpy()
        for c in range(10):
            ax = fig.add_subplot(sub_gs[r, c])
            ax.imshow(imgs[c, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.5)
            if r == 0:
                ax.set_title(KMNIST_LABELS_SHORT[c], fontsize=9.2, pad=3)
            if c == 0:
                ax.set_ylabel(label, fontsize=9.0, rotation=0, ha="right", va="center", labelpad=8)
    fig.text(0.52, 0.96, "(a) 相同初始高斯噪声下 DDPM 与不同步数 DDIM 的去噪视觉对比", ha="center", fontsize=11.5, fontweight="bold")

    # Bottom-left: Inference latency & speedup
    ax_t = fig.add_subplot(gs[1, 0])
    names = [r["name"] for r in sampler_results]
    latencies = [r["latency_ms_per_100"] for r in sampler_results]
    speedups = [r["speedup"] for r in sampler_results]
    x_pos = np.arange(len(names))
    colors = ["#8E44AD"] + ["#2E86C1"] * (len(names) - 1)
    bars = ax_t.bar(x_pos, latencies, width=0.52, color=colors, alpha=0.9, edgecolor="#333333", linewidth=0.6)
    ax_t.set_xticks(x_pos)
    ax_t.set_xticklabels(names, fontsize=8.5, rotation=15)
    ax_t.set_ylim(0, max(latencies) * 1.24)
    ax_t.set_ylabel("单批次推理耗时 (ms / 100张)")
    ax_t.set_title("(b) 推理延迟与相对加速比", fontsize=10.5, fontweight="bold", pad=10)
    ax_t.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, lat, spd in zip(bars, latencies, speedups):
        ax_t.text(
            bar.get_x() + bar.get_width() / 2,
            lat + max(latencies) * 0.025,
            f"{lat:.0f}ms\n({spd:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Bottom-right: Quality vs latency Pareto curve (FKD & Cond-Acc)
    ax_q = fig.add_subplot(gs[1, 1])
    fkds = [r["fkd"] for r in sampler_results]
    accs = [r["cond_acc"] for r in sampler_results]
    ax_q.plot(x_pos, fkds, color="#1F4E79", marker="o", linewidth=2.2, markersize=6, label="FKD 距离 (↓)")
    ax_q.set_xticks(x_pos)
    ax_q.set_xticklabels(names, fontsize=8.5, rotation=15)
    ax_q.set_ylabel("FKD 距离 (↓ 越低越好)", color="#1F4E79")
    ax_q.tick_params(axis="y", labelcolor="#1F4E79")
    ax_q.set_title("(c) 采样质量与效率折衷分析", fontsize=10.5, fontweight="bold", pad=10)
    ax_q.grid(True, linestyle="--", alpha=0.35)

    ax_q2 = ax_q.twinx()
    ax_q2.spines["top"].set_visible(False)
    ax_q2.plot(x_pos, accs, color="#C0392B", marker="s", linestyle="--", linewidth=2.0, markersize=5.5, label="Cond-Acc (% ↑)")
    ax_q2.set_ylabel("条件准确率 Cond-Acc (% ↑)", color="#C0392B")
    ax_q2.tick_params(axis="y", labelcolor="#C0392B")
    ax_q2.set_ylim(max(0.0, min(accs) - 5.0), 101.8)

    lines1, labels1 = ax_q.get_legend_handles_labels()
    lines2, labels2 = ax_q2.get_legend_handles_labels()
    ax_q.legend(lines1 + lines2, labels1 + labels2, loc="center left", bbox_to_anchor=(0.02, 0.58), frameon=True, facecolor="white", framealpha=0.95)

    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig4_cfg_analysis(
    cfg_results: List[Dict[str, Any]],
    cfg_visuals: List[tuple[float, torch.Tensor]],
    save_path: Path,
) -> None:
    setup_matplotlib_style()
    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.05], wspace=0.22, top=0.86)

    # Left: CFG visual matrix
    n_rows = len(cfg_visuals)
    sub_gs = gs[0, 0].subgridspec(n_rows, 10, wspace=0.06, hspace=0.08)
    for r, (w, tensor_imgs) in enumerate(cfg_visuals):
        imgs = denorm_images(tensor_imgs).numpy()
        for c in range(10):
            ax = fig.add_subplot(sub_gs[r, c])
            ax.imshow(imgs[c, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.5)
            if r == 0:
                ax.set_title(KMNIST_LABELS_SHORT[c], fontsize=8.5, pad=3)
            if c == 0:
                ax.set_ylabel(f"w={w:.1f}", fontsize=9.0, rotation=0, ha="right", va="center", labelpad=6)
    fig.text(0.36, 0.96, "(a) 不同无分类器引导强度 $w$ 下的条件生成效果", ha="center", fontsize=11, fontweight="bold")

    # Right: Quantitative dual-axis curve
    ax = fig.add_subplot(gs[0, 1])
    ws = [r["cfg_scale"] for r in cfg_results]
    fkds = [r["fkd"] for r in cfg_results]
    accs = [r["cond_acc"] for r in cfg_results]

    ax.plot(ws, fkds, color="#1F4E79", marker="o", linewidth=2.2, markersize=6, label="FKD 距离 (↓ 分布保真)")
    ax.set_xlabel("CFG 引导强度 $w$")
    ax.set_ylabel("FKD 距离 (↓ 越低越好)", color="#1F4E79")
    ax.tick_params(axis="y", labelcolor="#1F4E79")
    ax.set_title("(b) 类别保真度与多样性定量权衡", fontsize=11, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ws, accs, color="#C0392B", marker="s", linestyle="--", linewidth=2.0, markersize=5.5, label="Cond-Acc (% ↑ 类别一致)")
    ax2.set_ylabel("条件准确率 Cond-Acc (% ↑)", color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B")
    ax2.set_ylim(max(0.0, min(accs) - 5.0), 101.0)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, facecolor="white")

    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig5_interpolation(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    device: torch.device,
    save_path: Path,
) -> None:
    setup_matplotlib_style()
    pairs = [(0, 6), (1, 8), (2, 4), (5, 9)]  # お->ま, き->れ, す->な, は->を
    n_steps = 9
    alphas = np.linspace(0.0, 1.0, n_steps)

    fig, axes = plt.subplots(len(pairs), n_steps, figsize=(9.6, 4.4))
    gen = torch.Generator().manual_seed(1234)

    for r, (cls_a, cls_b) in enumerate(pairs):
        e_a = make_one_hot(torch.tensor([cls_a]), num_classes=10)[0]
        e_b = make_one_hot(torch.tensor([cls_b]), num_classes=10)[0]
        c_row = torch.stack([(1.0 - a) * e_a + a * e_b for a in alphas], dim=0).float()
        x0_noise = torch.randn((1, 1, 28, 28), generator=gen).repeat(n_steps, 1, 1, 1)

        imgs = diffusion.sample_ddim(
            model, shape=(n_steps, 1, 28, 28), c=c_row, steps=50, eta=0.0, cfg_scale=2.0, x_init=x0_noise
        )
        imgs_np = denorm_images(imgs.cpu()).numpy()

        _, rom_a, kana_a = KMNIST_CLASSES[cls_a]
        _, rom_b, kana_b = KMNIST_CLASSES[cls_b]
        for col in range(n_steps):
            ax = axes[r, col]
            ax.imshow(imgs_np[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.55)
            if r == 0:
                ax.set_title(f"α={alphas[col]:.2f}", fontsize=9.0, pad=4)
            if col == 0:
                ax.set_ylabel(f"{kana_a}({rom_a})→{kana_b}({rom_b})", fontsize=9.2, rotation=0, ha="right", va="center", labelpad=8)

    fig.suptitle("连续条件嵌入空间下的草书笔画平滑语境插值（同初始噪声，DDIM-50步，w=2.0）", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=(0.07, 0, 1, 0.94))
    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_inpainting_experiment(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    clf: torch.nn.Module,
    test_ds: KMNISTDiffusionDataset,
    device: torch.device,
    save_path: Path,
) -> Dict[str, Dict[str, float]]:
    """Run quantitative + qualitative ancient-manuscript inpainting across 3 damage masks."""
    setup_matplotlib_style()
    mask_modes = [
        ("right_half", "右半残缺"),
        ("bottom_half", "下半漫漶"),
        ("wormhole", "随机虫蛀"),
    ]

    # Select 100 balanced real test glyphs (10 per class) for quantitative restoration benchmark
    eval_imgs, eval_labels = [], []
    for cls_idx in range(10):
        indices = torch.where(test_ds.labels == cls_idx)[0][:10]
        eval_imgs.append(test_ds.images[indices])
        eval_labels.append(torch.full((10,), cls_idx, dtype=torch.long))
    x_eval = torch.cat(eval_imgs, dim=0).to(device)
    y_eval = torch.cat(eval_labels, dim=0).to(device)
    c_eval = make_one_hot(y_eval, num_classes=10).to(device)

    # Select 1 visual example per class (8 distinct classes for compact 8-column showcase)
    vis_classes = [0, 1, 2, 3, 4, 5, 6, 8]
    vis_indices = [int(torch.where(test_ds.labels == k)[0][3].item()) for k in vis_classes]
    x_vis = test_ds.images[vis_indices].to(device)
    y_vis = torch.tensor(vis_classes, dtype=torch.long, device=device)
    c_vis = make_one_hot(y_vis, num_classes=10).to(device)

    inpaint_metrics: Dict[str, Dict[str, float]] = {}
    visual_panels = []

    clf.eval()
    for mode, cn_name in mask_modes:
        set_seed(3030)
        mask_eval = make_inpaint_mask(x_eval.shape[0], mode=mode, device=device, seed=3030)
        # Masked input (unknown region filled with background -1.0)
        x_damaged_eval = mask_eval * x_eval + (1.0 - mask_eval) * (-1.0)

        x_init_eval = torch.randn_like(x_eval)
        restored_uncond = diffusion.sample_inpaint(
            model, x_ref=x_eval, mask=mask_eval, c=None, cfg_scale=0.0, resample_steps=3, x_init=x_init_eval
        )
        restored_cond = diffusion.sample_inpaint(
            model, x_ref=x_eval, mask=mask_eval, c=c_eval, cfg_scale=2.0, resample_steps=3, x_init=x_init_eval
        )

        with torch.no_grad():
            acc_clean = 100.0 * (clf(x_eval)[0].argmax(1) == y_eval).float().mean().item()
            acc_damaged = 100.0 * (clf(x_damaged_eval)[0].argmax(1) == y_eval).float().mean().item()
            acc_uncond = 100.0 * (clf(restored_uncond)[0].argmax(1) == y_eval).float().mean().item()
            acc_cond = 100.0 * (clf(restored_cond)[0].argmax(1) == y_eval).float().mean().item()

            # Compute MSE / PSNR strictly on damaged region (in [0, 1] pixel space)
            inv_m = (1.0 - mask_eval).clamp(min=0.0)
            denom = inv_m.sum().clamp(min=1.0)
            ref_01 = denorm_images(x_eval)
            unc_01 = denorm_images(restored_uncond)
            cnd_01 = denorm_images(restored_cond)
            mse_uncond = float((((ref_01 - unc_01) ** 2) * inv_m).sum().item() / denom.item())
            mse_cond = float((((ref_01 - cnd_01) ** 2) * inv_m).sum().item() / denom.item())
            psnr_uncond = float(-10.0 * np.log10(max(mse_uncond, 1e-8)))
            psnr_cond = float(-10.0 * np.log10(max(mse_cond, 1e-8)))

        inpaint_metrics[mode] = {
            "cn_name": cn_name,
            "acc_clean": acc_clean,
            "acc_damaged": acc_damaged,
            "acc_uncond": acc_uncond,
            "acc_cond": acc_cond,
            "psnr_uncond": psnr_uncond,
            "psnr_cond": psnr_cond,
            "masked_ratio_pct": float((1.0 - mask_eval).mean().item() * 100.0),
        }

        # Visual showcase on 8 distinct classes
        mask_vis = make_inpaint_mask(x_vis.shape[0], mode=mode, device=device, seed=4040)
        x_init_vis = torch.randn_like(x_vis)
        vis_uncond = diffusion.sample_inpaint(
            model, x_ref=x_vis, mask=mask_vis, c=None, cfg_scale=0.0, resample_steps=3, x_init=x_init_vis
        )
        vis_cond = diffusion.sample_inpaint(
            model, x_ref=x_vis, mask=mask_vis, c=c_vis, cfg_scale=2.0, resample_steps=3, x_init=x_init_vis
        )
        visual_panels.append((cn_name, x_vis.cpu(), mask_vis.cpu(), vis_uncond.cpu(), vis_cond.cpu()))

    # Plot 3 stacked blocks (each 4 rows x 8 cols)
    fig = plt.figure(figsize=(10.5, 10.7))
    outer_gs = fig.add_gridspec(3, 1, hspace=0.36, top=0.89)
    row_names = ["原始真值", "残损输入", "无条件修复", "条件修复"]
    blk_tags = ["(a) 书页右半残缺 (right_half)", "(b) 下半墨迹漫漶 (bottom_half)", "(c) 随机古籍虫蛀 (wormhole)"]

    for blk_idx, (cn_name, ref_t, mask_t, unc_t, cnd_t) in enumerate(visual_panels):
        sub_gs = outer_gs[blk_idx].subgridspec(4, len(vis_classes), wspace=0.06, hspace=0.07)
        ref_01 = denorm_images(ref_t).numpy()
        mask_np = mask_t.numpy()
        unc_01 = denorm_images(unc_t).numpy()
        cnd_01 = denorm_images(cnd_t).numpy()

        # Section banner above each damage block
        banner_ax = fig.add_subplot(outer_gs[blk_idx])
        banner_ax.axis("off")
        banner_ax.set_title(blk_tags[blk_idx], fontsize=10.5, fontweight="bold", pad=18 if blk_idx == 0 else 8)

        for col, cls_id in enumerate(vis_classes):
            ax0 = fig.add_subplot(sub_gs[0, col])
            ax1 = fig.add_subplot(sub_gs[1, col])
            ax2 = fig.add_subplot(sub_gs[2, col])
            ax3 = fig.add_subplot(sub_gs[3, col])

            ax0.imshow(ref_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax1.imshow(render_damaged_rgb(ref_01[col, 0], mask_np[col, 0]), interpolation="nearest")
            ax2.imshow(unc_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax3.imshow(cnd_01[col, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")

            if blk_idx == 0:
                ax0.set_title(KMNIST_LABELS_SHORT[cls_id], fontsize=9.0, pad=3)

            for r_i, ax in enumerate([ax0, ax1, ax2, ax3]):
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#CCCCCC")
                    spine.set_linewidth(0.55)
                if col == 0:
                    ax.set_ylabel(row_names[r_i], fontsize=8.8, rotation=0, ha="right", va="center", labelpad=8)

    fig.suptitle("基于 RePaint 空间掩码引导的古籍残损字迹修复对比（三种缺损模式，U=3）", fontsize=12, fontweight="bold", y=0.98)
    fig.savefig(save_path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return inpaint_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all KMNIST Diffusion Demo experiments and export report figures.")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--main_epochs", type=int, default=25, help="Epochs for main deliverable model")
    parser.add_argument("--ablation_epochs", type=int, default=10, help="Epochs for fair hyper-parameter ablations")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for training & ablations")
    parser.add_argument("--eval_per_class", type=int, default=100, help="Generated samples per class for FKD/Acc (x10)")
    parser.add_argument("--skip_main_train", action="store_true", help="Reuse existing weights/kmnist_ddpm_best.pth")
    parser.add_argument("--resume_ablations", action="store_true", help="Reuse existing ablation checkpoints in outputs/cache")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    figures_dir = Path("outputs/figures")
    cache_dir = Path("outputs/cache")
    figures_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== KMNIST Diffusion Demo Experiment Suite | Device: {device} ===", flush=True)
    train_loader, test_loader = get_kmnist_dataloaders(data_dir=args.data_dir, batch_size=128)
    test_ds = KMNISTDiffusionDataset(root=args.data_dir, train=False, download=True)

    # 0. Train / Load independent CNN evaluator
    print("\n[Step 0] Preparing independent KMNIST CNN evaluator...", flush=True)
    clf, eval_test_acc = train_or_load_evaluator(
        train_loader, test_loader, device=device, cache_path=cache_dir / "evaluator_cnn.pth", epochs=6
    )
    real_feats = extract_real_features(clf, test_loader, device=device)
    real_baseline_fkd = compute_frechet_distance(real_feats[:5000], real_feats[5000:])
    print(f"  Evaluator Test Acc = {eval_test_acc:.2f}% | Real-vs-Real Baseline FKD = {real_baseline_fkd:.4f}", flush=True)

    metrics: Dict[str, Any] = {
        "device": str(device),
        "evaluator": {
            "test_acc": eval_test_acc,
            "real_vs_real_fkd": real_baseline_fkd,
        },
    }

    # 1. Experiment 1: Main Model Training Dynamics
    main_weights = Path("weights/kmnist_ddpm_best.pth")
    snap_cache = cache_dir / "main_snapshots.pt"
    if args.skip_main_train and main_weights.exists() and snap_cache.exists():
        print("\n[Exp 1] Loading pre-trained primary deliverable model & snapshots...", flush=True)
        main_model, main_diff, main_ckpt = load_diffusion_checkpoint(main_weights, device)
        snapshots = torch.load(snap_cache, map_location="cpu", weights_only=True)
        main_train_res = {
            "loss_history": main_ckpt["loss_history"],
            "snapshots": snapshots,
            "num_params": main_ckpt["num_params"],
            "train_time_sec": main_ckpt["train_time_sec"],
            "final_loss": main_ckpt["loss_history"][-1],
        }
    else:
        print(f"\n[Exp 1] Training Primary Deliverable Model (Cosine, T=500, n_feat=64, {args.main_epochs} Epochs)...", flush=True)
        snap_epochs = [1, 4, 8, 15, args.main_epochs]
        main_train_res = train_model(
            epochs=args.main_epochs,
            batch_size=128,
            lr=args.lr,
            timesteps=500,
            schedule="cosine",
            n_feat=64,
            cond_dim=128,
            p_uncond=0.1,
            seed=42,
            data_dir=args.data_dir,
            save_path=main_weights,
            snapshot_epochs=snap_epochs,
            save_snapshots_path=snap_cache,
            device_pref=args.device,
        )
        main_model, main_diff, _ = load_diffusion_checkpoint(main_weights, device)

    plot_fig1_training_dynamics(
        main_train_res["loss_history"],
        main_train_res["snapshots"],
        figures_dir / "fig1_training_dynamics.png",
    )

    main_gen, main_lbl = generate_eval_batch(
        main_model, main_diff, device, sampler="ddim", steps=50, cfg_scale=2.0, n_per_class=args.eval_per_class
    )
    main_eval = evaluate_generated_samples(clf, real_feats, main_gen, main_lbl, device)
    metrics["exp1_main"] = {
        "epochs": len(main_train_res["loss_history"]),
        "schedule": "cosine",
        "timesteps": 500,
        "n_feat": 64,
        "num_params": main_train_res["num_params"],
        "train_time_sec": main_train_res["train_time_sec"],
        "final_loss": main_train_res["final_loss"],
        "loss_history": main_train_res["loss_history"],
        "eval_ddim50_cfg2": main_eval,
    }
    print(
        f"  [Exp 1 Result] Final Loss={main_train_res['final_loss']:.5f} | "
        f"Cond-Acc={main_eval['cond_acc']:.2f}% | FKD={main_eval['fkd']:.3f}",
        flush=True,
    )

    # 2. Experiment 2: Hyper-parameter Ablation (Schedule x T, and Capacity n_feat)
    print(f"\n[Exp 2] Running Hyper-parameter Ablations ({args.ablation_epochs} Epochs each)...", flush=True)
    ablation_specs = [
        ("linear", 200, 64),
        ("linear", 500, 64),
        ("cosine", 200, 64),
        ("cosine", 500, 64),
        ("cosine", 1000, 64),
        ("cosine", 500, 32),
        ("cosine", 500, 128),
    ]
    ablation_records: Dict[tuple[str, int, int], Dict[str, Any]] = {}
    for sched, t_steps, nf in ablation_specs:
        tag = f"{sched}_T{t_steps}_C{nf}"
        ckpt_p = cache_dir / f"ablation_{tag}.pth"
        if args.resume_ablations and ckpt_p.exists():
            print(f"  -> Loading cached ablation {tag} ...", flush=True)
            m_ab, d_ab, ab_ckpt = load_diffusion_checkpoint(ckpt_p, device)
            tr = {
                "num_params": ab_ckpt["num_params"],
                "train_time_sec": ab_ckpt["train_time_sec"],
                "final_loss": ab_ckpt["loss_history"][-1],
            }
        else:
            print(f"  -> Training {tag} ...", flush=True)
            tr = train_model(
                epochs=args.ablation_epochs,
                batch_size=128,
                lr=args.lr,
                timesteps=t_steps,
                schedule=sched,
                n_feat=nf,
                cond_dim=128,
                p_uncond=0.1,
                seed=42,
                data_dir=args.data_dir,
                save_path=ckpt_p,
                device_pref=args.device,
                quiet=True,
            )
            m_ab, d_ab, _ = load_diffusion_checkpoint(ckpt_p, device)
        g_imgs, g_lbls = generate_eval_batch(
            m_ab, d_ab, device, sampler="ddim", steps=50, cfg_scale=2.0, n_per_class=args.eval_per_class
        )
        ev = evaluate_generated_samples(clf, real_feats, g_imgs, g_lbls, device)
        rec = {
            "tag": tag,
            "schedule": sched,
            "timesteps": t_steps,
            "n_feat": nf,
            "num_params": tr["num_params"],
            "train_time_sec": tr["train_time_sec"],
            "final_loss": tr["final_loss"],
            "cond_acc": ev["cond_acc"],
            "target_conf": ev["target_conf"],
            "fkd": ev["fkd"],
        }
        ablation_records[(sched, t_steps, nf)] = rec
        print(
            f"     done ({tr['train_time_sec']:.1f}s) | Loss={rec['final_loss']:.5f} | "
            f"Cond-Acc={rec['cond_acc']:.2f}% | FKD={rec['fkd']:.3f}",
            flush=True,
        )

    schedule_results = [
        ablation_records[("linear", 200, 64)],
        ablation_records[("linear", 500, 64)],
        ablation_records[("cosine", 200, 64)],
        ablation_records[("cosine", 500, 64)],
        ablation_records[("cosine", 1000, 64)],
    ]
    capacity_results = [
        ablation_records[("cosine", 500, 32)],
        ablation_records[("cosine", 500, 64)],
        ablation_records[("cosine", 500, 128)],
    ]
    plot_fig2_hyperparam_ablation(
        schedule_results,
        capacity_results,
        figures_dir / "fig2_hyperparam_ablation.png",
        ablation_epochs=args.ablation_epochs,
    )
    metrics["exp2_ablation"] = {
        "ablation_epochs": args.ablation_epochs,
        "schedule_and_timesteps": schedule_results,
        "capacity": capacity_results,
    }

    # 3. Experiment 3: Sampling Algorithm Comparison (DDPM vs DDIM)
    print("\n[Exp 3] Benchmarking DDPM vs DDIM Sampling Algorithms...")
    sampler_configs = [
        ("DDPM-500", "ddpm", 500),
        ("DDIM-100", "ddim", 100),
        ("DDIM-50", "ddim", 50),
        ("DDIM-20", "ddim", 20),
        ("DDIM-10", "ddim", 10),
        ("DDIM-5", "ddim", 5),
    ]
    # Shared 10-class initial noise for visual consistency panel
    vis_gen = torch.Generator().manual_seed(777)
    vis_x_init = torch.randn((10, 1, 28, 28), generator=vis_gen).to(device)
    vis_c = make_one_hot(torch.arange(10), num_classes=10).to(device)

    # Warm-up kernel once before timing
    _ = main_diff.sample_ddim(main_model, shape=(100, 1, 28, 28), c=make_one_hot(torch.arange(10).repeat(10), 10).to(device), steps=10, cfg_scale=2.0)
    synchronize_device(device)

    sampler_results = []
    visual_rows = []
    ddpm_latency = None

    for name, s_type, s_steps in sampler_configs:
        # Visual row from identical x_T
        set_seed(777)
        if s_type == "ddpm":
            v_img = main_diff.sample_ddpm(main_model, shape=(10, 1, 28, 28), c=vis_c, cfg_scale=2.0, x_init=vis_x_init)
        else:
            v_img = main_diff.sample_ddim(main_model, shape=(10, 1, 28, 28), c=vis_c, steps=s_steps, eta=0.0, cfg_scale=2.0, x_init=vis_x_init)
        visual_rows.append((name, v_img.cpu()))

        # Accurate latency benchmark on batch_size=100 (average of 3 runs)
        c_bench = make_one_hot(torch.arange(10).repeat(10), num_classes=10).to(device)
        x_bench = torch.randn((100, 1, 28, 28), device=device)
        times_ms = []
        for _ in range(3):
            synchronize_device(device)
            t0 = time.perf_counter()
            if s_type == "ddpm":
                _ = main_diff.sample_ddpm(main_model, shape=(100, 1, 28, 28), c=c_bench, cfg_scale=2.0, x_init=x_bench)
            else:
                _ = main_diff.sample_ddim(main_model, shape=(100, 1, 28, 28), c=c_bench, steps=s_steps, eta=0.0, cfg_scale=2.0, x_init=x_bench)
            synchronize_device(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        avg_ms = float(np.mean(times_ms))
        if ddpm_latency is None:
            ddpm_latency = avg_ms

        # Quantitative quality on 1,000 samples
        g_imgs, g_lbls = generate_eval_batch(
            main_model, main_diff, device, sampler=s_type, steps=s_steps, cfg_scale=2.0, n_per_class=args.eval_per_class
        )
        ev = evaluate_generated_samples(clf, real_feats, g_imgs, g_lbls, device)
        rec = {
            "name": name,
            "sampler": s_type,
            "steps": s_steps,
            "latency_ms_per_100": avg_ms,
            "speedup": ddpm_latency / avg_ms,
            "cond_acc": ev["cond_acc"],
            "target_conf": ev["target_conf"],
            "fkd": ev["fkd"],
        }
        sampler_results.append(rec)
        print(
            f"  {name:9s} | {avg_ms:7.1f} ms/100 ({rec['speedup']:5.1f}x) | "
            f"Cond-Acc={rec['cond_acc']:.2f}% | FKD={rec['fkd']:.3f}"
        )

    plot_fig3_ddpm_vs_ddim(sampler_results, visual_rows, figures_dir / "fig3_ddpm_vs_ddim.png")
    metrics["exp3_samplers"] = sampler_results

    # 4A. Experiment 4A: Classifier-Free Guidance (CFG) Sweep
    print("\n[Exp 4A] Sweeping Classifier-Free Guidance Scale w...")
    cfg_scales = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0]
    cfg_vis_keep = {0.0, 1.0, 2.0, 4.0, 6.0}
    cfg_results = []
    cfg_visuals = []

    cfg_gen = torch.Generator().manual_seed(888)
    cfg_x_init = torch.randn((10, 1, 28, 28), generator=cfg_gen).to(device)
    for w in cfg_scales:
        if w in cfg_vis_keep:
            v_img = main_diff.sample_ddim(
                main_model, shape=(10, 1, 28, 28), c=vis_c, steps=50, eta=0.0, cfg_scale=w, x_init=cfg_x_init
            )
            cfg_visuals.append((w, v_img.cpu()))

        g_imgs, g_lbls = generate_eval_batch(
            main_model, main_diff, device, sampler="ddim", steps=50, cfg_scale=w, n_per_class=args.eval_per_class
        )
        ev = evaluate_generated_samples(clf, real_feats, g_imgs, g_lbls, device)
        rec = {
            "cfg_scale": w,
            "cond_acc": ev["cond_acc"],
            "target_conf": ev["target_conf"],
            "fkd": ev["fkd"],
        }
        cfg_results.append(rec)
        print(f"  CFG w={w:.1f} | Cond-Acc={rec['cond_acc']:.2f}% | TargetConf={rec['target_conf']:.2f}% | FKD={rec['fkd']:.3f}")

    plot_fig4_cfg_analysis(cfg_results, cfg_visuals, figures_dir / "fig4_cfg_analysis.png")
    metrics["exp4a_cfg"] = cfg_results

    # 4B. Experiment 4B: Semantic Stroke Interpolation
    print("\n[Exp 4B] Generating Continuous Semantic Stroke Interpolation Figure...")
    plot_fig5_interpolation(main_model, main_diff, device, figures_dir / "fig5_semantic_interpolation.png")

    # 4C. Experiment 4C: Ancient Manuscript Damaged Glyph Inpainting (RePaint)
    print("\n[Exp 4C] Running Ancient Manuscript Inpainting (RePaint) Benchmark & Visual Showcase...")
    inpaint_metrics = run_inpainting_experiment(
        main_model, main_diff, clf, test_ds, device, figures_dir / "fig6_inpainting_restoration.png"
    )
    metrics["exp4c_inpainting"] = inpaint_metrics
    for mode, m in inpaint_metrics.items():
        print(
            f"  Mask={mode:11s} (缺损 {m['masked_ratio_pct']:.1f}%) | "
            f"受损Acc={m['acc_damaged']:.1f}% -> 无条件修复={m['acc_uncond']:.1f}% (PSNR {m['psnr_uncond']:.2f}dB) "
            f"-> 条件修复={m['acc_cond']:.1f}% (PSNR {m['psnr_cond']:.2f}dB)"
        )

    metrics_path = Path("outputs/metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== All Experiments Complete! Metrics saved to {metrics_path} ===")


if __name__ == "__main__":
    main()
