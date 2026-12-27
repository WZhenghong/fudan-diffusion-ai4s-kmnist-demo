"""Training entry point for Kuzushiji-MNIST Conditional Diffusion Model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from tqdm import tqdm

from src.dataset import KMNIST_LABELS_SHORT, get_kmnist_dataloaders, make_one_hot
from src.diffusion import GaussianDiffusion
from src.model import ConditionalUnet, EMA
from src.utils import get_device, save_image_grid, set_seed


def parse_snapshot_epochs(spec: str) -> List[int]:
    if not spec.strip():
        return []
    return sorted({int(item.strip()) for item in spec.split(",") if item.strip()})


def train_model(
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-4,
    timesteps: int = 500,
    schedule: str = "cosine",
    n_feat: int = 64,
    cond_dim: int = 128,
    p_uncond: float = 0.1,
    ema_decay: float = 0.995,
    seed: int = 42,
    data_dir: str | Path = "./data",
    save_path: str | Path = "weights/kmnist_ddpm_best.pth",
    snapshot_epochs: Optional[Sequence[int]] = None,
    save_snapshots_path: Optional[str | Path] = None,
    device_pref: str = "auto",
    quiet: bool = False,
) -> Dict[str, Any]:
    """Train ConditionalUnet with GaussianDiffusion and save self-describing EMA checkpoint."""
    set_seed(seed)
    device = get_device(device_pref)

    train_loader, _ = get_kmnist_dataloaders(data_dir=data_dir, batch_size=batch_size, num_workers=0)

    model = ConditionalUnet(
        in_channels=1,
        n_feat=n_feat,
        num_classes=10,
        cond_dim=cond_dim,
    ).to(device)
    diffusion = GaussianDiffusion(timesteps=timesteps, schedule=schedule, num_classes=10).to(device)
    ema = EMA(model, decay=ema_decay, warmup_steps=100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    snap_set = set(snapshot_epochs or [])
    # Fixed initial noise and 10-class condition for epoch-by-epoch visual progression
    fixed_gen = torch.Generator().manual_seed(seed + 100)
    fixed_noise = torch.randn((10, 1, 28, 28), generator=fixed_gen)
    fixed_cond = make_one_hot(torch.arange(10), num_classes=10)

    loss_history: List[float] = []
    snapshots: Dict[int, torch.Tensor] = {}

    num_params = model.count_parameters()
    if not quiet:
        print(
            f"[Train] device={device} | schedule={schedule} | T={timesteps} | "
            f"n_feat={n_feat} ({num_params / 1e6:.2f}M params) | epochs={epochs}"
        )

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        iterator = train_loader if quiet else tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs}", leave=False)
        for x, y in iterator:
            x = x.to(device)
            y = y.to(device)

            loss = diffusion.training_loss(model, x, y, p_uncond=p_uncond)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        loss_history.append(avg_loss)

        if not quiet and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"  Epoch {epoch:02d}/{epochs} | MSE Loss = {avg_loss:.5f} | lr = {scheduler.get_last_lr()[0]:.2e}")

        if epoch in snap_set:
            ema.shadow.eval()
            sample_batch = diffusion.sample_ddim(
                ema.shadow,
                shape=(10, 1, 28, 28),
                c=fixed_cond,
                steps=50,
                eta=0.0,
                cfg_scale=2.0,
                x_init=fixed_noise,
            )
            snapshots[epoch] = sample_batch.cpu()

    train_time_sec = time.perf_counter() - start_time

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": {k: v.detach().cpu() for k, v in ema.shadow.state_dict().items()},
        "config": {
            "in_channels": 1,
            "n_feat": int(n_feat),
            "num_classes": 10,
            "cond_dim": int(cond_dim),
            "timesteps": int(timesteps),
            "schedule": str(schedule),
            "p_uncond": float(p_uncond),
        },
        "epoch": int(epochs),
        "loss_history": [float(v) for v in loss_history],
        "num_params": int(num_params),
        "train_time_sec": float(train_time_sec),
    }
    torch.save(checkpoint, save_path)

    if save_snapshots_path is not None and snapshots:
        snap_path = Path(save_snapshots_path)
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(snapshots, snap_path)

    if not quiet:
        print(f"[Train] Finished in {train_time_sec:.1f}s | Saved checkpoint -> {save_path}")

    return {
        "checkpoint_path": str(save_path),
        "loss_history": loss_history,
        "snapshots": snapshots,
        "train_time_sec": train_time_sec,
        "num_params": num_params,
        "final_loss": loss_history[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Conditional Diffusion Model on Kuzushiji-MNIST.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25)")
    parser.add_argument("--batch_size", type=int, default=128, help="Mini-batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial AdamW learning rate (default: 3e-4)")
    parser.add_argument("--timesteps", type=int, default=500, help="Diffusion steps T (default: 500)")
    parser.add_argument("--schedule", type=str, choices=["cosine", "linear"], default="cosine", help="Noise schedule")
    parser.add_argument("--n_feat", type=int, default=64, help="Base U-Net channel width (default: 64)")
    parser.add_argument("--cond_dim", type=int, default=128, help="Condition/time embedding dim (default: 128)")
    parser.add_argument("--p_uncond", type=float, default=0.1, help="CFG condition dropout probability")
    parser.add_argument("--ema_decay", type=float, default=0.995, help="EMA smoothing decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data_dir", type=str, default="./data", help="Dataset cache directory")
    parser.add_argument("--save_path", type=str, default="weights/kmnist_ddpm_best.pth", help="Output .pth path")
    parser.add_argument("--snapshot_epochs", type=str, default="1,4,8,15,25", help="Comma-separated snapshot epochs")
    parser.add_argument("--save_snapshots_path", type=str, default="", help="Optional path to save snapshot tensors (.pt)")
    parser.add_argument("--preview_out", type=str, default="", help="Optional preview grid output path")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    args = parser.parse_args()

    result = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        timesteps=args.timesteps,
        schedule=args.schedule,
        n_feat=args.n_feat,
        cond_dim=args.cond_dim,
        p_uncond=args.p_uncond,
        ema_decay=args.ema_decay,
        seed=args.seed,
        data_dir=args.data_dir,
        save_path=args.save_path,
        snapshot_epochs=parse_snapshot_epochs(args.snapshot_epochs),
        save_snapshots_path=args.save_snapshots_path or None,
        device_pref=args.device,
    )

    if args.preview_out and result["snapshots"]:
        last_ep = max(result["snapshots"].keys())
        save_image_grid(
            result["snapshots"][last_ep],
            args.preview_out,
            nrow=10,
            title=f"KMNIST 生成预览 (Epoch {last_ep})",
            col_labels=KMNIST_LABELS_SHORT,
        )


if __name__ == "__main__":
    main()
