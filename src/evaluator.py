"""Independent lightweight KMNIST CNN evaluator for Cond-Acc and Fréchet KMNIST Distance (FKD)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class KMNISTClassifier(nn.Module):
    """Compact 3-block CNN returning 128-D feature embeddings and 10-class logits."""

    def __init__(self, feat_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(64, feat_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.forward_features(x)
        logits = self.head(feats)
        return logits, feats


def train_or_load_evaluator(
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    cache_path: str | Path = "weights/evaluator_cnn.pth",
    epochs: int = 6,
) -> Tuple[KMNISTClassifier, float]:
    """Load cached evaluator CNN or train it quickly on KMNIST (~15s on Apple Silicon)."""
    cache_path = Path(cache_path)
    clf = KMNISTClassifier().to(device)

    if cache_path.exists():
        ckpt = torch.load(cache_path, map_location=device, weights_only=True)
        clf.load_state_dict(ckpt["state_dict"])
        clf.eval()
        return clf, float(ckpt.get("test_acc", 0.0))

    optimizer = torch.optim.AdamW(clf.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for _ in range(epochs):
        clf.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits, _ = clf(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    clf.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits, _ = clf(x)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.shape[0]
    test_acc = 100.0 * correct / total

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": clf.state_dict(), "test_acc": test_acc}, cache_path)
    return clf, test_acc


def compute_frechet_distance(feats_real: torch.Tensor, feats_gen: torch.Tensor) -> float:
    """Compute Fréchet distance between two sets of 128-D feature vectors (float64 CPU, eigh-stable)."""
    r = feats_real.detach().cpu().double()
    g = feats_gen.detach().cpu().double()

    mu_r = r.mean(dim=0)
    mu_g = g.mean(dim=0)
    r_c = r - mu_r
    g_c = g - mu_g

    cov_r = (r_c.T @ r_c) / max(r.shape[0] - 1, 1)
    cov_g = (g_c.T @ g_c) / max(g.shape[0] - 1, 1)

    eps = 1e-6 * torch.eye(cov_r.shape[0], dtype=torch.float64)
    cov_r = cov_r + eps
    cov_g = cov_g + eps

    # Symmetric eigendecomposition: Tr((Sigma_r Sigma_g)^{1/2}) = sum_i sqrt(lambda_i(Sigma_r^{1/2} Sigma_g Sigma_r^{1/2}))
    eigvals_r, eigvecs_r = torch.linalg.eigh(cov_r)
    sqrt_cov_r = eigvecs_r @ torch.diag(torch.sqrt(eigvals_r.clamp(min=0.0))) @ eigvecs_r.T
    prod_sym = sqrt_cov_r @ cov_g @ sqrt_cov_r
    prod_sym = 0.5 * (prod_sym + prod_sym.T)
    eigvals_prod = torch.linalg.eigvalsh(prod_sym)
    tr_covmean = torch.sqrt(eigvals_prod.clamp(min=0.0)).sum()

    diff = mu_r - mu_g
    fid = diff.dot(diff) + torch.trace(cov_r) + torch.trace(cov_g) - 2.0 * tr_covmean
    return float(max(fid.item(), 0.0))


@torch.no_grad()
def extract_real_features(
    clf: KMNISTClassifier,
    test_loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    """Extract 128-D feature embeddings for the full KMNIST test set."""
    clf.eval()
    all_feats = []
    for x, _ in test_loader:
        _, feats = clf(x.to(device))
        all_feats.append(feats.cpu())
    return torch.cat(all_feats, dim=0)


@torch.no_grad()
def evaluate_generated_samples(
    clf: KMNISTClassifier,
    real_feats: torch.Tensor,
    gen_images: torch.Tensor,
    target_labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Evaluate generated samples for Conditional Accuracy (%), mean confidence, and FKD."""
    clf.eval()
    all_feats = []
    correct = 0
    conf_sum = 0.0
    n = gen_images.shape[0]

    for start in range(0, n, batch_size):
        xb = gen_images[start : start + batch_size].to(device)
        yb = target_labels[start : start + batch_size].to(device)
        logits, feats = clf(xb)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        conf_sum += probs.gather(1, yb.unsqueeze(1)).sum().item()
        all_feats.append(feats.cpu())

    gen_feats = torch.cat(all_feats, dim=0)
    fkd = compute_frechet_distance(real_feats, gen_feats)
    return {
        "cond_acc": 100.0 * correct / n,
        "target_conf": 100.0 * conf_sum / n,
        "fkd": fkd,
    }
