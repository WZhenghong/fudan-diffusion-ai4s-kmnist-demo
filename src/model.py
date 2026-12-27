"""Conditional U-Net architecture (28x28) with FiLM modulation and EMA helper."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class UnifiedConditionEmbedding(nn.Module):
    """Continuous condition embedding supporting single-class, CFG null, and interpolation.

    Given c in R^{B x num_classes}:
      - one-hot e_y  -> class_emb[y]
      - zero vector  -> learned null_emb (for classifier-free guidance)
      - convex mix   -> (1 - a) * class_emb[y1] + a * class_emb[y2]
    """

    def __init__(self, num_classes: int = 10, emb_dim: int = 128) -> None:
        super().__init__()
        self.class_emb = nn.Parameter(torch.randn(num_classes, emb_dim) * 0.05)
        self.null_emb = nn.Parameter(torch.randn(1, emb_dim) * 0.05)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        weight_sum = c.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        emb = c @ self.class_emb + (1.0 - weight_sum) * self.null_emb
        return self.proj(emb)


class ResBlock(nn.Module):
    """Residual convolutional block with GroupNorm and FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        g1 = min(groups, in_ch)
        while in_ch % g1 != 0:
            g1 -= 1
        g2 = min(groups, out_ch)
        while out_ch % g2 != 0:
            g2 -= 1

        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.act(h))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Multi-head spatial self-attention applied at the 7x7 bottleneck for global stroke coherence."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, self.head_dim, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, N)
        q = q.transpose(-1, -2)  # (B, heads, N, head_dim)
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)

        attn = F.scaled_dot_product_attention(q, k, v)  # (B, heads, N, head_dim)
        out = attn.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class ConditionalUnet(nn.Module):
    """Lightweight 28x28 conditional U-Net tailored for KMNIST diffusion.

    Spatial hierarchy: 28x28 -> 14x14 -> 7x7 (with self-attention) -> 14x14 -> 28x28.
    """

    def __init__(
        self,
        in_channels: int = 1,
        n_feat: int = 64,
        num_classes: int = 10,
        cond_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_feat = n_feat
        self.num_classes = num_classes
        self.cond_dim = cond_dim

        # Time & condition embeddings fused into a shared conditioning vector
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_emb = UnifiedConditionEmbedding(num_classes=num_classes, emb_dim=cond_dim)
        self.cond_fuse = nn.Sequential(
            nn.Linear(cond_dim * 2, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # Input stem (28x28)
        self.init_conv = nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=1)

        # Encoder
        self.enc1 = ResBlock(n_feat, n_feat, cond_dim)
        self.down1 = nn.Conv2d(n_feat, n_feat, kernel_size=3, stride=2, padding=1)  # 28 -> 14

        self.enc2 = ResBlock(n_feat, n_feat * 2, cond_dim)
        self.down2 = nn.Conv2d(n_feat * 2, n_feat * 2, kernel_size=3, stride=2, padding=1)  # 14 -> 7

        # Bottleneck (7x7)
        self.mid1 = ResBlock(n_feat * 2, n_feat * 2, cond_dim)
        self.mid_attn = SelfAttention2d(n_feat * 2, num_heads=4)
        self.mid2 = ResBlock(n_feat * 2, n_feat * 2, cond_dim)

        # Decoder (nearest-neighbor upsample + conv to avoid checkerboard artifacts)
        self.up2_conv = nn.Conv2d(n_feat * 2, n_feat * 2, kernel_size=3, padding=1)
        self.dec2 = ResBlock(n_feat * 4, n_feat, cond_dim)

        self.up1_conv = nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1)
        self.dec1 = ResBlock(n_feat * 2, n_feat, cond_dim)

        # Output head
        self.out_head = nn.Sequential(
            nn.GroupNorm(8, n_feat),
            nn.GELU(),
            nn.Conv2d(n_feat, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        if c is None:
            c = torch.zeros((x.shape[0], self.num_classes), device=x.device, dtype=torch.float32)

        t_emb = self.time_mlp(t)
        c_emb = self.cond_emb(c)
        cond = self.cond_fuse(torch.cat([t_emb, c_emb], dim=-1))

        # Encoder
        h0 = self.init_conv(x)
        h1 = self.enc1(h0, cond)  # (B, C, 28, 28)
        d1 = self.down1(h1)       # (B, C, 14, 14)

        h2 = self.enc2(d1, cond)  # (B, 2C, 14, 14)
        d2 = self.down2(h2)       # (B, 2C, 7, 7)

        # Bottleneck
        m = self.mid1(d2, cond)
        m = self.mid_attn(m)
        m = self.mid2(m, cond)

        # Decoder
        u2 = self.up2_conv(F.interpolate(m, scale_factor=2, mode="nearest"))  # (B, 2C, 14, 14)
        u2 = self.dec2(torch.cat([u2, h2], dim=1), cond)                      # (B, C, 14, 14)

        u1 = self.up1_conv(F.interpolate(u2, scale_factor=2, mode="nearest"))  # (B, C, 28, 28)
        u1 = self.dec1(torch.cat([u1, h1], dim=1), cond)                       # (B, C, 28, 28)

        return self.out_head(u1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EMA:
    """Exponential Moving Average tracker for sharper diffusion generation."""

    def __init__(self, model: nn.Module, decay: float = 0.995, warmup_steps: int = 100) -> None:
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            effective_decay = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        else:
            effective_decay = self.decay

        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(effective_decay).add_(m_param.data, alpha=1.0 - effective_decay)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.data.copy_(m_buf.data)
