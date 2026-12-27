"""Gaussian Diffusion engine supporting Linear/Cosine schedules, DDPM, DDIM, CFG, and RePaint Inpainting."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import make_one_hot


def build_beta_schedule(timesteps: int, schedule: str = "cosine") -> torch.Tensor:
    """Construct float32 variance schedule betas in (0, 1) of length `timesteps`."""
    if schedule == "linear":
        # Rescale beta bounds proportionally to 1000 / T so final SNR stays near zero across T
        scale = 1000.0 / float(timesteps)
        beta_start = min(1e-4 * scale, 0.999)
        beta_end = min(0.02 * scale, 0.999)
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
    elif schedule == "cosine":
        # Nichol & Dhariwal (2021) cosine schedule computed in float64 on CPU then cast to float32
        s = 0.008
        t_lin = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64) / float(timesteps)
        alphas_cumprod = torch.cos((t_lin + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = betas.clamp(1e-4, 0.999).to(torch.float32)
    else:
        raise ValueError(f"Unsupported schedule '{schedule}'. Choose 'linear' or 'cosine'.")
    return betas


class GaussianDiffusion(nn.Module):
    """Unified 0-indexed Gaussian Diffusion process (t in {0, ..., T-1})."""

    def __init__(self, timesteps: int = 500, schedule: str = "cosine", num_classes: int = 10) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.schedule = schedule
        self.num_classes = num_classes

        betas = build_beta_schedule(timesteps, schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Posterior q(x_{t-1} | x_t, x_0) coefficients
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        # Register all buffers strictly in float32 for Apple MPS compatibility
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_one_minus_betas", torch.sqrt(alphas))
        self.register_buffer("sqrt_betas", torch.sqrt(betas))
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_std", torch.sqrt(posterior_variance.clamp(min=0.0)))
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    @staticmethod
    def _extract(buf: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        out = buf.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward diffusion q(x_t | x_0) = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_ab * x_0 + sqrt_one_minus_ab * noise

    def training_loss(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        labels: torch.Tensor,
        p_uncond: float = 0.1,
    ) -> torch.Tensor:
        """Compute simplified DDPM noise-prediction MSE loss with random condition dropout for CFG."""
        bsz = x_0.shape[0]
        device = x_0.device
        t = torch.randint(0, self.timesteps, (bsz,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise)

        c = make_one_hot(labels, self.num_classes).to(device)
        if p_uncond > 0.0:
            drop_mask = torch.rand((bsz, 1), device=device) < p_uncond
            c = c.masked_fill(drop_mask, 0.0)

        pred_noise = model(x_t, t, c)
        return F.mse_loss(pred_noise, noise)

    def predict_eps_cfg(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        cfg_scale: float = 0.0,
    ) -> torch.Tensor:
        """Batched classifier-free guidance noise prediction: (1 + w) * eps_c - w * eps_uncond."""
        bsz = x_t.shape[0]
        if c is None:
            c_null = torch.zeros((bsz, self.num_classes), device=x_t.device, dtype=torch.float32)
            return model(x_t, t, c_null)

        if cfg_scale == 0.0 or float(c.abs().sum().item()) == 0.0:
            return model(x_t, t, c)

        c_null = torch.zeros_like(c)
        x_in = torch.cat([x_t, x_t], dim=0)
        t_in = torch.cat([t, t], dim=0)
        c_in = torch.cat([c, c_null], dim=0)
        eps_cond, eps_uncond = model(x_in, t_in, c_in).chunk(2, dim=0)
        return (1.0 + cfg_scale) * eps_cond - cfg_scale * eps_uncond

    def _predict_x0_from_eps(self, x_t: torch.Tensor, t_idx: int, eps: torch.Tensor) -> torch.Tensor:
        sqrt_ab = self.sqrt_alphas_cumprod[t_idx]
        sqrt_one_minus_ab = self.sqrt_one_minus_alphas_cumprod[t_idx]
        return (x_t - sqrt_one_minus_ab * eps) / sqrt_ab

    @torch.no_grad()
    def p_sample_ddpm_step(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t_idx: int,
        c: Optional[torch.Tensor] = None,
        cfg_scale: float = 0.0,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Single stochastic reverse DDPM step from t_idx -> t_idx - 1."""
        bsz = x_t.shape[0]
        t_tensor = torch.full((bsz,), t_idx, device=x_t.device, dtype=torch.long)
        eps = self.predict_eps_cfg(model, x_t, t_tensor, c, cfg_scale)
        x0_pred = self._predict_x0_from_eps(x_t, t_idx, eps)
        if clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)

        mean = self.posterior_mean_coef1[t_idx] * x0_pred + self.posterior_mean_coef2[t_idx] * x_t
        if t_idx == 0:
            return mean
        noise = torch.randn_like(x_t)
        return mean + self.posterior_std[t_idx] * noise

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        c: Optional[torch.Tensor] = None,
        cfg_scale: float = 2.0,
        x_init: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Full T-step stochastic DDPM sampling."""
        device = self.betas.device
        x = x_init.clone().to(device) if x_init is not None else torch.randn(shape, device=device)
        if c is not None:
            c = c.to(device)

        for t_idx in range(self.timesteps - 1, -1, -1):
            x = self.p_sample_ddpm_step(model, x, t_idx, c=c, cfg_scale=cfg_scale, clip_denoised=clip_denoised)
        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        c: Optional[torch.Tensor] = None,
        steps: int = 50,
        eta: float = 0.0,
        cfg_scale: float = 2.0,
        x_init: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Accelerated non-Markovian DDIM sampling (eta=0 is deterministic)."""
        device = self.betas.device
        x = x_init.clone().to(device) if x_init is not None else torch.randn(shape, device=device)
        if c is not None:
            c = c.to(device)

        steps = min(steps, self.timesteps)
        times = np.linspace(0, self.timesteps - 1, steps, dtype=int)[::-1]
        times_prev = np.append(times[1:], -1)
        bsz = shape[0]

        for t_idx, t_prev_idx in zip(times, times_prev):
            t_idx = int(t_idx)
            t_prev_idx = int(t_prev_idx)
            t_tensor = torch.full((bsz,), t_idx, device=device, dtype=torch.long)

            eps = self.predict_eps_cfg(model, x, t_tensor, c, cfg_scale)
            alpha_bar_t = self.alphas_cumprod[t_idx]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev_idx]
                if t_prev_idx >= 0
                else torch.tensor(1.0, device=device, dtype=torch.float32)
            )

            x0_pred = (x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
            if clip_denoised:
                x0_pred = x0_pred.clamp(-1.0, 1.0)
                # Re-derive bounded noise consistent with clipped x0_pred
                eps = (x - torch.sqrt(alpha_bar_t) * x0_pred) / torch.sqrt(1.0 - alpha_bar_t)

            if t_prev_idx < 0:
                x = x0_pred
                break

            sigma = eta * torch.sqrt(
                ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                * (1.0 - alpha_bar_t / alpha_bar_prev).clamp(min=0.0)
            )
            dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma ** 2).clamp(min=0.0)) * eps
            noise = torch.randn_like(x) if eta > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + sigma * noise

        return x.clamp(-1.0, 1.0)

    @torch.no_grad()
    def sample_inpaint(
        self,
        model: nn.Module,
        x_ref: torch.Tensor,
        mask: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        cfg_scale: float = 2.0,
        resample_steps: int = 3,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Training-free RePaint inpainting for damaged ancient Kuzushiji glyphs.

        Args:
            x_ref: Reference image tensor (B, 1, 28, 28) in [-1, 1].
            mask: Binary mask (B, 1, 28, 28) where 1 = known intact ink, 0 = damaged area to restore.
            c: Optional class condition (B, 10); pass None for unconditional diverse restoration.
            cfg_scale: Classifier-free guidance scale (ignored if c is None).
            resample_steps: RePaint local harmonize repetitions U per timestep.
        """
        device = self.betas.device
        x_ref = x_ref.to(device)
        mask = mask.to(device)
        if c is not None:
            c = c.to(device)

        x = x_init.clone().to(device) if x_init is not None else torch.randn_like(x_ref)
        bsz = x_ref.shape[0]

        for t_idx in range(self.timesteps - 1, -1, -1):
            for u in range(resample_steps):
                # 1. Denoise unknown region from t -> t - 1
                x_unknown = self.p_sample_ddpm_step(
                    model, x, t_idx, c=c, cfg_scale=cfg_scale if c is not None else 0.0
                )

                # 2. Sample known region at t - 1 (clean x_ref at final step t_idx == 0)
                if t_idx > 0:
                    t_prev_tensor = torch.full((bsz,), t_idx - 1, device=device, dtype=torch.long)
                    x_known = self.q_sample(x_ref, t_prev_tensor)
                else:
                    x_known = x_ref

                # 3. Fuse intact and generated parts
                x = mask * x_known + (1.0 - mask) * x_unknown

                # 4. RePaint forward jump q(x_t | x_{t-1}) for boundary harmonization
                if u < resample_steps - 1 and t_idx > 0:
                    noise = torch.randn_like(x)
                    x = self.sqrt_one_minus_betas[t_idx] * x + self.sqrt_betas[t_idx] * noise

        return x.clamp(-1.0, 1.0)
