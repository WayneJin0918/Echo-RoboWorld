"""MiniMax H3 rectified-flow conventions.

Official FL2VA is CFG-distilled. DiffSynth inference feeds the DiT
``t = 1 - sigma`` and then **negates** the raw DiT velocity before the
scheduler step (``model_fn_minimax_h3`` returns ``-v``). Training must
regress the raw DiT head onto the data-ward target, not Wan/SD3's
``epsilon - x0``.

Positive convention (H3 official, the one that must fall on a freeze-body
heads-only probe):

- ``t = 1 - sigma``  (t=1 clean, t=0 noise)
- raw DiT target ``v = x0 - eps``
- ``x_t = (1 - sigma) x0 + sigma eps``
- reconstruct ``x0 = x_t + (1 - t) v``

Negative convention = Wan habit: flip both ``t`` and ``v``.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F


VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
NUM_TRAIN_TIMESTEPS = 1000
FRAME_ALIGN_MOD = 17
FRAME_ALIGN_REM = 5
VAE_SPATIAL = 16
VAE_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32
AUDIO_CHANNELS = 2
SUPPORTED_FPS = 24.0
AUDIO_LATENT_FPS = 40.0

Convention = Literal["pos", "neg"]


def align_frame_count(num_frames: int) -> int:
    """H3 hard constraint: ``num_frames % 17 == 5`` (22, 39, 56, ...)."""
    current = max(int(num_frames), 1)
    while current % FRAME_ALIGN_MOD != FRAME_ALIGN_REM:
        current += 1
    return current


def video_latent_t(num_frames: int) -> int:
    frames = align_frame_count(num_frames)
    if frames <= 5:
        return 2
    return ((frames - 5) // 17) * 5 + 2


def audio_latent_t(num_frames: int) -> int:
    frames = align_frame_count(num_frames)
    return int(round(float(frames) / SUPPORTED_FPS * AUDIO_LATENT_FPS))


def latent_hw(height: int, width: int) -> tuple[int, int]:
    if height % 32 != 0 or width % 32 != 0:
        raise ValueError(f"H3 canvas must be divisible by 32, got {height}x{width}")
    return height // VAE_SPATIAL, width // VAE_SPATIAL


def placeholder_audio_latents(num_frames: int, *, device=None, dtype=None) -> torch.Tensor:
    """Stereo audio latent zeros. Train with audio loss weight 0."""
    ta = audio_latent_t(num_frames)
    return torch.zeros(AUDIO_CHANNELS, AUDIO_LATENT_CHANNELS, ta, device=device, dtype=dtype)


def shift_sigma(u: torch.Tensor, shift: float) -> torch.Tensor:
    """``sigma = shift * u / (1 + (shift - 1) * u)``, u in [0, 1]."""
    u = u.clamp(0.0, 1.0)
    return shift * u / (1.0 + (shift - 1.0) * u)


def u_from_sigma(sigma: torch.Tensor | float, shift: float) -> torch.Tensor:
    """Inverse of ``shift_sigma``. ``sigma`` in [0, 1] → ``u`` in [0, 1]."""
    if not torch.is_tensor(sigma):
        sigma = torch.as_tensor(sigma, dtype=torch.float32)
    sigma = sigma.to(dtype=torch.float32).clamp(0.0, 1.0)
    s = float(shift)
    if s <= 0:
        raise ValueError(f"shift must be > 0, got {shift!r}")
    # sigma = s*u / (1+(s-1)*u)  →  u = sigma / (s - (s-1)*sigma)
    return sigma / (s - (s - 1.0) * sigma).clamp_min(1e-12)


def sample_u(
    *shape: int,
    device=None,
    dtype=None,
    generator=None,
    low: float = 0.0,
    high: float = 1.0,
) -> torch.Tensor:
    """Uniform ``u`` on ``[low, high] ⊆ [0, 1]``. Default is full [0, 1]."""
    lo = float(low)
    hi = float(high)
    if not (0.0 <= lo < hi <= 1.0 + 1e-12):
        raise ValueError(f"sample_u needs 0 <= low < high <= 1, got [{lo}, {hi}]")
    hi = min(hi, 1.0)
    base = torch.rand(*shape, device=device, dtype=dtype, generator=generator)
    if lo <= 0.0 and hi >= 1.0:
        return base
    return lo + (hi - lo) * base


def noise_xt(x0: torch.Tensor, eps: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Shared linear interpolation. Broadcasts ``sigma`` onto ``x0``."""
    sigma = _as_noise_scale(sigma, x0)
    return (1.0 - sigma) * x0 + sigma * eps


def _as_noise_scale(sigma: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    sigma = sigma.to(device=ref.device, dtype=ref.dtype)
    while sigma.ndim < ref.ndim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def time_for(sigma: torch.Tensor, convention: Convention) -> torch.Tensor:
    sigma = sigma.to(dtype=torch.float32)
    if convention == "pos":
        return 1.0 - sigma
    if convention == "neg":
        return sigma
    raise ValueError(f"unknown convention {convention!r}")


def dit_target(x0: torch.Tensor, eps: torch.Tensor, convention: Convention) -> torch.Tensor:
    """Raw DiT output target (before DiffSynth's ``model_fn`` negate)."""
    if convention == "pos":
        return x0 - eps
    if convention == "neg":
        return eps - x0
    raise ValueError(f"unknown convention {convention!r}")


def modelfn_target(x0: torch.Tensor, eps: torch.Tensor, convention: Convention) -> torch.Tensor:
    """Target for ``model_fn_minimax_h3`` output (already negated)."""
    return -dit_target(x0, eps, convention)


def video_x0_from_modelfn(xt: torch.Tensor, pred: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Invert ``model_fn`` (``-(x0-eps)``) on the linear path: ``x0 = xt - σ pred``."""
    sigma = _as_noise_scale(sigma, xt)
    return xt - sigma * pred


def use_x0_loss(mode: str, sigma: float, sigma_min: float = 0.5) -> bool:
    """``x0`` always. ``x0_hi`` only at ``σ >= sigma_min``. ``velocity`` never."""
    name = str(mode or "velocity").lower()
    if name == "x0":
        return True
    if name == "x0_hi":
        return float(sigma) >= float(sigma_min)
    if name == "velocity":
        return False
    raise ValueError(f"loss_prediction must be velocity|x0|x0_hi, got {mode!r}")


def reconstruct_x0(xt: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """H3 official: ``x0 = xt + (1 - t) v`` with data-ward ``v``."""
    t = _as_noise_scale(t, xt)
    return xt + (1.0 - t) * velocity


def scheduler_step(xt: torch.Tensor, model_fn_out: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor) -> torch.Tensor:
    """Official FlowMatchScheduler.step: ``x <- x + model_fn_out * (sigma' - sigma)``."""
    sigma = _as_noise_scale(sigma, xt)
    sigma_next = _as_noise_scale(sigma_next, xt)
    return xt + model_fn_out * (sigma_next - sigma)


def cfg_warp(uncond: torch.Tensor, cond: torch.Tensor, scale: float) -> torch.Tensor:
    """Online CFG: ``v_u + s (v_c - v_u)``. ``s=1`` is just ``cond``."""
    s = float(scale)
    return uncond + s * (cond - uncond)


def guidance_fit_pred(cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """LynnReal guided target: ``(v_c + (w-1) stopgrad(v_∅)) / w``.

    Gradients flow only through ``cond``. ``w=1`` is ``cond``.
    """
    w = float(scale)
    if w == 1.0:
        return cond
    return (cond + (w - 1.0) * uncond.detach()) / w


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred.float(), target.float())


def motion_weight_map(x0: torch.Tensor, scale: float) -> torch.Tensor:
    """Per-token weight ``1 + scale * |x0_t - x0_0| / mean``. ``x0`` is [B,C,T,H,W] or [C,T,H,W]."""
    if float(scale) <= 0:
        return torch.ones_like(x0[:, :1] if x0.ndim == 5 else x0[:1])
    video = x0 if x0.ndim == 5 else x0.unsqueeze(0)
    first = video[:, :, :1]
    motion = (video - first).abs().mean(dim=1, keepdim=True)
    norm = motion.mean().clamp_min(1e-6)
    weight = 1.0 + float(scale) * (motion / norm)
    return weight if x0.ndim == 5 else weight[0]


def motion_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    x0: torch.Tensor,
    scale: float,
    gate: torch.Tensor | None = None,
    ee_weight: float = 0.0,
) -> torch.Tensor:
    """Uniform MSE when both scales are 0.

    ``scale`` upweights cells that moved vs frame 0. ``gate`` (EE heat in
    ``[0, 1]``) keeps that extra motion boost off the background.
    ``ee_weight`` adds ``ee_weight * gate`` on top so the EE crop is the
    main term even when the background barely moved.
    """
    pred_f = pred.float()
    tgt_f = target.float()
    if pred_f.shape != tgt_f.shape:
        return mse(pred, target)
    use_motion = float(scale) > 0
    use_ee = float(ee_weight) > 0 and gate is not None
    if not use_motion and not use_ee:
        return mse(pred, target)
    if use_motion:
        weight = motion_weight_map(x0.to(device=pred_f.device, dtype=pred_f.dtype), scale)
        while weight.ndim < pred_f.ndim:
            weight = weight.unsqueeze(0)
        if gate is not None:
            g = torch.as_tensor(gate, device=weight.device, dtype=weight.dtype).clamp(0.0, 1.0)
            while g.ndim < weight.ndim:
                g = g.unsqueeze(0)
            try:
                if g.shape != weight.shape:
                    g = g.expand_as(weight)
            except RuntimeError:
                return mse(pred, target)
            weight = 1.0 + (weight - 1.0) * g
    else:
        weight = torch.ones(
            pred_f.shape[0],
            1,
            *pred_f.shape[2:],
            device=pred_f.device,
            dtype=pred_f.dtype,
        ) if pred_f.ndim >= 3 else torch.ones_like(pred_f)
        while weight.ndim < pred_f.ndim:
            weight = weight.unsqueeze(0)
    if use_ee:
        g = torch.as_tensor(gate, device=weight.device, dtype=weight.dtype).clamp(0.0, 1.0)
        while g.ndim < weight.ndim:
            g = g.unsqueeze(0)
        try:
            if g.shape != weight.shape:
                g = g.expand_as(weight)
        except RuntimeError:
            return mse(pred, target)
        weight = weight + float(ee_weight) * g
    if weight.shape != pred_f.shape:
        try:
            weight = weight.expand_as(pred_f)
        except RuntimeError:
            return mse(pred, target)
    return ((pred_f - tgt_f).pow(2) * weight).mean()


def dual_losses(pred_dit: torch.Tensor, x0: torch.Tensor, eps: torch.Tensor) -> dict[str, torch.Tensor]:
    """Evaluate both conventions on one raw-DiT prediction."""
    return {
        "loss_pos": mse(pred_dit, dit_target(x0, eps, "pos")),
        "loss_neg": mse(pred_dit, dit_target(x0, eps, "neg")),
    }
