"""Rectified-flow / flow-matching on future frames only (i2v).

Context frame index 0 stays clean and is not in the loss — same idea as
NanoWM n_context_frames=1 and Omni first_frame_conditioning_p=1.0.
"""

from __future__ import annotations

import torch


def flow_mix(x: torch.Tensor, n_context: int = 1):
    """Return (x_t, t, target). t=0 on context frames."""
    b, frames, _, _, _ = x.shape
    noise = torch.randn_like(x)
    t = torch.rand(b, frames, device=x.device, dtype=x.dtype)
    t[:, :n_context] = 0
    t_ = t[:, :, None, None, None]
    x_t = (1.0 - t_) * x + t_ * noise
    x_t = x_t.clone()
    x_t[:, :n_context] = x[:, :n_context]
    target = noise - x
    return x_t, t, target


def flow_loss(pred: torch.Tensor, target: torch.Tensor, n_context: int = 1) -> torch.Tensor:
    err = (pred[:, n_context:] - target[:, n_context:]) ** 2
    return err.mean()


@torch.no_grad()
def flow_sample(model, video: torch.Tensor, action: torch.Tensor, n_context: int = 1, steps: int = 8):
    """Euler from noise to data; keep context frames equal to the given first frames."""
    x = torch.randn_like(video)
    x[:, :n_context] = video[:, :n_context]
    b, frames = video.shape[:2]
    dt = 1.0 / max(steps, 1)
    for i in range(steps):
        t_val = 1.0 - i * dt
        t = torch.full((b, frames), t_val, device=video.device, dtype=video.dtype)
        t[:, :n_context] = 0
        vel = model(x, t, action)
        x = x - dt * vel
        x[:, :n_context] = video[:, :n_context]
    return x.clamp(-1, 1)
