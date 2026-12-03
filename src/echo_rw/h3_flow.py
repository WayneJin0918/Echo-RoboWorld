"""H3 sampling shapes, shifts and guidance."""

import torch

VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
FRAME_ALIGN_MOD = 17
FRAME_ALIGN_REM = 5
VAE_SPATIAL = 16
SUPPORTED_FPS = 24
AUDIO_LATENT_FPS = 40.0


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


def cfg_warp(uncond: torch.Tensor, cond: torch.Tensor, scale: float) -> torch.Tensor:
    """Online CFG: ``v_u + s (v_c - v_u)``. ``s=1`` is just ``cond``."""
    s = float(scale)
    return uncond + s * (cond - uncond)
