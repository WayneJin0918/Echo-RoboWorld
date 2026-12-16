# SPDX-License-Identifier: Apache-2.0
"""Approximate H3 decoder vendored from FastVideo's minimax_h3_taeh3.py.

Architecture and temporal mapping adapted from madebyollin/taehv at
62f7591f59dfbb4c3c02b7a621d180a9eeaba26c (MIT, Ollin Boer Bohan).
Consumes normalized diffusion latents, without full VAE mean/std or pixel
denormalization. Only torch and safetensors are required.

MIT License
Copyright (c) 2025 Ollin Boer Bohan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as functional

logger = logging.getLogger(__name__)

TAEH3_REVISION = "62f7591f59dfbb4c3c02b7a621d180a9eeaba26c"
TAEH3_URL = f"https://raw.githubusercontent.com/madebyollin/taehv/{TAEH3_REVISION}/safetensors/taeh3.safetensors"
TAEH3_SHA256 = "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"
VIDEO_DECODE_BACKENDS = ("h3-vae", "taeh3")
DEFAULT_VIDEO_DECODE_BACKEND = "taeh3"
REPO_CHECKPOINT = Path(__file__).resolve().parents[2] / "third_party/taeh3.safetensors"

_EXPECTED_SHAPES: dict[str, tuple[int, ...]] = {
    "decoder.1.weight": (256, 24, 3, 3),
    "decoder.1.bias": (256,),
    "decoder.7.conv.weight": (256, 256, 1, 1),
    "decoder.8.weight": (128, 256, 3, 3),
    "decoder.13.conv.weight": (256, 128, 1, 1),
    "decoder.14.weight": (64, 128, 3, 3),
    "decoder.19.conv.weight": (128, 64, 1, 1),
    "decoder.20.weight": (64, 64, 3, 3),
    "decoder.22.weight": (12, 64, 3, 3),
    "decoder.22.bias": (12,),
}
for _index, _channels in ((3, 256), (4, 256), (5, 256), (9, 128), (10, 128), (11, 128), (15, 64), (16, 64), (17, 64)):
    for _layer in (0, 2, 4):
        _prefix = f"decoder.{_index}.conv.{_layer}"
        _EXPECTED_SHAPES[f"{_prefix}.weight"] = (_channels, _channels * (2 if _layer == 0 else 1), 3, 3)
        _EXPECTED_SHAPES[f"{_prefix}.bias"] = (_channels,)


def resolve_video_decode_backend(backend: str | None = None, *, default: str = "h3-vae") -> str:
    selected = backend if backend is not None else os.environ.get("ECHO_H3_VIDEO_DECODE_BACKEND", default)
    if selected not in VIDEO_DECODE_BACKENDS:
        raise ValueError(f"Unknown H3 video decode backend {selected!r}; expected {VIDEO_DECODE_BACKENDS}")
    return selected


def decode_provenance_fields(backend: str | None, expected: str | None = None) -> dict:
    if backend not in VIDEO_DECODE_BACKENDS:
        raise ValueError(f"Missing or invalid video_decode_backend: {backend!r}")
    if expected is not None and backend != expected:
        raise ValueError(f"Video decode backend mismatch: expected {expected}, got {backend}")
    return {"video_decode_backend": backend, "video_decode_approximate": backend == "taeh3"}


def require_decode_provenance(record: dict, expected: str | None = None) -> dict:
    fields = decode_provenance_fields(record.get("video_decode_backend"), expected)
    if record.get("video_decode_approximate") is not fields["video_decode_approximate"]:
        raise ValueError(f"Missing or inconsistent video_decode_approximate for {fields['video_decode_backend']}")
    return fields


def _checkpoint_identity(path: Path) -> tuple[int, ...]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=8)
def _checkpoint_sha256(path: Path, identity: tuple[int, ...]) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    if _checkpoint_identity(path) != identity:
        raise RuntimeError(f"TAEH3 checkpoint changed during verification: {path}")
    return hasher.hexdigest()


def ensure_taeh3_checkpoint(checkpoint_path: str | Path | None = None) -> Path:
    """Resolve local weights or atomically download and verify pinned weights."""
    path, _ = _resolve_taeh3_checkpoint(checkpoint_path)
    return path


def _resolve_taeh3_checkpoint(checkpoint_path: str | Path | None) -> tuple[Path, tuple[int, ...]]:
    explicit = checkpoint_path if checkpoint_path is not None else os.environ.get("ECHO_TAEH3_CHECKPOINT")
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"TAEH3 checkpoint not found: {path}")
        if path.suffix != ".safetensors":
            raise ValueError("The TAEH3 decoder requires a .safetensors checkpoint.")
        path = path.resolve()
        return path, _checkpoint_identity(path)
    path = REPO_CHECKPOINT if REPO_CHECKPOINT.exists() else Path.home() / ".cache/fastvideo/taehv/taeh3.safetensors"
    path = path.resolve()

    def verify(candidate: Path) -> tuple[int, ...]:
        identity = _checkpoint_identity(candidate)
        if _checkpoint_sha256(candidate, identity) != TAEH3_SHA256:
            raise RuntimeError(f"TAEH3 checkpoint failed SHA-256 verification: {candidate}")
        return identity

    if path.exists():
        return path, verify(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as temporary_file:
        temporary = Path(temporary_file.name)
    try:
        with urllib.request.urlopen(TAEH3_URL, timeout=60) as response, temporary.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        verify(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info("Cached TAEH3 checkpoint at %s", path)
    return path, verify(path)


class TorchTAEH3Decoder:
    """Decode H3 NTCHW latents with bounded temporal feature memory."""

    def __init__(self, checkpoint_path: str | Path, *, dtype: torch.dtype = torch.float32) -> None:
        from safetensors.torch import load_file

        raw = load_file(str(checkpoint_path))
        actual = {key for key in raw if key.startswith("decoder.")}
        if actual != set(_EXPECTED_SHAPES):
            raise ValueError(f"TAEH3 decoder keys mismatch: missing={set(_EXPECTED_SHAPES) - actual}, "
                             f"unexpected={actual - set(_EXPECTED_SHAPES)}")
        self.dtype = dtype
        self.weights: dict[str, torch.Tensor] = {}
        for key, shape in _EXPECTED_SHAPES.items():
            value = raw[key]
            if tuple(value.shape) != shape:
                raise ValueError(f"TAEH3 weight {key} has shape {tuple(value.shape)}, expected {shape}")
            if not torch.isfinite(value).all():
                raise ValueError(f"TAEH3 weight {key} contains nonfinite values")
            self.weights[key] = value.detach().to(dtype=dtype).contiguous()

    def to(self, device: torch.device) -> "TorchTAEH3Decoder":
        self.weights = {key: value.to(device=device, non_blocking=True) for key, value in self.weights.items()}
        return self

    def _conv(self, features: torch.Tensor, name: str) -> torch.Tensor:
        weight = self.weights[f"{name}.weight"]
        bias = self.weights.get(f"{name}.bias")
        return functional.conv2d(features, weight, bias, padding=weight.shape[-1] // 2)

    def _chunk(self, features: torch.Tensor, memory: dict[int, torch.Tensor]) -> torch.Tensor:
        batch, time, channels, height, width = features.shape
        features = features.reshape(batch * time, channels, height, width)
        features = functional.relu(self._conv(torch.tanh(features / 3.0) * 3.0, "decoder.1"))
        for indices, grow, projection, stride in (((3, 4, 5), 7, 8, 1), ((9, 10, 11), 13, 14, 2), ((15, 16, 17), 19, 20, 2)):
            for index in indices:
                frame_batch, channels, height, width = features.shape
                sequence = features.reshape(batch, -1, channels, height, width)
                previous = memory.get(index)
                if previous is None:
                    previous = torch.zeros_like(sequence[:, :1])
                past = torch.cat([previous, sequence[:, :-1]], dim=1).reshape_as(features)
                memory[index] = sequence[:, -1:].contiguous()
                residual = torch.cat([features, past], dim=1)
                for layer in (0, 2, 4):
                    residual = self._conv(residual, f"decoder.{index}.conv.{layer}")
                    if layer != 4:
                        residual = functional.relu(residual)
                features = functional.relu(features + residual)
            frame_batch, channels, height, width = features.shape
            features = functional.interpolate(features, scale_factor=2, mode="nearest")
            features = self._conv(features, f"decoder.{grow}.conv")
            features = features.reshape(frame_batch, stride, channels, height * 2, width * 2)
            features = features.reshape(frame_batch * stride, channels, height * 2, width * 2)
            features = self._conv(features, f"decoder.{projection}")
        features = self._conv(functional.relu(features), "decoder.22")
        features = functional.pixel_shuffle(features, 2).clamp(0, 1)
        _, channels, height, width = features.shape
        return features.reshape(batch, -1, channels, height, width)

    @torch.no_grad()
    def decode_ntchw(self, latents: torch.Tensor, *, chunk_size: int = 5) -> torch.Tensor:
        """Return NTCHW RGB in [0, 1] for valid 5*k-3 latent lengths."""
        if latents.ndim != 5 or latents.shape[2] != 24 or min(latents.shape) <= 0:
            raise ValueError(f"Expected nonempty NTCHW H3 latents with 24 channels, got {tuple(latents.shape)}")
        if latents.shape[1] % 5 != 2:
            raise ValueError("H3 latent time must be 5*k-3, for example 2, 7, or 37.")
        if chunk_size < 1:
            raise ValueError("TAEH3 chunk_size must be positive.")
        features = latents.to(dtype=self.dtype)
        memory: dict[int, torch.Tensor] = {}
        frames: list[torch.Tensor] = []
        for start in range(0, features.shape[1], chunk_size):
            decoded = self._chunk(features[:, start:start + chunk_size], memory)
            keep = [index for index in range(decoded.shape[1]) if (start * 4 + index) % 20 >= 3]
            frames.append(decoded[:, keep])
        return torch.cat(frames, dim=1)


_DECODER_CACHE: dict[tuple[Path, str, torch.dtype], tuple[tuple[int, ...], TorchTAEH3Decoder]] = {}


@torch.no_grad()
def decode_ncthw_latents_taeh3(
    latents: torch.Tensor,
    *,
    device: torch.device,
    checkpoint_path: str | Path | None = None,
    chunk_size: int = 5,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode normalized NCTHW diffusion latents into NCTHW RGB in [0, 1]."""
    taeh3_decoded_pixel_shape(latents.shape)
    checkpoint, identity = _resolve_taeh3_checkpoint(checkpoint_path)
    cache_key = (checkpoint, str(device), dtype)
    entry = _DECODER_CACHE.get(cache_key)
    if entry is None or entry[0] != identity:
        decoder = TorchTAEH3Decoder(checkpoint, dtype=dtype).to(device)
        if _checkpoint_identity(checkpoint) != identity:
            raise RuntimeError(f"TAEH3 checkpoint changed during decoder load: {checkpoint}")
        _DECODER_CACHE[cache_key] = (identity, decoder)
    else:
        decoder = entry[1]
    ntchw = latents.to(device=device, dtype=dtype).permute(0, 2, 1, 3, 4).contiguous()
    rgb = decoder.decode_ntchw(ntchw, chunk_size=chunk_size)
    return rgb.permute(0, 2, 1, 3, 4).contiguous()


def taeh3_decoded_pixel_shape(latent_shape: tuple[int, ...] | torch.Size) -> tuple[int, int, int, int, int]:
    """Return NCTHW pixel shape (16x spatial, drop 3 of every 20 raw frames)."""
    if len(latent_shape) != 5 or min(latent_shape) <= 0:
        raise ValueError(f"MiniMax-H3 latents must be nonempty and five-dimensional, got {tuple(latent_shape)}")
    batch, channels, latent_frames, latent_height, latent_width = map(int, latent_shape)
    if channels != 24:
        raise ValueError(f"TAEH3 latents must have 24 channels, got {channels}.")
    if latent_frames % 5 != 2:
        raise ValueError(f"H3 latent time must be 5*k-3, got {latent_frames}.")
    kept = sum(1 for index in range(latent_frames * 4) if index % 20 >= 3)
    return (batch, 3, kept, latent_height * 16, latent_width * 16)
