"""Tiny action-conditioned video transformer (NanoWM-shaped, not a copy).

Pixel-space, no VAE. First frame is context; remaining frames are generated.
Action is per-frame and added after the action embedder (zero-init out-proj).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ActionEmbedder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.mlp(action)


class Block(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class EchoVideoWM(nn.Module):
    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        hidden_size: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        num_frames: int = 4,
        action_dim: int = 7,
    ):
        super().__init__()
        assert image_size % patch_size == 0
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.in_channels = in_channels
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid

        self.patch_embed = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.action_embedder = ActionEmbedder(action_dim, hidden_size)
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frame_embed = nn.Parameter(torch.zeros(1, num_frames, 1, hidden_size))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_patches, hidden_size))
        self.blocks = nn.ModuleList([Block(hidden_size, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, patch_size * patch_size * in_channels)
        nn.init.normal_(self.frame_embed, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    @staticmethod
    def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
        return emb

    def forward(self, x: torch.Tensor, t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, C, H, W] noisy (or mixed) clip
        t: [B, T] per-frame flow time in [0, 1]; context frames should be 0
        action: [B, T, A]
        """
        b, frames, c, h, w = x.shape
        xt = x.reshape(b * frames, c, h, w)
        tokens = self.patch_embed(xt)
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens.reshape(b, frames, self.num_patches, -1)
        hidden = tokens.shape[-1]
        tokens = tokens + self.pos_embed + self.frame_embed[:, :frames]

        t_emb = self.time_embed(self._timestep_embedding(t.reshape(-1), hidden))
        t_emb = t_emb.reshape(b, frames, 1, hidden)
        a_emb = self.action_embedder(action).unsqueeze(2)
        tokens = tokens + t_emb + a_emb

        seq = tokens.reshape(b, frames * self.num_patches, hidden)
        for block in self.blocks:
            seq = block(seq)
        seq = self.norm(seq)
        patches = self.head(seq)
        patches = patches.reshape(b, frames, self.grid, self.grid, c, self.patch_size, self.patch_size)
        patches = patches.permute(0, 1, 4, 2, 5, 3, 6)
        return patches.reshape(b, frames, c, h, w)
