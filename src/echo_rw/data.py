"""Robotic clip dataset: video [T,3,H,W] in [-1,1] + action [T,A].

Two sources, both local to this repo:

- ``synthetic``: always-on smoke data (no RT-1 / CSGO download).
- ``clips``: directory of ``.pt`` files, each a dict with ``video`` and ``action``.
"""

from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import Dataset


class SyntheticRobotClips(Dataset):
    """Moving square whose velocity is the 2-D action; remaining dims are 0."""

    def __init__(
        self,
        length: int = 256,
        num_frames: int = 4,
        image_size: int = 64,
        action_dim: int = 7,
        seed: int = 0,
    ):
        self.length = length
        self.num_frames = num_frames
        self.image_size = image_size
        self.action_dim = action_dim
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        h = self.image_size
        video = torch.zeros(self.num_frames, 3, h, h)
        action = torch.zeros(self.num_frames, self.action_dim)
        y = int(torch.randint(8, h - 16, (1,), generator=self.rng))
        x = int(torch.randint(8, h - 16, (1,), generator=self.rng))
        vx = float(torch.randn(1, generator=self.rng)) * 2
        vy = float(torch.randn(1, generator=self.rng)) * 2
        for t in range(self.num_frames):
            action[t, 0] = vx / 4
            action[t, 1] = vy / 4
            yy, xx = int(max(0, min(h - 8, y))), int(max(0, min(h - 8, x)))
            video[t, :, yy : yy + 8, xx : xx + 8] = 1.0
            x += vx
            y += vy
        video = video * 2 - 1
        return {"video": video, "action": action, "name": f"synth_{idx}"}


class ClipDirDataset(Dataset):
    def __init__(self, root: str, num_frames: int, action_dim: int):
        self.files = sorted(Path(root).glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"no .pt clips under {root}")
        self.num_frames = num_frames
        self.action_dim = action_dim

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        payload = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        video = payload["video"].float()
        action = payload["action"].float()
        if video.ndim != 4:
            raise ValueError(f"video must be [T,C,H,W], got {tuple(video.shape)}")
        video = video[: self.num_frames]
        action = action[: self.num_frames]
        if action.shape[-1] < self.action_dim:
            pad = torch.zeros(action.shape[0], self.action_dim - action.shape[-1])
            action = torch.cat([action, pad], dim=-1)
        elif action.shape[-1] > self.action_dim:
            action = action[..., : self.action_dim]
        return {"video": video, "action": action, "name": self.files[idx].stem}


def build_dataset(cfg) -> Dataset:
    kind = cfg["data"]["kind"]
    num_frames = int(cfg["model"]["num_frames"])
    action_dim = int(cfg["model"]["action_dim"])
    image_size = int(cfg["model"]["image_size"])
    if kind == "synthetic":
        return SyntheticRobotClips(
            length=int(cfg["data"].get("length", 256)),
            num_frames=num_frames,
            image_size=image_size,
            action_dim=action_dim,
            seed=int(cfg["data"].get("seed", 0)),
        )
    if kind == "clips":
        root = cfg["data"].get("root")
        if not root:
            raise ValueError("data.root is required for kind=clips")
        return ClipDirDataset(root, num_frames, action_dim)
    raise ValueError(f"unknown data.kind={kind}")
