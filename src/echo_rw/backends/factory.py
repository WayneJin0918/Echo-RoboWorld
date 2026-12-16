from __future__ import annotations

from .h3 import H3Backend
from .ltx import LtxBackend
from .tiny import TinyBackend
from .wan import WanBackend
from .lingbot import LingBotBackend


def build_training_module(cfg: dict, device: str):
    name = str(cfg.get("backend", "tiny")).lower()
    if name in {"wan", "wan22", "wan2.2", "wan22_5b"}:
        from .wan import WanTrainingModule

        return WanTrainingModule(cfg, device)
    if name in {"lingbot", "lingbot_dense", "lingbot_video"}:
        from .lingbot import LingBotTrainingModule

        return LingBotTrainingModule(cfg, device)
    if name in {"h3", "minimax", "minimax_h3"}:
        from .h3_train import H3TrainingModule

        return H3TrainingModule(cfg, device)
    raise ValueError(f"train loop needs backend wan | lingbot | h3, got {name!r}")


def build_backend(cfg: dict, device: str):
    name = str(cfg.get("backend", "tiny")).lower()
    if name == "tiny":
        return TinyBackend.build(cfg, device)
    if name == "ltx":
        return LtxBackend.build(cfg, device)
    if name in {"h3", "minimax", "minimax_h3"}:
        return H3Backend.build(cfg, device)
    if name in {"wan", "wan22", "wan2.2", "wan22_5b"}:
        return WanBackend.build(cfg, device)
    if name in {"lingbot", "lingbot_dense", "lingbot_video"}:
        return LingBotBackend.build(cfg, device)
    raise ValueError(f"unknown backend={name!r}; use tiny | ltx | h3 | wan | lingbot")
