"""MiniMax H3 reserved slot for the tiny/ltx ``train.py`` path.

FL2VA LoRA SFT lives in ``backends/h3_train.py`` + ``train_h3.py``.
``build()`` still fails so the 33B is not pulled into the old 8-card loop.
"""

from __future__ import annotations

import os
from pathlib import Path


def _missing(msg: str) -> RuntimeError:
    return RuntimeError(
        "H3 backend is a reserved slot:\n"
        f"  {msg}\n"
        "Set ECHO_H3_ROOT or backend.model_path when MiniMax H3 weights are available. "
        "The Echo clip schema (video, action, optional caption) and eval.json stay the same.\n"
        "Until then use --config configs/default.yaml (backend: tiny)."
    )


class H3Backend:
    @classmethod
    def build(cls, cfg: dict, device: str) -> "H3Backend":
        spec = cfg.get("backend_h3", {})
        root = spec.get("root") or os.environ.get("ECHO_H3_ROOT")
        ckpt = spec.get("model_path") or os.environ.get("ECHO_H3_CKPT")
        if not root and not ckpt:
            raise _missing("neither ECHO_H3_ROOT nor backend.model_path / ECHO_H3_CKPT is set")
        if ckpt and not Path(ckpt).exists():
            raise _missing(f"checkpoint not found: {ckpt}")
        if root and not Path(root).exists():
            raise _missing(f"ECHO_H3_ROOT not found: {root}")
        raise _missing(
            "path is set, but the H3 loader is not implemented yet "
            "(fill backends/h3.py only; train/eval stay unchanged)"
        )
