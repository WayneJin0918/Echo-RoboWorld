"""LTX SFT backend. Does not exec Omni's train.py.

Needs ECHO_LTX_ROOT or backend.model_path plus an importable ltx package.
Until those exist, build() fails with a short checklist.
"""

from __future__ import annotations

import os
from pathlib import Path


def _missing(msg: str) -> RuntimeError:
    return RuntimeError(
        "LTX backend is not ready:\n"
        f"  {msg}\n"
        "Set ECHO_LTX_ROOT to the LTX / Omni ltx-core checkout and "
        "backend.model_path (or ECHO_LTX_CKPT) to the 2.3 safetensors. "
        "Echo will freeze the trunk and train a zero-init action adapter; "
        "it will not launch Omni FSDP or load UCPE/WASD weights.\n"
        "Until then use --config configs/default.yaml (backend: tiny)."
    )


class LtxBackend:
    @classmethod
    def build(cls, cfg: dict, device: str) -> "LtxBackend":
        spec = cfg.get("backend_ltx", {})
        root = spec.get("root") or os.environ.get("ECHO_LTX_ROOT")
        ckpt = spec.get("model_path") or os.environ.get("ECHO_LTX_CKPT")
        if not root and not ckpt:
            raise _missing("neither ECHO_LTX_ROOT nor backend.model_path / ECHO_LTX_CKPT is set")
        if ckpt and not Path(ckpt).exists():
            raise _missing(f"checkpoint not found: {ckpt}")
        if root and not Path(root).exists():
            raise _missing(f"ECHO_LTX_ROOT not found: {root}")
        try:
            import ltx_core  # noqa: F401
        except ImportError:
            try:
                import ltx_trainer  # noqa: F401
            except ImportError as exc:
                raise _missing(
                    "could not import ltx_core or ltx_trainer; add Omni "
                    "packages/ltx-core (and ltx-trainer) to PYTHONPATH"
                ) from exc
        raise _missing(
            "ltx package is importable, but the Echo action-adapter SFT loop "
            "is not wired to this checkpoint yet (weights present, hook TBD)"
        )
