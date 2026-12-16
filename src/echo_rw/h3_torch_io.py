"""PFS-safe torch.load helpers.

Torn / truncated zip reads on networked FS show up as
``PytorchStreamReader failed finding central directory`` and, if they only
hit one rank, cascade into NCCL ALLREDUCE timeouts. Reading the whole file
into memory first + short retries avoids most flakes.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import torch


def torch_load_cpu(path: str | Path, *, retries: int = 3) -> Any:
    path = Path(path)
    last_err: BaseException | None = None
    n = max(1, int(retries))
    for attempt in range(n):
        try:
            blob = path.read_bytes()
            if len(blob) < 64:
                raise RuntimeError(f"file too small ({len(blob)} bytes)")
            return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        except Exception as err:  # noqa: BLE001
            last_err = err
            if attempt + 1 < n:
                time.sleep(0.05 * (attempt + 1))
    raise RuntimeError(f"corrupt/unreadable torch file {path}: {last_err}") from last_err
