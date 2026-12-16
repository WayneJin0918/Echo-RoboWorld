"""Single-shot captions and their re-encoded prompt embeddings.

robot10s v2 PE writes a timeline of ``[Shot 1]`` / ``[Shot 2] At MM:SS.mmm, ...``
paragraphs. The clips are one continuous head-camera take, but frozen FL2VA reads
``[Shot N]`` as a cut. Training keeps only ``[Shot 1]`` plus the audio lines, and
the text is re-encoded by the official H3 text encoder into a sidecar per cache
row. The VAE cache is not rewritten.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from echo_rw.h3_torch_io import torch_load_cpu

# Later shots start on a new line or inline after the previous sentence.
_LATER_SHOT = re.compile(r"\s*\[Shot (?:[2-9]|\d{2,})\]")
_AUDIO = re.compile(r"\n\s*overall_soundscape:")


def single_shot_caption(caption: str) -> str:
    """Drop ``[Shot 2]`` onward; keep the header, ``[Shot 1]`` and the audio lines."""
    text = str(caption or "")
    later = _LATER_SHOT.search(text)
    if later is None:
        return text
    head = text[: later.start()].rstrip()
    audio = _AUDIO.search(text, later.start())
    if audio is None:
        return head
    return head + "\n\n" + text[audio.start() :].lstrip("\n")


def text_sidecar_path(text_dir: str | Path, cache_path: str | Path) -> Path:
    return Path(text_dir) / f"{Path(str(cache_path)).stem}.pt"


def load_text_sidecar(path: str | Path, *, retries: int = 3) -> dict[str, Any]:
    """Load a re-encoded PE sidecar (PFS-safe retries via ``torch_load_cpu``)."""
    blob = torch_load_cpu(path, retries=retries)
    embeds = torch.as_tensor(blob["prompt_embeds"])
    tags = torch.as_tensor(blob["text_token_tags"])
    if embeds.ndim == 3:
        embeds = embeds[0]
    if tags.ndim == 2:
        tags = tags[0]
    return {
        "prompt_embeds": embeds,
        "text_token_tags": tags,
        "caption": str(blob.get("caption") or ""),
    }
