"""Inference-only loading for merged H3 safetensors."""

import json
from pathlib import Path

import torch

ACTION_EMBED_FILE = "action_embedder.safetensors"


def require_merged_h3_checkpoint(path: Path) -> Path:
    path = Path(path)
    dit = path / "diffusion_pytorch_model.safetensors"
    metadata = json.loads((path / "ckpt.json").read_text(encoding="utf-8"))
    for weights in (dit, path / ACTION_EMBED_FILE):
        if not weights.is_file() or not weights.stat().st_size:
            raise FileNotFoundError(weights)
    if not all(metadata.get(field) is True for field in ("full_dit", "lora_merged", "action_embedder")):
        raise ValueError(f"Expected a merged full H3 checkpoint with action embedder: {path}")
    return dit


def load_merged_dit(dit, path: Path, device: str, dtype: torch.dtype) -> None:
    from safetensors import safe_open

    expected = dit.state_dict()
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        if set(reader.keys()) != set(expected):
            raise ValueError(f"Merged DiT tensor keys do not match installed H3: {path}")
        for name in reader.keys():
            tensor = reader.get_tensor(name)
            target_dtype = dtype if tensor.is_floating_point() else tensor.dtype
            dit.load_state_dict({name: tensor.to(device=device, dtype=target_dtype)}, strict=False, assign=True)
    if any(tensor.is_meta for tensor in (*dit.parameters(), *dit.buffers())):
        raise RuntimeError(f"Merged DiT has unmaterialized tensors: {path}")
