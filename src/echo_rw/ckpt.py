"""Inference-only loading for merged H3 safetensors (single file or HF shards)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

ACTION_EMBED_FILE = "action_embedder.safetensors"
DIT_FILE = "diffusion_pytorch_model.safetensors"
DIT_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def resolve_dit_files(path: Path) -> list[Path]:
    """Return one single-file DiT path or ordered shard paths."""
    path = Path(path)
    single = path / DIT_FILE
    index = path / DIT_INDEX
    if single.is_file() and single.stat().st_size:
        return [single]
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Expected a nonempty weight_map in {index}")
        names = list(weight_map.values())
        if any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
               for name in names):
            raise ValueError(f"Expected local safetensors shard filenames in {index}")
        shards = sorted({path / name for name in names})
        missing = [str(shard) for shard in shards if not shard.is_file() or not shard.stat().st_size]
        if missing:
            raise FileNotFoundError(f"Missing DiT shards: {missing}")
        return shards
    raise FileNotFoundError(f"Need {DIT_FILE} or {DIT_INDEX} under {path}")


def require_merged_h3_checkpoint(path: Path) -> Path:
    path = Path(path)
    metadata = json.loads((path / "ckpt.json").read_text(encoding="utf-8"))
    action = path / ACTION_EMBED_FILE
    if not action.is_file() or not action.stat().st_size:
        raise FileNotFoundError(action)
    if not all(metadata.get(field) is True for field in ("full_dit", "lora_merged", "action_embedder")):
        raise ValueError(f"Expected a merged full H3 checkpoint with action embedder: {path}")
    files = resolve_dit_files(path)
    return files[0] if len(files) == 1 else path


def load_merged_dit(dit, path: Path, device: str, dtype: torch.dtype) -> None:
    from safetensors import safe_open

    path = Path(path)
    files = [path] if path.is_file() else resolve_dit_files(path)
    expected = set(dit.state_dict())
    loaded: set[str] = set()
    for weights in files:
        with safe_open(str(weights), framework="pt", device="cpu") as reader:
            names = set(reader.keys())
            if not names:
                raise ValueError(f"Empty DiT shard: {weights}")
            unknown = names - expected
            if unknown:
                raise ValueError(f"Unexpected DiT keys in {weights}: {sorted(unknown)[:8]}")
            duplicate = names & loaded
            if duplicate:
                raise ValueError(f"Duplicate DiT keys in {weights}: {sorted(duplicate)[:8]}")
            for name in names:
                tensor = reader.get_tensor(name)
                target_dtype = dtype if tensor.is_floating_point() else tensor.dtype
                dit.load_state_dict({name: tensor.to(device=device, dtype=target_dtype)}, strict=False, assign=True)
            loaded |= names
    if loaded != expected:
        missing = sorted(expected - loaded)
        raise ValueError(f"Merged DiT tensor keys incomplete; missing {len(missing)} e.g. {missing[:8]}")
    if any(tensor.is_meta for tensor in (*dit.parameters(), *dit.buffers())):
        raise RuntimeError(f"Merged DiT has unmaterialized tensors: {path}")
