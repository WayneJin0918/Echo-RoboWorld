"""Save / load merged full DiT weights as safetensors (not LoRA .pt).

Also persists ``action_embedder.safetensors`` next to the DiT so offline
sample / resume keep trajectory conditioning.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

ACTION_EMBED_FILE = "action_embedder.safetensors"
ADALN_INJECT_FILE = "adaln_inject.safetensors"
DIT_TRAINABLE_FILE = "dit_trainable.safetensors"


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


def _clean_key(name: str) -> str | None:
    if "lora_" in name:
        return None
    for pfx in ("module.", "base_model.model.", "base_model."):
        if name.startswith(pfx):
            name = name[len(pfx) :]
    if name.endswith(".base_layer.weight"):
        name = name[: -len(".base_layer.weight")] + ".weight"
    if name.endswith(".base_layer.bias"):
        name = name[: -len(".base_layer.bias")] + ".bias"
    return name


def _dit(module):
    if getattr(module, "dit", None) is not None:
        return module.dit
    return module.pipe.dit


def _action_embedder(module):
    inner = module
    if hasattr(module, "module"):
        inner = module.module
    return getattr(inner, "action_embedder", None)


def export_action_embedder(embedder, dest_dir: Path) -> Path | None:
    """Write ``action_embedder.safetensors`` (float32)."""
    from safetensors.torch import save_file

    if embedder is None:
        return None
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().contiguous().cpu() for k, v in embedder.state_dict().items()}
    if not state:
        return None
    path = dest_dir / ACTION_EMBED_FILE
    save_file(state, str(path))
    return path


def load_action_embedder(embedder, path: Path) -> bool:
    from safetensors.torch import load_file

    if embedder is None:
        return False
    path = Path(path)
    if path.is_dir():
        path = path / ACTION_EMBED_FILE
    if not path.is_file():
        return False
    blob = load_file(str(path), device="cpu")
    missing = embedder.load_state_dict(blob, strict=False)
    print(
        f"[ckpt] loaded action_embedder {path} unexpected={len(missing.unexpected_keys)} "
        f"missing={len(missing.missing_keys)}",
        flush=True,
    )
    return True


def _adaln_official_key(name: str) -> str:
    """``blocks.0.inner.adaln_proj.*`` → ``blocks.0.adaln_proj.*``."""
    return name.replace(".inner.adaln_proj", ".adaln_proj")


def _adaln_wrapped_key(name: str) -> str:
    """``blocks.0.adaln_proj.*`` → ``blocks.0.inner.adaln_proj.*`` if needed."""
    if ".inner.adaln_proj" in name:
        return name
    return name.replace(".adaln_proj", ".inner.adaln_proj")


def export_inject_adaln(dit, dest_dir: Path) -> Path | None:
    """Write trainable (or all) ``adaln_proj`` weights for Frame-Ada inject-only."""
    from safetensors.torch import save_file

    if dit is None:
        return None
    state = {}
    for name, param in dit.named_parameters():
        if "adaln_proj" not in name:
            continue
        key = _adaln_official_key(name)
        state[key] = param.detach().float().contiguous().cpu()
    if not state:
        return None
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / ADALN_INJECT_FILE
    save_file(state, str(path))
    print(f"[ckpt] wrote {ADALN_INJECT_FILE} tensors={len(state)}", flush=True)
    return path


def load_inject_adaln(dit, path: Path) -> bool:
    from safetensors.torch import load_file

    if dit is None:
        return False
    path = Path(path)
    if path.is_dir():
        path = path / ADALN_INJECT_FILE
    if not path.is_file():
        return False
    blob = load_file(str(path), device="cpu")
    own = {n: p for n, p in dit.named_parameters() if "adaln_proj" in n}
    mapped = {}
    for key, tensor in blob.items():
        for cand in (key, _adaln_wrapped_key(key), _adaln_official_key(key)):
            if cand in own:
                mapped[cand] = tensor
                break
    if not mapped:
        print(f"[ckpt] {path} has adaln keys but none matched the DiT", flush=True)
        return False
    missing = dit.load_state_dict(mapped, strict=False)
    print(
        f"[ckpt] loaded adaln_inject {path} matched={len(mapped)} "
        f"unexpected={len(missing.unexpected_keys)} missing_ignored={len(missing.missing_keys)}",
        flush=True,
    )
    return True


def _official_key(name: str) -> str:
    """Frame-Ada wraps blocks: ``blocks.0.inner.attn.*`` → ``blocks.0.attn.*``."""
    return name.replace(".inner.", ".")


def export_trainable_dit(dit, dest_dir: Path) -> Path | None:
    """Write full-rank trainable DiT tensors other than ``adaln_proj`` (bf16)."""
    from safetensors.torch import save_file

    if dit is None:
        return None
    state = {
        _official_key(n): p.detach().to(torch.bfloat16).contiguous().cpu()
        for n, p in dit.named_parameters()
        if p.requires_grad and "adaln_proj" not in n and "lora_" not in n
    }
    if not state:
        return None
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / DIT_TRAINABLE_FILE
    save_file(state, str(path))
    print(f"[ckpt] wrote {DIT_TRAINABLE_FILE} tensors={len(state)}", flush=True)
    return path


def load_trainable_dit(dit, path: Path) -> bool:
    from safetensors.torch import load_file

    if dit is None:
        return False
    path = Path(path)
    if path.is_dir():
        path = path / DIT_TRAINABLE_FILE
    if not path.is_file():
        return False
    blob = load_file(str(path), device="cpu")
    own = {n: p for n, p in dit.named_parameters()}
    mapped = {}
    for key, tensor in blob.items():
        wrapped = key
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[0] == "blocks":
            wrapped = f"blocks.{parts[1]}.inner.{parts[2]}"
        for cand in (key, wrapped):
            if cand in own:
                mapped[cand] = tensor
                break
    if len(mapped) != len(blob):
        raise RuntimeError(f"{path}: matched {len(mapped)}/{len(blob)} tensors to the DiT")
    dit.load_state_dict(mapped, strict=False)
    print(f"[ckpt] loaded {DIT_TRAINABLE_FILE} {path} tensors={len(mapped)}", flush=True)
    return True


def export_lora_adapter(dit, dest_dir: Path) -> Path | None:
    """Optional raw ``lora_*`` dump. Shipping path prefers merged full DiT."""
    from safetensors.torch import save_file

    if dit is None:
        return None
    state = {
        n: p.detach().float().contiguous().cpu()
        for n, p in dit.named_parameters()
        if "lora_" in n
    }
    if not state:
        return None
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / "lora_adapter.safetensors"
    save_file(state, str(path))
    print(f"[ckpt] wrote lora_adapter.safetensors tensors={len(state)}", flush=True)
    return path


def load_lora_adapter(dit, path: Path) -> bool:
    """Load ``lora_adapter.safetensors`` into an already-injected LoRA DiT."""
    from safetensors.torch import load_file

    if dit is None:
        return False
    path = Path(path)
    if path.is_dir():
        path = path / "lora_adapter.safetensors"
    if not path.is_file():
        return False
    blob = load_file(str(path), device="cpu")
    missing = dit.load_state_dict(blob, strict=False)
    print(
        f"[ckpt] loaded lora_adapter {path} unexpected={len(missing.unexpected_keys)} "
        f"missing={len(missing.missing_keys)} matched≈{len(blob) - len(missing.unexpected_keys)}",
        flush=True,
    )
    return True


def _write_embedder_sidecars(inner, dest_dir: Path, step: int, extra: dict | None = None) -> Path | None:
    """Mid-run / probe ckpt: action_embedder (+ LoRA adapter / Frame-Ada / trainable)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dit = _dit(inner)
    embedder = _action_embedder(inner)
    action_path = export_action_embedder(embedder, dest_dir)
    lora_path = export_lora_adapter(dit, dest_dir) if dit is not None else None
    adaln_path = None
    if dit is not None and any(p.requires_grad and "adaln_proj" in n for n, p in dit.named_parameters()):
        adaln_path = export_inject_adaln(dit, dest_dir)
    dit_path = export_trainable_dit(dit, dest_dir) if dit is not None else None
    meta = {
        "step": step,
        "n_tensors": 0,
        "format": "embedder_only",
        "action_embedder": bool(action_path),
        "adaln_inject": bool(adaln_path),
        "dit_trainable": bool(dit_path),
        "lora_adapter": bool(lora_path),
        "full_dit": False,
    }
    if extra:
        meta.update(extra)
    (dest_dir / "ckpt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bits = []
    if action_path:
        bits.append(ACTION_EMBED_FILE)
    if lora_path:
        bits.append(lora_path.name)
    if adaln_path:
        bits.append(ADALN_INJECT_FILE)
    if dit_path:
        bits.append(DIT_TRAINABLE_FILE)
    extra_msg = (" + " + " + ".join(bits)) if bits else " (empty)"
    print(f"[ckpt] embedder-only{extra_msg}", flush=True)
    return action_path or lora_path or adaln_path or dit_path


def export_full_dit(
    module,
    dest_dir: Path,
    step: int,
    extra: dict | None = None,
    accelerator=None,
    *,
    mode: str = "full",
) -> Path | None:
    """Checkpoint writer.

    ``mode="embedder"`` (probe / mid-run): only ``action_embedder`` (+ inject sidecars).
    ``mode="full"`` (train end): merge LoRA into DiT → ``diffusion_pytorch_model.safetensors``
    + embedder. Does **not** write a separate ``lora_adapter.safetensors``.

    FSDP: every rank enters for ``get_state_dict`` all-gather; only rank0 writes.
    """
    from safetensors.torch import save_file

    mode = str(mode or "full").strip().lower()
    if mode not in {"full", "embedder", "embedder_only"}:
        raise ValueError(f"export_full_dit mode={mode!r} (use 'full' or 'embedder')")
    embedder_only = mode in {"embedder", "embedder_only"}

    dest_dir = Path(dest_dir)
    is_main = accelerator is None or accelerator.is_main_process
    if is_main:
        dest_dir.mkdir(parents=True, exist_ok=True)
    inner = module
    if hasattr(module, "module"):
        inner = module.module
    dit = _dit(inner)

    if embedder_only:
        if not is_main:
            return None
        return _write_embedder_sidecars(inner, dest_dir, step, extra=extra)

    peft_layers: list | str = []
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer

        peft_layers = [m for m in dit.modules() if isinstance(m, BaseTunerLayer)]
    except Exception:
        peft_layers = []

    has_lora_params = any("lora_" in n for n, _ in dit.named_parameters())
    merged = False
    if isinstance(peft_layers, list) and peft_layers:
        for m in peft_layers:
            m.merge()
        merged = True
    elif has_lora_params and hasattr(dit, "merge_adapter"):
        dit.merge_adapter()
        peft_layers = "adapter"
        merged = True

    try:
        if not merged:
            if has_lora_params and is_main:
                print(
                    "[ckpt] WARN: mode=full but peft merge unavailable; "
                    "falling back to embedder-only (LoRA NOT baked into DiT)",
                    flush=True,
                )
            if not is_main:
                return None
            return _write_embedder_sidecars(inner, dest_dir, step, extra=extra)

        if accelerator is not None:
            blob = accelerator.get_state_dict(module)
        else:
            blob = dit.state_dict()
        state = {}
        for name, tensor in blob.items():
            if "action_embedder" in name:
                continue
            if name.startswith("dit."):
                name = name[4:]
            key = _clean_key(name)
            if key is None:
                continue
            state[key] = tensor.detach().to(dtype=torch.bfloat16).contiguous().cpu()
        if not is_main:
            return None
        if not state:
            raise RuntimeError("merged DiT state_dict is empty")
        path = dest_dir / "diffusion_pytorch_model.safetensors"
        save_file(state, str(path))
        action_path = export_action_embedder(_action_embedder(inner), dest_dir)
        meta = {
            "step": step,
            "n_tensors": len(state),
            "format": "full_dit_safetensors",
            "action_embedder": bool(action_path),
            "lora_adapter": False,
            "full_dit": True,
            "lora_merged": bool(has_lora_params),
        }
        if extra:
            meta.update(extra)
        (dest_dir / "ckpt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        bits = [path.name]
        if action_path:
            bits.append(ACTION_EMBED_FILE)
        print(
            f"[ckpt] wrote merged full DiT {' + '.join(bits)}  tensors={len(state)}",
            flush=True,
        )
        return path
    finally:
        if peft_layers == "adapter" and hasattr(dit, "unmerge_adapter"):
            dit.unmerge_adapter()
        elif isinstance(peft_layers, list):
            for m in peft_layers:
                if hasattr(m, "unmerge"):
                    m.unmerge()


def find_dit_file(path: Path) -> Path | None:
    """Return a DiT safetensors path, or None if only an embedder sidecar is there."""
    path = Path(path)
    if path.is_dir():
        cand = path / "diffusion_pytorch_model.safetensors"
        if cand.exists():
            return cand
        shards = sorted(path.glob("diffusion_pytorch_model*.safetensors"))
        if not shards:
            return None
        return shards[0] if len(shards) == 1 else path
    if path.is_file():
        return path
    return None


def resolve_dit_file(path: Path) -> Path:
    found = find_dit_file(path)
    if found is None:
        raise FileNotFoundError(f"no diffusion_pytorch_model*.safetensors under {path}")
    return found


def load_full_dit(module, path: Path) -> None:
    from safetensors.torch import load_file

    path = Path(path)
    if path.is_dir() or path.suffix == ".safetensors":
        f = resolve_dit_file(path)
        if f.is_dir():
            blob = {}
            for shard in sorted(f.glob("diffusion_pytorch_model*.safetensors")):
                blob.update(load_file(str(shard), device="cpu"))
        else:
            blob = load_file(str(f), device="cpu")
        missing = module.pipe.dit.load_state_dict(blob, strict=False)
        print(
            f"loaded full dit {path} unexpected={len(missing.unexpected_keys)} "
            f"missing={len(missing.missing_keys)}",
            flush=True,
        )
        dest = Path(path)
        load_dir = dest if dest.is_dir() else dest.parent
        load_action_embedder(_action_embedder(module), load_dir)
        inner = module if not hasattr(module, "module") else module.module
        load_inject_adaln(_dit(inner), load_dir)
        load_trainable_dit(_dit(inner), load_dir)
        # Optional legacy sidecar; merged full DiT already bakes LoRA in.
        load_lora_adapter(_dit(inner), load_dir)
        return
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "lora" in blob:
        blob = blob["lora"]
    missing = module.pipe.dit.load_state_dict(blob, strict=False)
    print(
        f"loaded {path} unexpected={len(missing.unexpected_keys)} missing={len(missing.missing_keys)}",
        flush=True,
    )
    dest = Path(path)
    load_action_embedder(_action_embedder(module), dest if dest.is_dir() else dest.parent)
    inner = module.module if hasattr(module, "module") else module
    load_inject_adaln(_dit(inner), dest if dest.is_dir() else dest.parent)
    load_trainable_dit(_dit(inner), dest if dest.is_dir() else dest.parent)


# --- Sharded safetensors support (Hugging Face multi-file DiT checkpoints) ---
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
