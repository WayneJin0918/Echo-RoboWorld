"""Offline: load mid-run ``lora_adapter.safetensors`` → merge into full DiT.

Mid-run SCALE ckpts are embedder-only (+ LoRA adapter). Eval / shipping wants the
same ``diffusion_pytorch_model.safetensors`` layout as the final step.

  PYTHONPATH=src python -m echo_rw.merge_lora_ckpt \\
    --config outputs/.../train.yaml \\
    --ckpt outputs/.../step_002400 \\
    --out outputs/.../step_002400_merged
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="Merge eef_spatial LoRA adapter into full DiT")
    p.add_argument("--config", required=True, help="train.yaml (keeps LoRA rank/targets)")
    p.add_argument("--ckpt", required=True, help="step dir with lora_adapter + action_embedder")
    p.add_argument("--out", default=None, help="default: <ckpt>_merged")
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def _needs_merge(ckpt: Path) -> bool:
    if (ckpt / "diffusion_pytorch_model.safetensors").is_file():
        return False
    return (ckpt / "lora_adapter.safetensors").is_file()


def merge_lora_ckpt(
    config: Path,
    ckpt: Path,
    out: Path,
    *,
    device: str = "cuda",
    force: bool = False,
) -> Path:
    ckpt = Path(ckpt)
    out = Path(out)
    if (out / "diffusion_pytorch_model.safetensors").is_file() and not force:
        print(f"[merge-lora] reuse existing {out}", flush=True)
        return out
    if not (ckpt / "lora_adapter.safetensors").is_file():
        raise FileNotFoundError(f"no lora_adapter.safetensors under {ckpt}")
    if not (ckpt / "action_embedder.safetensors").is_file():
        raise FileNotFoundError(f"no action_embedder.safetensors under {ckpt}")

    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    bh = raw.setdefault("backend_h3", {})
    bh.pop("init_from", None)
    # Keep LoRA injection so adapter keys match; merge bakes them into base weights.
    if int(bh.get("lora_rank") or 0) <= 0:
        raise RuntimeError("train.yaml must have lora_rank>0 to reload the adapter")
    raw.setdefault("train", {})["steps"] = 0
    raw["train"]["save_final"] = False
    raw["train"]["ckpt_every"] = 0
    raw.setdefault("eval", {})["eval_only"] = True
    raw["eval"]["sample_every"] = 0
    raw["eval"]["probes"] = None

    tmp_cfg = out.parent / f".merge_cfg_{ckpt.name}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")

    from echo_rw.backends.factory import build_training_module
    from echo_rw.ckpt import export_full_dit, load_action_embedder, load_lora_adapter
    from echo_rw.config import load_config

    cfg = load_config(str(tmp_cfg))
    print(f"[merge-lora] building DiT+LoRA on {device} from {config}", flush=True)
    module = build_training_module(cfg, device)
    dit = module.dit if getattr(module, "dit", None) is not None else module.pipe.dit
    ok = load_lora_adapter(dit, ckpt)
    if not ok:
        raise RuntimeError(f"failed to load LoRA adapter from {ckpt}")
    load_action_embedder(module.action_embedder, ckpt)

    digits = "".join(ch for ch in ckpt.name if ch.isdigit())
    step = int(digits) if digits else 0
    if out.exists() and force:
        import shutil

        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    path = export_full_dit(
        module,
        out,
        step,
        extra={
            "backend": "h3",
            "merged_from": str(ckpt.resolve()),
            "ckpt_mode": "full",
            "source": "merge_lora_ckpt",
        },
        mode="full",
    )
    if path is None or not (out / "diffusion_pytorch_model.safetensors").is_file():
        raise RuntimeError(f"merge failed; no full DiT under {out}")
    # Copy original meta crumbs.
    meta = json.loads((out / "ckpt.json").read_text(encoding="utf-8"))
    src_meta = ckpt / "ckpt.json"
    if src_meta.is_file():
        meta["src_ckpt_json"] = json.loads(src_meta.read_text(encoding="utf-8"))
    (out / "ckpt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[merge-lora] wrote {out}  lora_merged={meta.get('lora_merged')}", flush=True)
    try:
        tmp_cfg.unlink()
    except OSError:
        pass
    # Free GPU before eval relaunch.
    del module
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def resolve_ckpt_for_eval(config: Path, ckpt: Path, *, device: str = "cuda", force: bool = False) -> Path:
    """Return a full-DiT dir: passthrough if already merged, else ``<ckpt>_merged``."""
    ckpt = Path(ckpt)
    if (ckpt / "diffusion_pytorch_model.safetensors").is_file():
        return ckpt
    if not _needs_merge(ckpt):
        raise FileNotFoundError(
            f"{ckpt} has neither diffusion_pytorch_model.safetensors nor lora_adapter.safetensors"
        )
    out = Path(str(ckpt) + "_merged")
    return merge_lora_ckpt(config, ckpt, out, device=device, force=force)


def main() -> None:
    args = parse_args()
    ckpt = Path(args.ckpt)
    out = Path(args.out) if args.out else Path(str(ckpt) + "_merged")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    merge_lora_ckpt(Path(args.config), ckpt, out, device=device, force=bool(args.force))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])
    main()
