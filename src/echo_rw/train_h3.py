"""Independent MiniMax H3 FL2VA trainer.

Not ``train_wan.py``. 16-GPU jobs must use DeepSpeed ZeRO-3 / CPU offload
(``configs/ds_h3_zero3.json``). Do not start this on the live LingBot
longmix allocation.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import random
import sys
import time
import traceback
from collections import deque
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from torch.utils.data import DataLoader, Dataset

from echo_rw.ckpt import export_full_dit
from echo_rw.config import load_config
from echo_rw.h3_cache import H3CacheDataset, make_synthetic_cache_item
from echo_rw.probes import dump_probes, finalize_probe_overview, should_dump

# Opt-in only: unconditional enable + dump_traceback_later(1800) flooded
# multi-rank stderr with interleaved "backward" stacks every 30min (looks
# like a crash, training is fine). Shell defaults PYTHONFAULTHANDLER=0.
_fh = os.environ.get("PYTHONFAULTHANDLER", "0").strip().lower()
if _fh in {"1", "true", "yes", "on"}:
    faulthandler.enable(all_threads=True)
    try:
        faulthandler.dump_traceback_later(1800, repeat=True, file=sys.stderr)
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser(description="Echo MiniMax H3 FL2VA robotic SFT")
    p.add_argument("--config", default="configs/sft_h3.yaml")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out", default=None)
    return p.parse_args()


def _cf_loss_schedule(step: int, cfg: dict, *, steps: int) -> bool:
    ev = cfg.get("eval") or {}
    step = int(step)
    at = {int(x) for x in (ev.get("cf_loss_at") or [])}
    if step in at:
        return True
    every = int(ev.get("cf_loss_every") or 0)
    if every > 0 and step > 0 and step % every == 0:
        return True
    # Always allow an explicit final mark via sample_at-style final step.
    if step == int(steps) and bool(ev.get("cf_loss_at") or ev.get("cf_loss_every")):
        return True
    return False


def _follow_log_schedule(step: int, cfg: dict) -> bool:
    every = int((cfg.get("eval") or {}).get("follow_log_every") or 0)
    return every > 0 and int(step) > 0 and int(step) % every == 0


def _run_follow_log(raw, batch: dict, acc, step: int, cfg: dict) -> dict[str, float] | None:
    """All-rank micro-CF on the current batch; mean gaps via reduce(sum)/n_valid.

    Ranks that drop / lack traj contribute weight 0 so they do not dilute or
    desync the collective.
    """
    ev = cfg.get("eval") or {}
    variants = tuple(str(x) for x in (ev.get("follow_log_variants") or ["gt", "reverse", "hold", "null"]))
    gap_keys = [v for v in variants if v != "gt"]
    sigmas = ev.get("follow_log_sigmas") or [0.5]
    sigma = float(sigmas[0])
    device = acc.device
    n = 1 + len(gap_keys)
    vec = torch.zeros(n, device=device, dtype=torch.float32)

    payload = getattr(getattr(raw, "dit", None), "_echo_traj_ctrl", None) or {}
    spat = getattr(getattr(raw, "dit", None), "_echo_spatial", None) or {}
    extras = getattr(raw, "last_losses", None) or {}
    train_dropped = bool(
        float(payload.get("gain", 1.0)) == 0.0
        or spat.get("gain0")
        or float(extras.get("action_drop") or 0.0) >= 0.5
        or batch.get("action_drop")
    )
    inject = str(getattr(raw, "traj_inject", "") or "")
    no_ctrl = (
        (inject == "eef_spatial" and batch.get("cache") is None and batch.get("eef_v2") is None)
        if inject == "eef_spatial"
        else (batch.get("traj_poses") is None or batch.get("traj_valid") is False)
    )
    skip = bool(
        train_dropped
        or no_ctrl
        or not hasattr(raw, "micro_cf_gap")
    )
    if not skip:
        try:
            out = raw.micro_cf_gap(
                batch,
                sigma=sigma,
                variants=variants,
                seed=int(step) * 17 + int(acc.process_index),
            )
        except Exception as exc:
            print(
                f"[follow_log] rank{acc.process_index} step {step} failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            out = {"skipped": True, "mean_gap": {}}
        if not out.get("skipped"):
            mg = out.get("mean_gap") or {}
            vec[0] = 1.0
            for i, key in enumerate(gap_keys):
                vec[i + 1] = float(mg.get(key, 0.0))

    # Weighted mean: sum(gap * valid) / sum(valid)
    weighted = vec.clone()
    weighted[1:] = weighted[1:] * weighted[0]
    reduced = acc.reduce(weighted, reduction="sum")
    n_valid = float(reduced[0].item())
    if n_valid <= 0:
        return {"cf_gap_n": 0.0}
    out_rec: dict[str, float] = {"cf_gap_n": n_valid}
    for i, key in enumerate(gap_keys):
        out_rec[f"cf_gap_{key}"] = float(reduced[i + 1].item() / n_valid)
    return out_rec


def _unwrap_shared_context(dataset: Dataset):
    """Peel ``_Repeat`` wrappers; return ``_SharedContextCrop`` or None."""
    ds = dataset
    while isinstance(ds, _Repeat):
        ds = ds.inner
    return ds if isinstance(ds, _SharedContextCrop) else None


def crop_item_prefix(item: dict, n_frames: int) -> dict:
    """Keep the first ``n_frames`` (H3-aligned) of a cache item; shallow copy.

    The trajectory stays relative to the clip's frame 0 and the i2v anchor stays
    the clip's first frame, so a prefix crop is exactly the 10 s task truncated.
    ``traj_ctrl`` is local per latent frame (no absolute time embedding), so what
    it learns on a short prefix is the same map it needs on the full clip.
    """
    from echo_rw.h3_flow import align_frame_count, video_latent_t

    n = align_frame_count(int(n_frames))
    have = int(item.get("num_frames") or 0)
    if have:
        n = min(n, align_frame_count(have))
    lt = video_latent_t(n)
    it = dict(item)
    vl = torch.as_tensor(it["video_latents"])
    if int(vl.shape[1]) < lt:
        raise ValueError(f"video_latents has {int(vl.shape[1])} latent frames, need {lt} for {n}f")
    it["video_latents"] = vl[:, :lt].contiguous()
    for key in ("traj_poses", "traj_gripper"):
        if it.get(key) is not None:
            it[key] = torch.as_tensor(it[key])[:n].contiguous()
    it.pop("audio_latents", None)
    # Keep eef_v2 for eef_spatial / eef_xa; prefix-crop time-leading tensors.
    eef = it.get("eef_v2")
    if isinstance(eef, dict) and have:
        eef2 = dict(eef)
        for k, v in eef.items():
            if torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == have:
                eef2[k] = v[:n].contiguous()
        it["eef_v2"] = eef2
    it["num_frames"] = n
    return it


def _parse_length_curriculum(cfg: dict) -> list[tuple[int, int]]:
    """``data.length_curriculum: [[from_step, frames], ...]`` → sorted, H3-aligned.

    Every rank derives the length from the global step, so all ranks run the same
    sequence length in a step (no DDP straggler from mixed lengths).
    """
    from echo_rw.h3_flow import align_frame_count

    raw = (cfg.get("data") or {}).get("length_curriculum") or []
    stages = sorted((int(a), align_frame_count(int(b))) for a, b in raw)
    if stages and stages[0][0] > 1:
        raise ValueError(f"length_curriculum must start at step <= 1, got {stages[0][0]}")
    return stages


def curriculum_frames(stages: list[tuple[int, int]], step: int) -> int:
    """Frames of the last stage whose start step is <= ``step`` (0 if no stages)."""
    n = 0
    for start, frames in stages:
        if int(step) >= start:
            n = frames
    return n


def _build_cf_holdout(cfg: dict, *, final: bool = False):
    """Held-out clips for CF read-out: ``eval.cf_holdout`` → ``_SharedContextCrop``.

    The 4-clip positive control in earlier ladders measured memorisation (CF ratios
    ran to +190% as the GT loss collapsed). On a real run the CF must use clips the
    adapter never trained on.
    """
    ho = (cfg.get("eval") or {}).get("cf_holdout")
    if not ho or not Path(str(ho.get("index") or "")).is_file():
        return None
    spec = cfg.get("backend_h3") or {}
    base = H3CacheDataset(ho["index"], spec.get("cache_dir"), text_dir=spec.get("text_sidecar_dir"))
    crop = int(ho.get("crop_frames_final") if final and ho.get("crop_frames_final") else ho.get("crop_frames", 73))
    k = int(ho.get("k_final") if final and ho.get("k_final") else ho.get("k", 4))
    return _SharedContextCrop(base, k, crop, share_keys=[])


def _cf_eval_batches(dataset: Dataset, cfg: dict, default_batch: dict, holdout=None) -> list[dict]:
    """All K shared-context clips when enabled; otherwise the current train batch.

    Averaging K clips cuts CF noise ~√K (K=4 → half) so a ±3% jitter becomes ~±1.5%.
    ``holdout`` (a ``_SharedContextCrop`` over unseen clips) takes precedence.
    """
    sc = holdout if holdout is not None else _unwrap_shared_context(dataset)
    if sc is None:
        return [default_batch]
    task = default_batch.get("task") or "i2v"
    out: list[dict] = []
    for i in range(sc.k):
        b = dict(sc[i])
        b["task"] = task
        out.append(b)
    return out


def _average_cf_reports(reports: list[dict]) -> dict:
    """Mean mean_gap / by_sigma across clips; keep per-clip rows tagged with clip_i."""
    if len(reports) == 1:
        return dict(reports[0])
    variants = sorted({k for r in reports for k in (r.get("mean_gap") or {})})
    mean_gap = {
        v: float(sum(float((r.get("mean_gap") or {}).get(v, 0.0)) for r in reports) / len(reports))
        for v in variants
    }
    sigmas = sorted({s for r in reports for s in (r.get("by_sigma") or {})})
    by_sigma: dict[str, dict[str, float]] = {}
    for s in sigmas:
        keys = sorted({k for r in reports for k in ((r.get("by_sigma") or {}).get(s) or {})})
        by_sigma[s] = {
            k: float(
                sum(float(((r.get("by_sigma") or {}).get(s) or {}).get(k, 0.0)) for r in reports)
                / len(reports)
            )
            for k in keys
        }
    rows: list[dict] = []
    for i, r in enumerate(reports):
        for row in r.get("rows") or []:
            rows.append({**row, "clip": int(i)})
    base = dict(reports[0])
    base.update(
        {
            "n_clips": len(reports),
            "mean_gap": mean_gap,
            "by_sigma": by_sigma,
            "rows": rows,
            "per_clip_mean_gap": [r.get("mean_gap") for r in reports],
        }
    )
    return base


def _cuda_mem_brief() -> str:
    if not torch.cuda.is_available():
        return "cuda=n/a"
    try:
        free, total = torch.cuda.mem_get_info()
        alloc = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        peak = torch.cuda.max_memory_allocated()
        gib = 1024**3
        return (
            f"cuda_alloc={alloc/gib:.1f}G reserved={reserved/gib:.1f}G "
            f"peak={peak/gib:.1f}G free={free/gib:.1f}/{total/gib:.1f}G"
        )
    except Exception as exc:
        return f"cuda_mem_err={exc}"


def _run_cf_loss_gap(
    module,
    cfg: dict,
    out_dir: Path,
    step: int,
    batch: dict,
    *,
    rank: int,
    batches: list[dict] | None = None,
) -> None:
    """Teacher-forced CF loss gap; rank0 writes JSON + one-line summary.

    When ``batches`` has more than one clip (shared-context positive control), gaps are
    averaged across clips so a single-clip draw cannot dominate the read-out.
    """
    if not hasattr(module, "cf_loss_gap"):
        return
    ev = cfg.get("eval") or {}
    variants = tuple(str(x) for x in (ev.get("cf_loss_variants") or ["gt", "reverse", "identity", "null"]))
    sigmas = tuple(float(x) for x in (ev.get("cf_loss_sigmas") or [0.3, 0.5, 0.7, 0.9]))
    n_eps = int(ev.get("cf_loss_n_eps") or 2)
    batch_list = list(batches) if batches else [batch]
    n_fwd = len(batch_list) * len(variants) * len(sigmas) * max(n_eps, 1)
    t0 = time.time()
    print(
        f"[cf_loss] rank{rank} BEGIN step={step} n_clips={len(batch_list)} "
        f"variants={list(variants)} sigmas={list(sigmas)} n_eps={n_eps} "
        f"est_fwds={n_fwd} {_cuda_mem_brief()}",
        flush=True,
    )
    try:
        reports = []
        for bi, b in enumerate(batch_list):
            t_clip = time.time()
            name = b.get("name") or b.get("video") or f"clip{bi}"
            print(
                f"[cf_loss] rank{rank} step={step} clip {bi+1}/{len(batch_list)} "
                f"name={name} start {_cuda_mem_brief()}",
                flush=True,
            )
            reports.append(
                module.cf_loss_gap(
                    b,
                    variants=variants,
                    sigma_centers=sigmas,
                    n_eps=n_eps,
                    seed=int(ev.get("cf_loss_seed") or 0) + int(step) * 17 + bi,
                    log_prefix=f"[cf_loss] rank{rank} step={step} clip{bi+1}/{len(batch_list)}",
                )
            )
            print(
                f"[cf_loss] rank{rank} step={step} clip {bi+1}/{len(batch_list)} "
                f"done in {time.time()-t_clip:.1f}s elapsed={time.time()-t0:.1f}s "
                f"{_cuda_mem_brief()}",
                flush=True,
            )
        report = _average_cf_reports(reports)
    except Exception as exc:
        print(
            f"[cf_loss] rank{rank} step {step} failed: {type(exc).__name__}: {exc}\n"
            f"{traceback.format_exc()}{_cuda_mem_brief()}",
            flush=True,
        )
        return
    if rank != 0:
        return
    dest = Path(out_dir) / "cf_loss" / f"step_{step:06d}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"step": int(step), **report}
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    gaps = report.get("mean_gap") or {}
    by_s = report.get("by_sigma") or {}
    # Compact: mean gaps + high-sigma (0.90) reverse/identity if present.
    hi = by_s.get("0.90") or by_s.get("0.9") or {}
    parts = [f"{k}={v:+.4f}" for k, v in gaps.items()]
    if hi:
        parts.append(
            "σ0.9["
            + ",".join(f"{k}={v:+.4f}" for k, v in hi.items())
            + "]"
        )
    n_clips = int(report.get("n_clips") or len(batch_list))
    print(
        f"[cf_loss] step {step:06d} n_clips={n_clips} mean_gap {' '.join(parts)} "
        f"elapsed={time.time()-t0:.1f}s → {dest}",
        flush=True,
    )


class _SynthCache(Dataset):
    def __init__(self, cfg: dict):
        model = cfg.get("model") or {}
        self.num_frames = int(model.get("num_frames", 22))
        self.height = int(model.get("height", 480))
        self.width = int(model.get("width", 832))
        self.with_traj = bool((cfg.get("backend_h3") or {}).get("action_embed"))

    def __len__(self):
        return 64

    def __getitem__(self, idx: int):
        item = make_synthetic_cache_item(
            self.num_frames, self.height, self.width, seed=idx, with_traj=self.with_traj
        )
        item["task"] = "i2v"
        item["bucket"] = "robot"
        return item


class _Repeat(Dataset):
    """Tile a short cache so DDP drop_last still yields one item per rank."""

    def __init__(self, inner: Dataset, n: int):
        self.inner = inner
        self.n = int(n)

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        return self.inner[int(idx) % len(self.inner)]


class _SharedContextCrop(Dataset):
    """Crop + optional shared fields + alt-traj for teacher-forced CF ``swap``.

    Default (``share_keys`` empty): each clip keeps its **own** text/keyframe so
    i2v condition matches ``x0``. ``traj_poses_alt`` still comes from the next
    clip → ``swap`` = L(other traj | same video) − L(own). That is the clean
    "does the model read traj?" test.

    Legacy hard mode: set ``share_keys`` to include ``keyframe_cond_anchor``
    (and usually text). That makes condition≠target for clips>0 and is **not**
    recommended after the C1 ladder audit.
    """

    ALL_SHAREABLE = (
        "prompt_embeds",
        "text_token_tags",
        "keyframe_cond_anchor",
        "keyframe_indices",
        "caption",
    )

    def __init__(self, inner: Dataset, k: int, crop_frames: int, share_keys=None):
        from echo_rw.h3_flow import align_frame_count, video_latent_t

        self.inner = inner
        self.k = max(2, min(int(k), len(inner)))
        self.crop_frames = align_frame_count(int(crop_frames)) if int(crop_frames) > 0 else 0
        self.crop_lt = video_latent_t(self.crop_frames) if self.crop_frames else 0
        if share_keys is None:
            # consistent-own default
            self.share_keys: tuple[str, ...] = ()
        else:
            self.share_keys = tuple(str(x) for x in share_keys if str(x) in self.ALL_SHAREABLE)
        self._cache: dict[int, dict] = {}
        mode = "share[" + ",".join(self.share_keys) + "]" if self.share_keys else "own_keyframe"
        print(
            f"[h3] shared_context k={self.k} crop_frames={self.crop_frames or 'full'} "
            f"lt={self.crop_lt or 'full'} mode={mode} (+alt traj for CF swap)",
            flush=True,
        )

    def __len__(self) -> int:
        return self.k

    def _item(self, i: int) -> dict:
        i = int(i) % self.k
        if i not in self._cache:
            it = dict(self.inner[i])
            if self.crop_frames > 0:
                it = crop_item_prefix(it, self.crop_frames)
            self._cache[i] = it
        return self._cache[i]

    def __getitem__(self, idx: int) -> dict:
        i = int(idx) % self.k
        out = dict(self._item(i))
        if self.share_keys:
            ctx = self._item(0)
            for key in self.share_keys:
                if key in ctx:
                    out[key] = ctx[key]
        alt = self._item(i + 1)
        out["traj_poses_alt"] = alt.get("traj_poses")
        out["traj_gripper_alt"] = alt.get("traj_gripper")
        out["shared_ctx_index"] = i
        return out


def _build_dataset(cfg: dict) -> Dataset:
    spec = cfg.get("backend_h3") or {}
    cache_index = spec.get("cache_index")
    cache_dir = spec.get("cache_dir")
    if cache_index and Path(cache_index).is_file():
        ds = H3CacheDataset(cache_index, cache_dir, text_dir=spec.get("text_sidecar_dir"))
        sc = (cfg.get("data") or {}).get("shared_context")
        if sc:
            ds = _SharedContextCrop(
                ds,
                int(sc.get("k", 4)),
                int(sc.get("crop_frames", 73)),
                share_keys=sc.get("share_keys"),
            )
        world = int(os.environ.get("WORLD_SIZE", os.environ.get("NUM_PROCESSES", "1")))
        need = max(len(ds), world * 2)
        if len(ds) < need:
            print(f"[h3] repeating cache {len(ds)} -> {need} for DDP", flush=True)
            return _Repeat(ds, need)
        return ds
    if spec.get("mock") or os.environ.get("ECHO_H3_MOCK"):
        return _SynthCache(cfg)
    raise RuntimeError(
        "H3 train needs an offline cache. Run scripts/prepare_h3_cache.py "
        "and set backend_h3.cache_index. Do not encode Qwen3-VL online."
    )


def collate_one(batch: list[dict]) -> dict:
    assert len(batch) == 1
    return batch[0]


def scaled_lr(step: int, lr: float, warmup_steps: int) -> float:
    """Linear warmup, then constant. LoRA B is 0; avoid a full-lr first step."""
    if int(warmup_steps) <= 0:
        return float(lr)
    return float(lr) * min(1.0, float(step) / float(warmup_steps))


def pick_robot_task(cfg: dict, *, step: int = 0, rank: int = 0) -> str:
    """Draw t2v vs i2v from ``mix.robot_tasks``. Action is always bound separately."""
    mix = (cfg.get("mix") or {}).get("robot_tasks") or {}
    t2v = max(0.0, float(mix.get("t2v") or 0.0))
    i2v = max(0.0, float(mix.get("i2v") or 0.0)) + max(0.0, float(mix.get("action2v") or 0.0))
    total = t2v + i2v
    if total <= 0 or t2v <= 0:
        return "i2v"
    rng = random.Random(int(step) * 100003 + int(rank))
    return "t2v" if rng.random() < (t2v / total) else "i2v"


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.out is not None:
        cfg["train"]["out_dir"] = args.out
    if str(cfg.get("backend", "")).lower() not in {"h3", "minimax", "minimax_h3"}:
        raise ValueError("train_h3.py only accepts backend: h3")

    try:
        from accelerate import Accelerator
        from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
    except ImportError as exc:
        raise RuntimeError("train_h3 needs accelerate (dreamx-world)") from exc

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("LOCAL_PROCESS_INDEX", "0")))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    # Zero-init last linear leaves early embedder layers unused on step 0.
    action_sft = bool((cfg.get("backend_h3") or {}).get("action_embed"))
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=action_sft)
    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=2))
    fsdp = bool((cfg.get("backend_h3") or {}).get("fsdp"))
    fsdp_plugin = None
    handlers = [pg_kwargs]
    if fsdp:
        from accelerate import FullyShardedDataParallelPlugin

        inject = str((cfg.get("recipe") or {}).get("traj_inject") or "")
        # Frame-Ada replaces each block with _FrameAdaBlockWrapper. Wrapping that
        # class shards one block at a time. Wrapping the inner block as well
        # nests a second FSDP unit inside the wrapper.
        if inject == "frame_ada":
            wrap_names = ["_FrameAdaBlockWrapper"]
        elif inject in {"eef_xa", "traj_ctrl"}:
            wrap_names = ["_EefXABlockWrapper"] if inject == "eef_xa" else ["_TrajCtrlBlockWrapper"]
        else:
            wrap_names = ["MiniMaxH3DiTBlock"]
        fsdp_plugin = FullyShardedDataParallelPlugin(
            sharding_strategy="FULL_SHARD",
            auto_wrap_policy="transformer_based_wrap",
            transformer_cls_names_to_wrap=wrap_names,
            cpu_ram_efficient_loading=False,
            sync_module_states=False,
            use_orig_params=True,
            limit_all_gathers=True,
            mixed_precision_policy=None,
            state_dict_type="FULL_STATE_DICT",
        )
        print(
            f"[h3] FSDP FULL_SHARD bf16 wrap={','.join(wrap_names)} (no fp32 master)",
            flush=True,
        )
    else:
        handlers.append(ddp_kwargs)
    acc = Accelerator(
        gradient_accumulation_steps=int(cfg["train"].get("grad_accum", 1)),
        fsdp_plugin=fsdp_plugin,
        kwargs_handlers=handlers,
    )
    expect_world = int(os.environ.get("ECHO_EXPECT_WORLD") or 0)
    if expect_world and acc.num_processes != expect_world:
        raise RuntimeError(
            f"[h3] world_size={acc.num_processes} but launcher expected {expect_world}; "
            "nodes did not join one process group"
        )
    if acc.is_main_process:
        print(f"[h3] world_size={acc.num_processes} (expected {expect_world or 'unset'})", flush=True)
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else str(acc.device)
    out_dir = Path(cfg["train"]["out_dir"])
    if acc.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    from echo_rw.backends.factory import build_training_module

    # Fail on missing cache *before* touching the 33B shards.
    dataset = _build_dataset(cfg)
    stages = _parse_length_curriculum(cfg)
    cf_holdout = cf_holdout_final = None
    if acc.is_main_process:
        cf_holdout = _build_cf_holdout(cfg)
        cf_holdout_final = _build_cf_holdout(cfg, final=True)
        if stages:
            print(f"[h3] length_curriculum (from_step, frames) = {stages}", flush=True)
        if cf_holdout is not None:
            print(f"[h3] cf_holdout k={cf_holdout.k} crop={cf_holdout.crop_frames}", flush=True)
    module = build_training_module(cfg, device)
    # FSDP wrap is collective. Non-rank0 used to hit prepare() while rank0
    # was still reading 33B shards; NCCL BROADCAST then timed out at 2h.
    if acc.num_processes > 1:
        print(
            f"[h3] rank{acc.process_index} module ready device={device}, "
            "waiting for all ranks before prepare",
            flush=True,
        )
        acc.wait_for_everyone()
        print(f"[h3] rank{acc.process_index} passed load barrier", flush=True)
    if torch.cuda.is_available():
        from echo_rw.backends.h3_train import _release_cuda_cache

        _release_cuda_cache(device)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=int(cfg["train"].get("num_workers", 0)),
        drop_last=True,
        collate_fn=collate_one,
    )
    base_lr = float(cfg["train"]["lr"])
    action_lr = float(cfg["train"].get("action_lr") or base_lr)
    warmup_steps = int(cfg["train"].get("warmup_steps", 0))
    weight_decay = float(cfg["train"].get("weight_decay", 0.01))

    def _param_groups(raw_mod):
        embedder = getattr(raw_mod, "action_embedder", None)
        embed_ids = {id(p) for p in embedder.parameters()} if embedder is not None else set()
        lora = [p for p in raw_mod.trainable_parameters() if id(p) not in embed_ids]
        groups = []
        if lora:
            groups.append({"params": lora, "lr": base_lr, "base_lr": base_lr})
        if embedder is not None:
            embed = [p for p in embedder.parameters() if p.requires_grad]
            if embed:
                groups.append({"params": embed, "lr": action_lr, "base_lr": action_lr})
        if not groups:
            groups = [{"params": raw_mod.trainable_parameters(), "lr": base_lr, "base_lr": base_lr}]
        return groups

    from echo_rw.optim_muon import build_h3_optimizer

    opt_name = str((cfg.get("train") or {}).get("optimizer") or "adamw")
    muon_lr_mult = float((cfg.get("train") or {}).get("muon_lr_mult") or 10.0)
    muon_momentum = float((cfg.get("train") or {}).get("muon_momentum") or 0.95)
    if fsdp:
        module, loader = acc.prepare(module, loader)
        raw = acc.unwrap_model(module)
        opt = build_h3_optimizer(
            _param_groups(raw),
            name=opt_name,
            weight_decay=weight_decay,
            muon_lr_mult=muon_lr_mult,
            muon_momentum=muon_momentum,
        )
    else:
        opt = build_h3_optimizer(
            _param_groups(module),
            name=opt_name,
            weight_decay=weight_decay,
            muon_lr_mult=muon_lr_mult,
            muon_momentum=muon_momentum,
        )
        module, opt, loader = acc.prepare(module, opt, loader)
        raw = acc.unwrap_model(module)
    n_muon = sum(len(g["params"]) for g in opt.param_groups if str(g.get("algo") or "") == "muon")
    n_adam = sum(len(g["params"]) for g in opt.param_groups if str(g.get("algo") or "adamw") != "muon")
    if acc.is_main_process:
        print(
            f"[h3] optimizer={opt_name} groups={len(opt.param_groups)} "
            f"muon_tensors={n_muon} adamw_tensors={n_adam} muon_lr_mult={muon_lr_mult}",
            flush=True,
        )
    # DeepSpeed ZeRO-2 previously collapsed Muon groups to ~2 tensors (LoRA never
    # got Muon updates). Fail fast instead of training a silent no-op.
    if str(opt_name).lower() in {"muon", "muon_adamw", "muon+adamw"} and n_muon < 16:
        raise RuntimeError(
            f"optimizer=muon but only muon_tensors={n_muon} after accelerate.prepare "
            f"(adamw_tensors={n_adam}). ZeRO likely stripped Muon param groups — "
            f"use train.optimizer=adamw / adamw_b095, or a ZeRO-safe Muon path."
        )
    if torch.cuda.is_available():
        from echo_rw.backends.h3_train import _release_cuda_cache

        _release_cuda_cache(device)
    if hasattr(raw, "dit"):
        raw.pipe.dit = raw.dit
        raw.pipe.device = acc.device
    if fsdp:
        raw.collective_sample = True
    max_grad_norm = float(cfg["train"].get("max_grad_norm", 0.5))
    sample_mod = raw

    steps = int(cfg["train"]["steps"])
    ckpt_every = int(cfg["train"].get("ckpt_every", 200))
    eval_only = bool((cfg.get("eval") or {}).get("eval_only")) or steps <= 0
    if eval_only:
        step = int((cfg.get("eval") or {}).get("eval_step") or 0)
        if acc.is_main_process:
            print(
                f"[h3] eval_only step={step} "
                f"default_task={str((cfg.get('eval') or {}).get('default_task') or 'i2v')}",
                flush=True,
            )
        try:
            dump_probes(
                sample_mod,
                cfg,
                out_dir,
                step,
                {"step": step, "eval_only": True},
                rank=acc.process_index,
                world_size=acc.num_processes,
            )
        except Exception as exc:
            print(f"[probes] rank{acc.process_index} eval_only failed: {exc}", flush=True)
        acc.wait_for_everyone()
        if acc.is_main_process:
            try:
                finalize_probe_overview(out_dir, step)
            except Exception as exc:
                print(f"[probes] overview eval_only failed: {exc}", flush=True)
            (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        return
    if acc.is_main_process:
        recipe = cfg.get("recipe") or {}
        mix = (cfg.get("mix") or {}).get("robot_tasks") or {}
        print(
            f"[h3] train steps={steps} lr={base_lr} action_lr={action_lr} warmup={warmup_steps} "
            f"optimizer={opt_name} "
            f"wd={weight_decay} audio_loss_weight={float((cfg.get('backend_h3') or {}).get('audio_loss_weight', 0.0))} "
            f"action_embed={bool((cfg.get('backend_h3') or {}).get('action_embed'))} "
            f"train_action_only={bool((cfg.get('backend_h3') or {}).get('train_action_only'))} "
            f"motion_weight={float(recipe.get('motion_weight') or 0)} "
            f"motion_ee_gate={bool(recipe.get('motion_ee_gate'))} "
            f"spatial_gate={bool(recipe.get('traj_spatial_gate'))} "
            f"velocity={bool(recipe.get('traj_velocity'))} "
            f"residual_scale={float(recipe.get('traj_residual_scale') or 1)} "
            f"frame_ada_center={str(recipe.get('frame_ada_center') or 'none')} "
            f"inject={str(recipe.get('traj_inject') or 'add')} "
            f"drop={float(recipe.get('action_cond_drop_prob') or 0)} "
            f"ee_loss={float(recipe.get('ee_loss_weight') or 0)} "
            f"trans_scale={float(recipe.get('traj_translation_scale') or 0.3)} "
            f"t2v={float(mix.get('t2v') or 0)} i2v={float(mix.get('i2v') or 0)} "
            f"default_task={str((cfg.get('eval') or {}).get('default_task') or 'i2v')} "
            f"cfg_distill={bool(recipe.get('cfg_distill', recipe.get('traj_dual_forward')))} "
            f"noise_u=[{float(getattr(raw, 'noise_u_low', 0)):.3f},"
            f"{float(getattr(raw, 'noise_u_high', 1)):.3f}] "
            f"sample_cfg=1 "
            f"follow_log_every={int((cfg.get('eval') or {}).get('follow_log_every') or 0)}",
            flush=True,
        )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(acc.device)
    it = iter(loader)
    history = []
    recent = deque(maxlen=200)
    for step in range(1, steps + 1):
        # Shared-FS stop switch: `touch $out_dir/STOP` ends training at the next step.
        if (out_dir / "STOP").is_file():
            if acc.is_main_process:
                print(f"[h3] STOP file at {out_dir / 'STOP'}; exiting after step {step - 1}", flush=True)
            break
        if hasattr(dataset, "set_step"):
            dataset.set_step(step)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        if isinstance(batch, dict):
            batch = dict(batch)
            if stages:
                n_cur = curriculum_frames(stages, step)
                if n_cur and (step == 1 or n_cur != curriculum_frames(stages, step - 1)):
                    if acc.is_main_process:
                        print(f"[h3] step {step}: train length -> {n_cur} frames", flush=True)
                if n_cur:
                    batch = crop_item_prefix(batch, n_cur)
            batch["task"] = pick_robot_task(cfg, step=step, rank=acc.process_index)
        lr_now = scaled_lr(step, base_lr, warmup_steps)
        for group in opt.param_groups:
            group["lr"] = scaled_lr(step, float(group.get("base_lr", base_lr)), warmup_steps)
        with acc.accumulate(module):
            loss_t = module(batch)
            # train_action_only + action-drop must keep a grad_fn (spatial gain0
            # touch path). If a future change breaks the graph, attach a zero
            # touch so DeepSpeed backward does not abort the whole job.
            if not getattr(loss_t, "requires_grad", False):
                emb = getattr(raw, "action_embedder", None)
                ps = [p for p in emb.parameters() if p.requires_grad] if emb is not None else []
                if not ps:
                    raise RuntimeError(
                        "train loss has no grad_fn under train_action_only; "
                        "check eef_spatial gain0 / action-drop graph"
                    )
                touch = sum((p.float().sum() * 0.0) for p in ps)
                loss_t = loss_t.float() + touch
                if acc.is_main_process and not getattr(raw, "_warned_drop_nograd", False):
                    print(
                        "[h3] WARN: loss had no grad_fn; applied action_embedder zero-touch "
                        "(fix gain0 drop path)",
                        flush=True,
                    )
                    raw._warned_drop_nograd = True
            acc.backward(loss_t)
            grad_norm = None
            if acc.sync_gradients:
                gn = acc.clip_grad_norm_(module.parameters(), max_grad_norm)
                if gn is not None:
                    grad_norm = float(gn.detach() if torch.is_tensor(gn) else gn)
            opt.step()
            opt.zero_grad(set_to_none=True)
        loss = float(loss_t.detach())
        recent.append(loss)
        follow_rec = None
        if _follow_log_schedule(step, cfg):
            # All ranks must enter; skips contribute weight 0 inside the helper.
            follow_rec = _run_follow_log(raw, batch if isinstance(batch, dict) else {}, acc, step, cfg)
        # Every step on rank 0: convergence needs the raw loss, the pre-clip
        # grad norm, and the action residual, not a 20-step subsample.
        if acc.is_main_process:
            payload = getattr(getattr(raw, "dit", None), "_echo_traj_ctrl", None) or {}
            spat_payload = getattr(getattr(raw, "dit", None), "_echo_spatial", None) or {}
            extras_pre = getattr(raw, "last_losses", None) or {}
            dropped = bool(
                float(extras_pre.get("action_drop") or 0.0) >= 0.5
                or getattr(raw, "_last_action_drop", False)
                or float(payload.get("gain", 1.0)) == 0.0
                or spat_payload.get("gain0")
            )
            rec = {
                "step": step,
                "loss": loss,
                "ema200": sum(recent) / max(len(recent), 1),
                "lr": lr_now,
                "action_lr": scaled_lr(step, action_lr, warmup_steps),
                "grad_norm": grad_norm,
                "grad_clip": max_grad_norm,
                "task": batch.get("task"),
                "num_frames": int(batch.get("num_frames") or 0),
                "action_drop": dropped,
            }
            if hasattr(raw, "to_dit_rms"):
                rec["to_dit_rms"] = float(raw.to_dit_rms())
            mem = ""
            if torch.cuda.is_available():
                rec["cuda_alloc_gib"] = torch.cuda.memory_allocated(acc.device) / (1024**3)
                rec["cuda_reserved_gib"] = torch.cuda.memory_reserved(acc.device) / (1024**3)
                rec["cuda_peak_gib"] = torch.cuda.max_memory_allocated(acc.device) / (1024**3)
                mem = (
                    f"  cuda={rec['cuda_alloc_gib']:.1f}G/"
                    f"{rec['cuda_reserved_gib']:.1f}G peak={rec['cuda_peak_gib']:.1f}G"
                )
            history.append(rec)
            split = ""
            extras = getattr(raw, "last_losses", None) or {}
            if extras.get("uncond"):
                rec["loss_cond"] = extras.get("cond")
                rec["loss_uncond"] = extras.get("uncond")
                rec["cfg_scale"] = extras.get("scale")
                rec["lambda"] = extras.get("lambda")
                split = (
                    f"  cond={rec['loss_cond']:.4f}  uncond={rec['loss_uncond']:.4f}"
                    f"  s={rec['cfg_scale']}  λ={rec['lambda']}"
                )
            if "xa_ratio" in extras:
                rec["xa_ratio"] = extras["xa_ratio"]
                rec["xa_ratio_max"] = extras.get("xa_ratio_max")
                split += f"  xa={rec['xa_ratio']:.2e}/{rec['xa_ratio_max']:.2e}"
            if "spatial_ratio" in extras:
                rec["spatial_ratio"] = extras["spatial_ratio"]
                rec["spatial_ratio_max"] = extras.get("spatial_ratio_max")
                split += f"  spat={rec['spatial_ratio']:.2e}/{rec.get('spatial_ratio_max', 0):.2e}"
            if "ee_gate_mean" in extras:
                rec["ee_gate_mean"] = extras["ee_gate_mean"]
                split += f"  ee_gate={rec['ee_gate_mean']:.3f}"
            # Frame-Ada / Cosmos inject strength (bound residual vs t_emb ref ~0.02).
            for k in (
                "act_rms",
                "act_dT",
                "act_dc",
                "act_f0",
                "act_t_ratio",
                "act_dT_ratio",
                "act_absmax",
                "act_head_w_rms",
                "act_head_rms_mean",
                "act_head_rms_max",
                "act_scale",
                "act_drop",
                "act_center_first",
                "act_center_mean",
                "act_n_heads",
            ):
                if k in extras:
                    rec[k] = extras[k]
            if "act_rms" in rec:
                split += (
                    f"  act={rec['act_rms']:.2e}"
                    f"/dT={rec.get('act_dT', 0):.2e}"
                    f"/f0={rec.get('act_f0', 0):.2e}"
                    f"/dc={rec.get('act_dc', 0):.2e}"
                    f"  act/t={rec.get('act_t_ratio', 0):.2f}"
                    f"  dT/t={rec.get('act_dT_ratio', 0):.2f}"
                )
                if "act_head_w_rms" in rec:
                    split += f"  head_w={rec['act_head_w_rms']:.2e}"
            if "to_dit_rms" in rec:
                split += f"  to_dit={rec['to_dit_rms']:.2e}"
            if follow_rec:
                rec.update(follow_rec)
                if "cf_gap_reverse" in follow_rec:
                    split += f"  cf_r={follow_rec['cf_gap_reverse']:+.3e}"
                if "cf_gap_hold" in follow_rec:
                    split += f"  cf_h={follow_rec['cf_gap_hold']:+.3e}"
                if "cf_gap_null" in follow_rec:
                    split += f"  cf_n={follow_rec['cf_gap_null']:+.3e}"
            gn_s = f"{grad_norm:.3e}" if grad_norm is not None else "na"
            line = (
                f"step {step:06d}  loss {loss:.4f}  ema200 {rec['ema200']:.4f}  "
                f"grad {gn_s}  lr {lr_now:.2e}  alr {rec['action_lr']:.2e}  "
                f"drop={int(rec['action_drop'])}  task={rec['task']}  "
                f"T={rec['num_frames']}{split}{mem}"
            )
            print(line, flush=True)
            with (out_dir / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(rec) + "\n")
        save_final = bool(cfg["train"].get("save_final", True))
        is_final = bool(save_final and step == steps)
        # Mid-run / probe: embedder only. Train end: merge LoRA → full DiT (+ embedder).
        save_embedder = (not is_final) and (
            should_dump(step, cfg)
            or (ckpt_every > 0 and step % ckpt_every == 0)
        )
        if is_final or save_embedder:
            mode = "full" if is_final else "embedder"
            try:
                if fsdp or acc.is_main_process:
                    export_full_dit(
                        module if fsdp else raw,
                        out_dir / f"step_{step:06d}",
                        step,
                        extra={
                            "backend": "h3",
                            "loss": loss,
                            "sample_cfg": 1.0,
                            "ckpt_mode": mode,
                        },
                        accelerator=acc if fsdp else None,
                        mode=mode,
                    )
            except Exception as exc:
                print(f"[ckpt] step {step} save failed ({mode}): {exc}", flush=True)
            acc.wait_for_everyone()
        if _cf_loss_schedule(step, cfg, steps=steps):
            # Rank0 only: N_clips × N_variants × N_sigma × N_eps forwards; others wait.
            world = int(acc.num_processes)
            rank = int(acc.process_index)
            print(
                f"[cf_loss] rank{rank}/{world} step={step} entering "
                f"(main={acc.is_main_process}) {_cuda_mem_brief()}",
                flush=True,
            )
            if acc.is_main_process:
                try:
                    _run_cf_loss_gap(
                        sample_mod,
                        cfg,
                        out_dir,
                        step,
                        batch,
                        rank=rank,
                        batches=_cf_eval_batches(
                            dataset,
                            cfg,
                            batch,
                            holdout=(
                                cf_holdout_final
                                if step == steps and cf_holdout_final is not None
                                else cf_holdout
                            ),
                        ),
                    )
                except Exception as exc:
                    print(
                        f"[cf_loss] rank{rank} step {step} failed: {type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc()}{_cuda_mem_brief()}",
                        flush=True,
                    )
            else:
                print(
                    f"[cf_loss] rank{rank}/{world} step={step} waiting on barrier "
                    f"while rank0 runs CF (can take tens of minutes for k=16)",
                    flush=True,
                )
            t_bar = time.time()
            print(
                f"[cf_loss] rank{rank}/{world} step={step} barrier ENTER",
                flush=True,
            )
            acc.wait_for_everyone()
            print(
                f"[cf_loss] rank{rank}/{world} step={step} barrier EXIT "
                f"waited={time.time()-t_bar:.1f}s",
                flush=True,
            )
        if should_dump(step, cfg):
            stats = None
            if acc.is_main_process:
                stats = {"step": step, "loss": loss, "ema200": sum(recent) / max(len(recent), 1)}
            try:
                dump_probes(sample_mod, cfg, out_dir, step, stats, rank=acc.process_index, world_size=acc.num_processes)
            except Exception as exc:
                print(f"[probes] rank{acc.process_index} step {step} failed: {exc}", flush=True)
            acc.wait_for_everyone()
            if acc.is_main_process:
                try:
                    finalize_probe_overview(out_dir, step)
                except Exception as exc:
                    print(f"[probes] overview step {step} failed: {exc}", flush=True)

    if acc.is_main_process:
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        print(f"wrote {out_dir / 'history.json'}", flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])
    main()
