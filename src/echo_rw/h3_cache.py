"""Offline VisualVAE + Qwen3-VL layer-50 cache for MiniMax H3 SFT.

Training keeps only the 33B transformer on GPU. Text tower is 32B and
must not be computed every step.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from echo_rw.h3_torch_io import torch_load_cpu

from echo_rw.h3_flow import (
    AUDIO_CHANNELS,
    AUDIO_LATENT_CHANNELS,
    VAE_LATENT_CHANNELS,
    align_frame_count,
    audio_latent_t,
    latent_hw,
    placeholder_audio_latents,
    video_latent_t,
)


CACHE_VERSION = 1


def cache_item_schema(
    num_frames: int,
    height: int,
    width: int,
    text_len: int | None = None,
) -> dict[str, tuple]:
    frames = align_frame_count(num_frames)
    lt = video_latent_t(frames)
    lh, lw = latent_hw(height, width)
    ta = audio_latent_t(frames)
    cond_rows = (lh // 2) * (lw // 2)  # one keyframe, patch 2x2
    schema = {
        "video_latents": (VAE_LATENT_CHANNELS, lt, lh, lw),
        "audio_latents": (AUDIO_CHANNELS, AUDIO_LATENT_CHANNELS, ta),
        "keyframe_cond_anchor": (cond_rows, VAE_LATENT_CHANNELS * 1 * 2 * 2),
        "num_frames": frames,
        "height": height,
        "width": width,
    }
    if text_len is not None:
        schema["prompt_embeds"] = (int(text_len), 5120)
        schema["text_token_tags"] = (int(text_len),)
    return schema


def validate_cache_item(item: dict[str, Any]) -> dict[str, Any]:
    frames = align_frame_count(int(item["num_frames"]))
    height = int(item["height"])
    width = int(item["width"])
    expect = cache_item_schema(frames, height, width)
    video = _as_video_latents(item["video_latents"])
    if tuple(video.shape) != expect["video_latents"]:
        raise ValueError(f"video_latents {tuple(video.shape)} != {expect['video_latents']}")
    audio = _as_audio_latents(item.get("audio_latents"), frames)
    if tuple(audio.shape) != expect["audio_latents"]:
        raise ValueError(f"audio_latents {tuple(audio.shape)} != {expect['audio_latents']}")
    key = torch.as_tensor(item["keyframe_cond_anchor"])
    if tuple(key.shape) != expect["keyframe_cond_anchor"]:
        raise ValueError(f"keyframe_cond_anchor {tuple(key.shape)} != {expect['keyframe_cond_anchor']}")
    embeds = torch.as_tensor(item["prompt_embeds"])
    tags = torch.as_tensor(item["text_token_tags"])
    if embeds.ndim != 2 or embeds.shape[-1] != 5120:
        raise ValueError(f"prompt_embeds must be [L,5120], got {tuple(embeds.shape)}")
    if tags.ndim != 1 or int(tags.shape[0]) != int(embeds.shape[0]):
        raise ValueError("text_token_tags length must match prompt_embeds")
    if frames % 17 != 5:
        raise ValueError(f"num_frames {frames} is not 17n+5")
    item = dict(item)
    item["video_latents"] = video
    item["audio_latents"] = audio
    item["keyframe_cond_anchor"] = key
    item["prompt_embeds"] = embeds
    item["text_token_tags"] = tags
    item["num_frames"] = frames
    item["keyframe_indices"] = list(item.get("keyframe_indices") or [0])
    return item


def _as_video_latents(z: torch.Tensor) -> torch.Tensor:
    z = torch.as_tensor(z)
    if z.ndim == 5:
        z = z[0]
    if z.ndim != 4:
        raise ValueError(f"video_latents must be [24,T,H,W], got {tuple(z.shape)}")
    return z


def _as_audio_latents(z, num_frames: int) -> torch.Tensor:
    if z is None:
        return placeholder_audio_latents(num_frames)
    z = torch.as_tensor(z)
    if z.ndim == 4:
        z = z[0]
    return z


def cache_name(rec: dict, num_frames: int) -> str:
    ep = rec.get("episode_id", rec.get("episode_index", "x"))
    stem = Path(str(rec.get("video") or rec.get("name") or "clip")).stem
    start = rec.get("start_frame")
    if start is None:
        return f"{stem}_{ep}_f{int(num_frames)}.pt"
    return f"{stem}_{ep}_s{int(start)}_f{int(num_frames)}.pt"


def save_cache_item(path: str | Path, item: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = validate_cache_item(item)
    payload = {
        "version": CACHE_VERSION,
        "video_latents": clean["video_latents"].half(),
        "audio_latents": clean["audio_latents"].half(),
        "keyframe_cond_anchor": clean["keyframe_cond_anchor"].half(),
        "prompt_embeds": clean["prompt_embeds"].half(),
        "text_token_tags": clean["text_token_tags"].to(torch.long),
        "caption": str(clean.get("caption") or ""),
        "num_frames": int(clean["num_frames"]),
        "height": int(clean["height"]),
        "width": int(clean["width"]),
        "video": clean.get("video"),
        "keyframe_indices": clean["keyframe_indices"],
        "name": clean.get("name"),
    }
    if clean.get("traj_poses") is not None:
        payload["traj_poses"] = torch.as_tensor(clean["traj_poses"]).float()
    if clean.get("traj_gripper") is not None:
        payload["traj_gripper"] = torch.as_tensor(clean["traj_gripper"]).float()
    if clean.get("eef_v2") is not None:
        payload["eef_v2"] = clean["eef_v2"]
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_cache_item(path: str | Path, *, retries: int = 3) -> dict[str, Any]:
    blob = torch_load_cpu(path, retries=retries)
    return validate_cache_item(blob)


def write_index(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def read_index(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def find_prompt_cache_row(
    rows: list[dict],
    prompt: str,
    video: str | None = None,
    start_frame=None,
) -> dict | None:
    """Match cached PE by caption. Video is a hint, not a license to ignore text."""
    prompt = str(prompt or "")
    want = str(video or "")
    start = None if start_frame is None else str(start_frame)
    if want:
        for rec in rows:
            if str(rec.get("video") or "") != want:
                continue
            if start is not None and str(rec.get("start_frame")) != start:
                continue
            if prompt and str(rec.get("caption") or "") != prompt:
                continue
            return rec
        if start is not None:
            for rec in rows:
                if str(rec.get("video") or "") != want:
                    continue
                if prompt and str(rec.get("caption") or "") != prompt:
                    continue
                return rec
    if prompt:
        for rec in rows:
            if str(rec.get("caption") or "") == prompt:
                return rec
    return None


def clip_span(rec: dict) -> int:
    if rec.get("end_frame") is not None:
        return int(rec["end_frame"]) - int(rec.get("start_frame") or 0)
    return int(rec.get("length") or 0)


def merge_shard_indexes(cache_dir: str | Path) -> dict[str, int]:
    """Concat ``index*.shardN.jsonl`` into ``index.jsonl`` / ``index_train.jsonl``."""
    cache_dir = Path(cache_dir)
    shards = sorted(cache_dir.glob("index.shard*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"no index.shard*.jsonl under {cache_dir}")
    seen: set[str] = set()
    all_rows: list[dict] = []
    for path in shards:
        for row in read_index(path):
            key = str(row.get("cache") or row.get("name") or "")
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            all_rows.append(row)
    write_index(cache_dir / "index.jsonl", all_rows)
    train = [r for r in all_rows if r.get("split") == "train"]
    write_index(cache_dir / "index_train.jsonl", train)
    return {"shards": len(shards), "all": len(all_rows), "train": len(train)}


class H3CacheDataset(Dataset):
    """Reads ``prepare_h3_cache.py`` shards. Always I2V; action2v falls back."""

    def __init__(
        self,
        cache_index: str | Path,
        cache_dir: str | Path | None = None,
        split: str | None = None,
        text_dir: str | Path | None = None,
    ):
        self.rows = read_index(cache_index)
        if split:
            self.rows = [r for r in self.rows if r.get("split") == split]
        if not self.rows:
            raise FileNotFoundError(f"empty H3 cache index {cache_index}")
        self.cache_dir = Path(cache_dir) if cache_dir else Path(cache_index).parent
        # Re-encoded prompt embeddings (echo_rw.h3_text_shot) replace the cached ones.
        self.text_dir = Path(text_dir) if text_dir else None
        self._step = 1

    def __len__(self) -> int:
        return len(self.rows)

    def set_step(self, step: int) -> None:
        self._step = int(step)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Skip unreadable rows locally — never raise to train loop (NCCL death).
        n = len(self.rows)
        last_err: BaseException | None = None
        for offset in range(min(n, 8)):
            try:
                return self._load_row((int(idx) + offset) % n)
            except Exception as err:  # noqa: BLE001
                last_err = err
                warnings.warn(
                    f"[h3_cache] skip row {(int(idx) + offset) % n}: {err}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        raise RuntimeError(f"h3_cache: 8 consecutive rows unreadable near idx={idx}: {last_err}") from last_err

    def _load_row(self, idx: int) -> dict[str, Any]:
        rec = self.rows[idx % len(self.rows)]
        pt = rec.get("cache") or rec.get("path")
        path = Path(pt)
        if not path.is_file():
            path = self.cache_dir / path
        item = load_cache_item(path)
        out = {
            "video_latents": item["video_latents"],
            "audio_latents": item["audio_latents"],
            "prompt_embeds": item["prompt_embeds"],
            "text_token_tags": item["text_token_tags"],
            "keyframe_cond_anchor": item["keyframe_cond_anchor"],
            "keyframe_indices": item["keyframe_indices"],
            "caption": item.get("caption") or rec.get("caption") or "",
            "num_frames": int(item["num_frames"]),
            "height": int(item["height"]),
            "width": int(item["width"]),
            "task": "i2v",
            "bucket": rec.get("bucket", "robot"),
            "name": item.get("name") or rec.get("name") or path.stem,
            "video": item.get("video") or rec.get("video"),
            "cache": str(path),
        }
        if self.text_dir is not None:
            from echo_rw.h3_text_shot import load_text_sidecar, text_sidecar_path

            side = text_sidecar_path(self.text_dir, path)
            if side.is_file():
                try:
                    out.update(load_text_sidecar(side))
                except Exception as err:  # noqa: BLE001 — keep cache PE
                    warnings.warn(
                        f"[h3_cache] text sidecar unreadable, using cache PE: {side} ({err})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                # Phi-pool rows often have no text_pe_v3 sidecar and fall back to
                # the prompt embedding already stored in the latent. Warn once per
                # process; a unique path on every row would flood the train log.
                n_miss = getattr(self, "_text_sidecar_misses", 0) + 1
                self._text_sidecar_misses = n_miss
                if n_miss == 1:
                    warnings.warn(
                        "[h3_cache] missing text sidecar, using cache PE "
                        f"(later misses on this process are not logged). first={side}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        from echo_rw.h3_traj import load_traj_sidecar, traj_sidecar_path

        # An explicit per-row sidecar (e.g. head-camera frame) overrides the
        # trajectory baked into the cache item.
        override = load_traj_sidecar(rec["traj"]) if rec.get("traj") else None
        if override:
            out.update(override)
        else:
            if item.get("traj_poses") is not None:
                out["traj_poses"] = torch.as_tensor(item["traj_poses"]).float()
            if item.get("traj_gripper") is not None:
                out["traj_gripper"] = torch.as_tensor(item["traj_gripper"]).float()
        if "traj_poses" not in out:
            candidates = []
            candidates.append(traj_sidecar_path(self.cache_dir, rec, int(item["num_frames"])))
            candidates.append(self.cache_dir / "traj" / f"{path.stem}_traj.pt")
            candidates.append(path.with_name(path.stem + "_traj.pt"))
            for side in candidates:
                loaded = load_traj_sidecar(side)
                if loaded:
                    out.update(loaded)
                    break
        if "traj_poses" not in out and item.get("eef_v2") is not None:
            from echo_rw.h3_traj import eef_v2_to_traj

            traj = eef_v2_to_traj(item["eef_v2"])
            out["traj_poses"] = traj["traj_poses"]
            out["traj_gripper"] = traj["traj_gripper"]
            out["traj_valid"] = traj["traj_valid"]
        # select_v2 puts clips whose trajectory failed QA (camera moved, arm not
        # visible, grippers out of frame, ...) in tier "i2v": train them without action.
        if rec.get("tier") not in (None, "traj"):
            out["traj_valid"] = False
        if item.get("eef_v2") is not None:
            out["eef_v2"] = item["eef_v2"]
            if item["eef_v2"].get("embodiment_id") is not None:
                out["embodiment_id"] = int(torch.as_tensor(item["eef_v2"]["embodiment_id"]).reshape(-1)[0])
        return out


def make_synthetic_cache_item(
    num_frames: int = 22,
    height: int = 480,
    width: int = 832,
    text_len: int = 8,
    seed: int = 0,
    with_traj: bool = False,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    frames = align_frame_count(num_frames)
    lt = video_latent_t(frames)
    lh, lw = latent_hw(height, width)
    cond_rows = (lh // 2) * (lw // 2)
    item = {
        "video_latents": torch.randn(VAE_LATENT_CHANNELS, lt, lh, lw, generator=g),
        "audio_latents": placeholder_audio_latents(frames),
        "keyframe_cond_anchor": torch.randn(cond_rows, VAE_LATENT_CHANNELS * 4, generator=g),
        "prompt_embeds": torch.randn(text_len, 5120, generator=g),
        "text_token_tags": torch.ones(text_len, dtype=torch.long),
        "caption": "synthetic h3 cache",
        "num_frames": frames,
        "height": height,
        "width": width,
        "video": "synthetic.mp4",
        "keyframe_indices": [0],
        "name": "synthetic",
    }
    if with_traj:
        from echo_rw.h3_traj import make_synthetic_traj

        item.update(make_synthetic_traj(frames, seed=seed))
    return validate_cache_item(item)
