"""G/R buckets + T2V / I2V / action2v sampling for Wan SFT.

Each item:
  video: [T,3,H,W] in [-1,1]
  action: [T,A] (zeros if missing)
  caption: str
  task: t2v | i2v | action2v
  bucket: general | robot
"""

from __future__ import annotations

import multiprocessing as mp
import random
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import ClipDirDataset, SyntheticRobotClips


_SYNTH_CAPTIONS = (
    "a small colored square sliding on a dark table, robot workspace camera",
    "robot tabletop, a square block moving left to right",
    "overhead view of a robotic bench, one object translating",
)


class CaptionClipDir(ClipDirDataset):
    def __getitem__(self, idx: int):
        item = super().__getitem__(idx)
        payload = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        caption = payload.get("caption") or payload.get("prompt") or "a robot arm performing a manipulation task"
        item["caption"] = str(caption)
        item["has_action"] = bool(payload.get("action") is not None and torch.as_tensor(payload["action"]).abs().sum() > 0)
        return item


class IndexClipDataset(Dataset):
    """Lazy mp4 (+ optional parquet action) from prepare_data jsonl."""

    def __init__(
        self,
        index_path: str,
        num_frames: int,
        action_dim: int,
        height: int,
        width: int,
        window: str = "linspace",
        window_align: str = "random",
        frame_sizes: list[int] | None = None,
        frame_curriculum: list[dict] | None = None,
        step_box=None,
    ):
        self.rows = []
        for line in Path(index_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.rows.append(json.loads(line))
        if not self.rows:
            raise FileNotFoundError(f"empty index {index_path}")
        self.num_frames = num_frames
        self.action_dim = action_dim
        self.height = height
        self.width = width
        self.window = str(window)
        self.window_align = str(window_align)
        self.frame_sizes = [int(x) for x in (frame_sizes or [num_frames])]
        self.frame_curriculum = frame_curriculum
        self._step_box = step_box
        self._step = 1
        min_t = min(self.frame_sizes)
        if self.window == "contiguous":
            kept = [r for r in self.rows if self._span(r) >= min_t]
            if not kept:
                raise RuntimeError(f"no clips with span>={min_t} in {index_path}")
            self.rows = kept
        self._pool = {t: [r for r in self.rows if self._span(r) >= t] for t in self.frame_sizes}
        for t, pool in self._pool.items():
            if not pool:
                raise RuntimeError(f"no clips with span>={t} in {index_path}")

    def set_step(self, step: int) -> None:
        self._step = int(step)
        if self._step_box is not None:
            self._step_box.value = int(step)

    def _cur_step(self) -> int:
        if self._step_box is not None:
            return int(self._step_box.value)
        return int(self._step)

    def _pick_t(self) -> int:
        weights = {int(self.num_frames): 1.0}
        if self.frame_curriculum:
            chosen = self.frame_curriculum[-1].get("weights") or weights
            for st in self.frame_curriculum:
                if self._cur_step() <= int(st.get("until", 10**18)):
                    chosen = st.get("weights") or chosen
                    break
            weights = {int(k): float(v) for k, v in dict(chosen).items() if float(v) > 0}
        keys = list(weights)
        tot = sum(weights[k] for k in keys) or 1.0
        # Same T on every rank / worker this step so DDP does not wait on a 301 vs 121 straggler.
        rng = random.Random(self._cur_step())
        x = rng.random() * tot
        acc = 0.0
        for k in keys:
            acc += weights[k]
            if x <= acc:
                return k
        return keys[-1]

    @staticmethod
    def _span(rec: dict) -> int:
        if rec.get("end_frame") is not None:
            return int(rec["end_frame"]) - int(rec.get("start_frame") or 0)
        return int(rec.get("length") or 0)

    def __len__(self) -> int:
        return len(self.rows)

    def _probe_n(self, path: str) -> int:
        try:
            import av

            container = av.open(path)
            stream = container.streams.video[0]
            n = int(stream.frames or 0)
            if n <= 0:
                fps = float(stream.average_rate or 30.0)
                if stream.duration is not None:
                    n = int(float(stream.duration * stream.time_base) * fps)
            container.close()
            return max(n, self.num_frames)
        except Exception:
            return self.num_frames

    def _frame_idxs(self, start, end, path: str) -> np.ndarray:
        s = int(start or 0)
        if end is None:
            end = self._probe_n(path)
        e = max(int(end), s + 1)
        span = e - s
        if self.window == "contiguous" and span >= self.num_frames:
            extra = span - self.num_frames
            if self.window_align == "mid":
                off = extra // 2
            elif self.window_align == "start":
                off = 0
            else:
                off = random.randint(0, extra)
            return np.arange(s + off, s + off + self.num_frames, dtype=np.int64)
        return np.linspace(s, e - 1, self.num_frames, dtype=np.int64)

    def _video_av(self, path: str, idxs: np.ndarray) -> torch.Tensor | None:
        try:
            import av
        except ImportError:
            return None
        wanted = [int(i) for i in idxs]
        need = sorted(set(wanted))
        try:
            container = av.open(path)
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate or 30.0)
            try:
                container.seek(int(need[0] / fps / float(stream.time_base)), stream=stream, backward=True)
            except Exception:
                pass
            got: dict[int, np.ndarray] = {}
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                idx = int(round(float(frame.pts * stream.time_base) * fps))
                if idx in need and idx not in got:
                    got[idx] = frame.to_ndarray(format="rgb24")
                if idx > need[-1] and len(got) == len(need):
                    break
            container.close()
        except Exception:
            return None
        if len(got) != len(need):
            return None
        arr = np.stack([got[i] for i in wanted], axis=0)
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0

    def _video(self, rec: dict) -> tuple[torch.Tensor, np.ndarray]:
        path = rec["video"]
        start = rec.get("start_frame")
        end = rec.get("end_frame")
        idxs = self._frame_idxs(start, end, path)
        video = self._video_av(path, idxs)
        if video is None:
            from torchvision.io import read_video

            fps = 30.0
            start_pts = max(int(idxs[0]), 0) / fps
            end_pts = (int(idxs[-1]) + 1) / fps
            frames, _, _ = read_video(path, start_pts=start_pts, end_pts=end_pts, pts_unit="sec")
            if frames.numel() == 0:
                raise RuntimeError(f"empty video {path}")
            video = frames.permute(0, 3, 1, 2).float() / 255.0
            n = video.shape[0]
            if n < 1:
                raise RuntimeError(f"empty slice {path} [{start}:{end}]")
            if getattr(self, "window", "linspace") == "contiguous" and n >= self.num_frames:
                video = video[: self.num_frames]
                idxs = np.arange(int(idxs[0]), int(idxs[0]) + self.num_frames, dtype=np.int64)
            else:
                rel = np.linspace(0, n - 1, self.num_frames, dtype=np.int64)
                video = video[rel]
                idxs = rel + int(idxs[0])
        if video.shape[-2] != self.height or video.shape[-1] != self.width:
            video = F.interpolate(video, size=(self.height, self.width), mode="bilinear", align_corners=False)
        return video * 2 - 1, idxs

    def _action(self, parquet_path: str | None, idxs: np.ndarray) -> torch.Tensor:
        if not parquet_path:
            return torch.zeros(self.num_frames, self.action_dim)
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path, columns=["action"])
        arr = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        arr = arr[idxs]
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[-1] < self.action_dim:
            pad = np.zeros((arr.shape[0], self.action_dim - arr.shape[-1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=-1)
        else:
            arr = arr[..., : self.action_dim]
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int):
        t = self._pick_t()
        pool = self._pool.get(t) or self.rows
        rec = pool[idx % len(pool)]
        prev = self.num_frames
        self.num_frames = t
        try:
            video, idxs = self._video(rec)
            action = self._action(rec.get("action_parquet"), idxs)
        finally:
            self.num_frames = prev
        return {
            "video": video,
            "action": action,
            "caption": str(rec.get("caption") or "a video"),
            "has_action": rec.get("action_parquet") is not None,
            "name": Path(rec["video"]).stem,
            "num_frames": t,
        }


class SynthCaptionClips(SyntheticRobotClips):
    def __getitem__(self, idx: int):
        item = super().__getitem__(idx)
        item["caption"] = _SYNTH_CAPTIONS[idx % len(_SYNTH_CAPTIONS)]
        item["has_action"] = True
        return item


class TaskMixDataset(Dataset):
    """One __getitem__ draws a bucket then a task, matching survey S1/S2 tables."""

    def __init__(self, cfg: dict):
        mix = cfg.get("mix", {})
        self.robot_prob = float(mix.get("robot_prob", 0.70))
        self.general_tasks = mix.get("general_tasks", {"t2v": 0.70, "i2v": 0.30, "action2v": 0.0})
        self.robot_tasks = mix.get("robot_tasks", {"t2v": 0.20, "i2v": 0.80, "action2v": 0.0})
        self.text_drop = float(mix.get("text_drop", 0.15))
        self.action_drop = float(mix.get("action_drop", 0.15))
        self.warmup_frac = float(mix.get("warmup_frac", 0.10))
        self.warmup_robot_tasks = mix.get("warmup_robot_tasks", {"t2v": 0.50, "i2v": 0.50, "action2v": 0.0})
        self._step = 0
        self._max_steps = int(cfg["train"].get("steps", 1000))

        num_frames = int(cfg["model"]["num_frames"])
        action_dim = int(cfg["model"]["action_dim"])
        image_size = int(cfg["model"]["image_size"])
        height = int(cfg["model"].get("height", image_size))
        width = int(cfg["model"].get("width", image_size))
        data = cfg["data"]
        self._step_box = mp.Value("i", 1, lock=False)
        extra = {
            "frame_sizes": cfg["model"].get("frame_sizes"),
            "frame_curriculum": cfg["model"].get("frame_curriculum"),
            "step_box": self._step_box,
        }
        self.robot = self._build_bucket(
            data.get("robot") or data,
            num_frames,
            action_dim,
            image_size,
            height,
            width,
            default_kind="synthetic",
            **extra,
        )
        if self.robot_prob >= 1.0:
            self.general = self.robot
        else:
            gen_cfg = data.get("general")
            if gen_cfg:
                self.general = self._build_bucket(
                    gen_cfg,
                    num_frames,
                    action_dim,
                    image_size,
                    height,
                    width,
                    default_kind="synthetic",
                    **extra,
                )
            else:
                self.general = SynthCaptionClips(
                    length=int(data.get("length", 256)),
                    num_frames=num_frames,
                    image_size=image_size,
                    action_dim=action_dim,
                    seed=int(data.get("seed", 1)) + 17,
                )

    @staticmethod
    def _build_bucket(
        spec: dict,
        num_frames: int,
        action_dim: int,
        image_size: int,
        height: int,
        width: int,
        default_kind: str,
        frame_sizes=None,
        frame_curriculum=None,
        step_box=None,
    ):
        kind = spec.get("kind", default_kind)
        if kind == "clips":
            root = spec.get("root")
            if not root:
                raise ValueError("clips bucket needs data.robot.root or data.general.root")
            return CaptionClipDir(root, num_frames, action_dim)
        if kind == "index":
            path = spec.get("index") or spec.get("root")
            if not path:
                raise ValueError("index bucket needs data.*.index")
            sizes = spec.get("frame_sizes", frame_sizes)
            return IndexClipDataset(
                path,
                num_frames,
                action_dim,
                height,
                width,
                window=str(spec.get("window", "linspace")),
                window_align=str(spec.get("window_align", "random")),
                frame_sizes=sizes,
                frame_curriculum=spec.get("frame_curriculum", frame_curriculum),
                step_box=step_box,
            )
        return SynthCaptionClips(
            length=int(spec.get("length", 256)),
            num_frames=num_frames,
            image_size=image_size,
            action_dim=action_dim,
            seed=int(spec.get("seed", 0)),
        )

    def __len__(self) -> int:
        return max(len(self.robot), 1) * 8

    def set_step(self, step: int) -> None:
        self._step = step
        if self._step_box is not None:
            self._step_box.value = int(step)
        if hasattr(self.robot, "set_step"):
            self.robot.set_step(step)
        if self.general is not self.robot and hasattr(self.general, "set_step"):
            self.general.set_step(step)

    def _pick(self, table: dict[str, float]) -> str:
        keys = list(table)
        weights = [float(table[k]) for k in keys]
        total = sum(weights) or 1.0
        x = random.random() * total
        acc = 0.0
        for k, w in zip(keys, weights):
            acc += w
            if x <= acc:
                return k
        return keys[-1]

    def __getitem__(self, idx: int):
        use_robot = True if self.robot_prob >= 1.0 else random.random() < self.robot_prob
        bucket = "robot" if use_robot else "general"
        src = self.robot if use_robot else self.general
        item = src[idx % len(src)]
        step_now = int(self._step_box.value) if self._step_box is not None else self._step
        warming = step_now < self.warmup_frac * self._max_steps
        table = self.warmup_robot_tasks if (use_robot and warming) else (
            self.robot_tasks if use_robot else self.general_tasks
        )
        task = self._pick(table)
        has_action = bool(item.get("has_action", False))
        if task == "action2v" and not has_action:
            task = "i2v"

        caption = str(item.get("caption", "a robot manipulation video"))
        if task == "i2v" and random.random() < self.text_drop:
            caption = ""
        if task == "action2v":
            caption = ""
            action = item["action"]
            if random.random() < self.action_drop:
                action = torch.zeros_like(action)
        else:
            action = item["action"]

        return {
            "video": item["video"],
            "action": action,
            "caption": caption,
            "task": task,
            "bucket": bucket,
            "name": item.get("name", f"{bucket}_{idx}"),
            "num_frames": int(item.get("num_frames") or item["video"].shape[0]),
        }


def collate_one(batch: list[dict]) -> dict:
    """Batch size is 1 for Wan 5B; keep a thin collate for DataLoader."""
    assert len(batch) == 1
    return batch[0]
