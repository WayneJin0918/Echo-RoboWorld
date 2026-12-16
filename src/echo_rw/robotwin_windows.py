"""Episode-local RoboTwin windows: 33 raw rows, 32 next poses, 9 RGB frames."""

from __future__ import annotations

import json
import re
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "indexes/robot10s_v2_robotwin_pe.jsonl"
DEFAULT_DATA = ROOT / "data/robotwin2"
RAW_ROWS = 33
ACTION_HORIZON = 32
VIDEO_STRIDE = 4
VIDEO_FRAMES = 9
DEMO_FPS = 30
DEMO_VIDEO_STRIDE = 1
DEMO_RAW_ROWS = 158
DEMO_MIN_RAW_ROWS = 124


def local_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    if not path.is_absolute():
        return root / path
    if path.exists():
        return path
    marker = "/data/robotwin2/"
    if marker in str(path):
        return root / "data/robotwin2" / str(path).split(marker, 1)[1]
    return path


def load_eef(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def native_eef20(eef: dict) -> np.ndarray:
    return np.concatenate([
        np.concatenate([eef["pos"][:, arm], eef["rot6d"][:, arm],
                        eef["grip"][:, arm:arm + 1]], axis=-1)
        for arm in range(2)
    ], axis=-1).astype(np.float32)


@dataclass
class RoboTwinWindow:
    ordinal: int
    parent: dict
    start: int
    parent_eef: dict = field(repr=False)
    read_error: str | None = None
    raw_rows: int = RAW_ROWS
    video_stride: int = VIDEO_STRIDE

    @property
    def sample_id(self) -> str:
        return f"robotwin_{self.ordinal:09d}_s{self.start:06d}"

    @property
    def raw_indices(self) -> np.ndarray:
        return np.arange(self.start, self.start + self.raw_rows, dtype=np.int64)

    @property
    def video_indices(self) -> np.ndarray:
        return self.raw_indices[::self.video_stride]

    @property
    def eef(self) -> dict:
        result = {}
        for key in ("pos", "rot6d", "grip"):
            if key in self.parent_eef:
                values = self.parent_eef[key]
                result[key] = values[self.start:self.start + self.raw_rows] if values.ndim else values
        for key in ("mask_pos", "mask_rot", "mask_grip"):
            if key in self.parent_eef:
                result[key] = self.parent_eef[key]
        for key in ("frame", "grip_convention", "fps", "embodiment"):
            if key in self.parent_eef:
                result[key] = self.parent_eef[key]
        result["src_idx"] = self.raw_indices
        return result


def _demo_candidates(lines, manifest: Path):
    references = {}
    starts = {}
    for item in json.loads(manifest.read_text())["items"]:
        match = re.search(r"_s(\d+)$", item["sample_id"])
        if match is None:
            raise ValueError(f"Demo reference has no window start: {item['sample_id']}")
        start = int(match[1])
        references[str(local_path(item["source_video"]))] = start
        starts.setdefault(item["task"], start)
    if not starts:
        raise ValueError(f"No reference tasks in demo manifest: {manifest}")
    queues = {task: [] for task in starts}
    seen = set()
    for line_number, line in lines:
        try:
            parent = json.loads(line)
            task = parent["task"]
            if task not in starts or parent.get("family") != "robotwin" or parent.get("camera", "head") != "head":
                continue
            video = str(local_path(parent["video"]))
            fps = float(parent["fps"])
            if video in seen or fps != DEMO_FPS:
                continue
            duration = parent.get("duration")
            duration_rows = round(float(duration) * fps) if duration is not None else None
            if duration_rows is not None and duration_rows < DEMO_MIN_RAW_ROWS:
                continue
            episode = int(parent["episode_key"].rsplit("/episode", 1)[-1])
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
        seen.add(video)
        priority = (video not in references, episode >= 50, duration is None, parent.get("arms_visible") != 2,
                    parent.get("arms_visible_last") != 2, episode, line_number)
        queues[task].append((priority, line_number, line, references.get(video, starts[task]), duration_rows))
    active = deque(deque(sorted(queue)) for queue in queues.values() if queue)
    while active:
        queue = active.popleft()
        _, line_number, line, start, duration_rows = queue.popleft()
        yield line_number, line, start, duration_rows
        if queue:
            active.append(queue)


def iter_robotwin_windows(index: Path = DEFAULT_INDEX, *, window_stride: int = 32,
                         limit: int | None = None, shard: int = 0, world: int = 1,
                         data_root: Path = DEFAULT_DATA, demo_manifest: Path | None = None,
                         demo_video_stride: int = DEMO_VIDEO_STRIDE, demo_raw_rows: int = DEMO_RAW_ROWS):
    if world < 1 or not 0 <= shard < world or window_stride < 1 or (limit is not None and limit < 0):
        raise ValueError("Invalid shard/world/window_stride/limit")
    if demo_manifest and (demo_video_stride != DEMO_VIDEO_STRIDE or not DEMO_MIN_RAW_ROWS <= demo_raw_rows <= DEMO_FPS * 7):
        raise ValueError("Demo requires stride 1 and a raw row budget within 4–7 seconds")
    calib_path = data_root / "head_calib/index.jsonl"
    calibration = {}
    if calib_path.is_file():
        with calib_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    calibration[Path(record["video"]).stem] = record
    ordinal = 0
    with index.open(encoding="utf-8") as handle:
        lines = ((line_number, line) for line_number, line in enumerate(handle, 1) if line.strip())
        candidates = _demo_candidates(lines, demo_manifest) if demo_manifest else (
            (line_number, line, None, None) for line_number, line in lines)
        for line_number, line, demo_start, duration_rows in candidates:
            if limit is not None and ordinal >= limit:
                return
            if demo_manifest and ordinal % world != shard:
                ordinal += 1
                continue
            read_error = None
            eef = {}
            try:
                parent = json.loads(line)
                if not isinstance(parent, dict):
                    raise ValueError("Index row must be an object")
            except (ValueError, TypeError) as exc:
                parent = {"index_line": line_number}
                read_error = str(exc)
            parent = dict(parent, index_line=line_number, index_path=str(index.resolve()))
            for key in ("video", "eef_path", "params_dir", "raw_hdf5", "expert_archive"):
                if parent.get(key) is not None:
                    try:
                        parent[key] = str(local_path(parent[key]))
                    except (ValueError, TypeError) as exc:
                        read_error = f"Invalid {key}: {exc}"
                        parent.pop(key)
            calib = calibration.get(Path(parent.get("video", "")).stem, {})
            if not parent.get("params_dir") and calib.get("params_dir"):
                parent["params_dir"] = str(local_path(calib["params_dir"]))
            parent["calib_record"] = calib
            try:
                eef = load_eef(Path(parent["eef_path"]))
                length = len(eef["pos"])
            except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                length = 0
                read_error = f"{type(exc).__name__}: {exc}"
            raw_rows, video_stride = RAW_ROWS, VIDEO_STRIDE
            if demo_start is not None:
                video_stride = demo_video_stride
                clip_rows = min(length, duration_rows) if duration_rows is not None else length
                available_rows = min(demo_raw_rows, clip_rows) if not read_error else demo_raw_rows
                raw_rows = available_rows - (available_rows - 5) % 17
                if raw_rows < DEMO_MIN_RAW_ROWS:
                    ordinal += 1
                    continue
                starts = (min(demo_start, max(0, clip_rows - raw_rows)),)
            else:
                starts = range(0, length - raw_rows + 1, window_stride) if length >= raw_rows else (0,)
            for start in starts:
                if limit is not None and ordinal >= limit:
                    return
                if ordinal % world == shard:
                    yield RoboTwinWindow(ordinal, parent, start, eef, read_error, raw_rows, video_stride)
                ordinal += 1


def read_video_frames(path: Path, indices: np.ndarray):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Unreadable video: {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= int(indices[-1]):
            raise ValueError("Video shorter than t+1 window")
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
        wanted = set(indices.tolist())
        for frame_index in range(int(indices[0]), int(indices[-1]) + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video decode failed at row {frame_index}")
            if frame_index in wanted:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return frames, count
    finally:
        capture.release()


def resolve_raw_lineage(parent: dict, eef: dict, raw_root: Path) -> dict:
    import h5py

    task = str(parent.get("task", ""))
    episode = str(parent.get("episode_key", "")).split("/")[-1]
    if not task or Path(task).name != task or not episode or Path(episode).name != episode:
        return {"raw_candidates": [], "demo_verified": False, "raw_match": "missing_identity"}
    if parent.get("raw_hdf5"):
        candidates = [Path(parent["raw_hdf5"])]
    else:
        candidates = [raw_root / task / bucket / "data" / f"{episode}.hdf5"
                      for bucket in ("aloha-agilex_clean_50", "aloha-agilex_randomized_500")]
    matches = []
    errors = []
    for path in candidates:
        if not path.is_file():
            continue
        try:
            with h5py.File(path, "r") as archive:
                valid = True
                for arm, name in enumerate(("left", "right")):
                    pose = np.asarray(archive[f"endpose/{name}_endpose"])
                    grip = np.asarray(archive[f"endpose/{name}_gripper"]).reshape(-1)
                    valid &= (pose.shape == (len(eef["pos"]), 7) and len(grip) == len(eef["pos"]) and
                              np.isfinite(pose).all() and np.isfinite(grip).all() and
                              np.all((grip >= 0) & (grip <= 1)) and
                              np.allclose(np.linalg.norm(pose[:, 3:7], axis=-1), 1, atol=2e-3) and
                              np.allclose(pose[:, :3], eef["pos"][:, arm], atol=2e-6, rtol=0) and
                              np.allclose(grip, eef["grip"][:, arm], atol=2e-6, rtol=0))
                if valid:
                    matches.append(path.resolve())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    result = {"raw_candidates": [str(path) for path in candidates if path.is_file()],
              "raw_matches": [str(path) for path in matches], "raw_errors": errors,
              "raw_match": "unique" if len(matches) == 1 else "ambiguous" if matches else "unmatched",
              "demo_verified": False, "task_success": "unknown"}
    if len(matches) == 1:
        path = matches[0]
        bucket = path.parent.parent.name
        result.update(raw_hdf5=str(path), source_bucket=bucket,
                      demo_evidence="raw_position_gripper_match; no_native_success_oracle")
        archive = path.parent.parent.with_suffix(".zip")
        if bucket in ("aloha-agilex_clean_50", "aloha-agilex_randomized_500"):
            result["source_bucket"] = "clean" if "clean_50" in bucket else "randomized"
            if archive.is_file():
                result["expert_archive"] = str(archive)
                try:
                    with zipfile.ZipFile(archive) as source:
                        member = source.getinfo(f"{bucket}/data/{path.name}")
                    if member.file_size == path.stat().st_size:
                        result["demo_verified"] = True
                        result["demo_evidence"] += "; expert_zip_member_path_size_verified_not_success_oracle"
                except (OSError, KeyError, zipfile.BadZipFile):
                    result["demo_evidence"] += "; expert_zip_membership_unverified"
    return result
