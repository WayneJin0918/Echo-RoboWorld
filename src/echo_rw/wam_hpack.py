"""Read strictly audited RoboTwin H packs without materializing a latent cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .robotwin_windows import ACTION_HORIZON, RAW_ROWS, VIDEO_FRAMES, VIDEO_STRIDE
from .wam_postgen import SCHEMA, reject_json_constant

INDEX_CONTRACT = "raw_generated_h_pack_v1"
SAMPLING_POLICY = "uniform_diagnostic_override_zero"
ROBOTWIN_CONTRACT = {
    "embodiment": "aloha-agilex",
    "action_mode": "eef",
    "num_frames": RAW_ROWS,
    "video_stride": VIDEO_STRIDE,
    "unify_action": False,
    "normalize_mode": None,
    "multiview": False,
    "target_camera": "head_camera",
    "eef20_rotation_contract": "openwam_robotwin_wxyz_wire_v1",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_json_constant)


def require_complete_index(index: Path) -> Path:
    index = index.resolve()
    report_path = index.with_name("audit_report.json")
    meta_path = index.with_suffix(".meta.json")
    report = read_json(report_path)
    if (report.get("status") != "complete" or report.get("strict_schema") != SCHEMA
            or report.get("campaign") != "robotwin" or report.get("production_approved") is not False):
        raise ValueError(f"RoboTwin strict audit is not complete: {report_path} (status={report.get('status')})")
    if not index.is_file() or not meta_path.is_file():
        raise ValueError(f"Strict audit finished but training index is not published: {index}")
    strict_path = index.with_name("strict_accepted.jsonl")
    meta = read_json(meta_path)
    if meta.get("index_contract") != INDEX_CONTRACT or meta.get("strict_schema") != SCHEMA:
        raise ValueError(f"Expected {INDEX_CONTRACT}: {meta_path}")
    if (meta.get("index_train") != str(index) or meta.get("audit_report") != str(report_path)
            or meta.get("source_strict_accepted") != str(strict_path)
            or report.get("strict_accepted") != str(strict_path) or not strict_path.is_file()
            or not report.get("strict_accepted_count")
            or meta.get("train_rows") != report["strict_accepted_count"]
            or meta.get("production_approved") is not False or meta.get("native_ready") is not False):
        raise ValueError(f"Inconsistent strict index metadata: {meta_path}")
    return index


def _media_path(row: dict, field: str) -> Path:
    path = Path(row[field])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"{field} is not an existing absolute pack path: {path}")
    return path


def _actions(path: Path) -> dict[str, torch.Tensor]:
    shapes = {"raw_eef20": (RAW_ROWS, 20), "action": (ACTION_HORIZON, 20), "proprio": (1, 20)}
    shapes.update(action_mask=shapes["action"], proprio_mask=shapes["proprio"])
    with np.load(path, allow_pickle=False) as pack:
        if (pack["frame"].item(), pack["grip_convention"].item(), pack["embodiment"].item()) != (
            "robotwin_sim", "robotwin_1open", "agilex_cobot"
        ):
            raise ValueError(f"Unexpected RoboTwin EEF semantics: {path}")
        result = {}
        for key, shape in shapes.items():
            value = pack[key]
            dtype = np.bool_ if key.endswith("_mask") else np.float32
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} shape/dtype/value: {path}")
            result[key] = torch.from_numpy(value)
        if (not torch.equal(result["action"], result["raw_eef20"][1:])
                or not torch.equal(result["proprio"], result["raw_eef20"][:1])):
            raise ValueError(f"Invalid raw33 → t+1 action/proprio split: {path}")
    return result


def _read_frames(path: Path) -> list[Image.Image]:
    import av

    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if len(frames) == VIDEO_FRAMES:
                raise ValueError(f"Expected exactly {VIDEO_FRAMES} decoded frames: {path}")
            frames.append(frame.to_image())
    if len(frames) != VIDEO_FRAMES:
        raise ValueError(f"Expected {VIDEO_FRAMES} decoded frames, got {len(frames)}: {path}")
    return frames


def openwam_robotwin_wire_eef20(raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Match the official client: RoboTwin wxyz positions fed into its xyzw codec.

    The pack's rot6d represents the physical rotation, unlike this wire encoding.
    Applying the client's inverse xyzw codec to the wire values restores the wxyz
    sequence expected by RoboTwin's EE planner. XYZ, gripper and masks do not change.
    """
    from openwam.dataloader.transforms.rotation import quat_xyzw_to_rotation_6d, rotation_6d_to_quat_xyzw

    result = raw.clone()
    for rotation in (slice(3, 9), slice(13, 19)):
        valid = mask[:, rotation].all(dim=-1)
        if valid.any():
            xyzw = rotation_6d_to_quat_xyzw(raw[valid, rotation].numpy())
            result[valid, rotation] = torch.from_numpy(quat_xyzw_to_rotation_6d(xyzw[..., [3, 0, 1, 2]]))
    return result


class RoboTwinHPackDataset(Dataset):
    """Small clean-only H subset; video tensors are [T,3,H,W] in [-1,1]."""

    def __init__(self, index: str | Path, *, task: str, max_rows: int, sampling_policy: str):
        if max_rows < 1 or sampling_policy != SAMPLING_POLICY:
            raise ValueError(f"Specify max_rows > 0 and sampling_policy={SAMPLING_POLICY}")
        self.index = require_complete_index(Path(index))
        self.rows = []
        parents = set()
        with self.index.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line, parse_constant=reject_json_constant)
                if (row.get("task"), row.get("source_bucket")) != (task, "clean"):
                    continue
                if row.get("raw_match") != "unique":
                    continue
                self._validate_row(row)
                parent = row["parent_episode_key"]
                if parent in parents:
                    continue
                self.rows.append(row)
                parents.add(parent)
                if len(self.rows) == max_rows:
                    break
        if len(self.rows) != max_rows:
            raise ValueError(f"Only {len(self.rows)}/{max_rows} clean parent episodes for {task}: {self.index}")

    @staticmethod
    def _validate_row(row: dict) -> None:
        expected = {
            "index_contract": INDEX_CONTRACT, "strict_schema": SCHEMA, "strict_audit": "passed",
            "family": "robotwin", "domain": "robotwin_in_domain", "data_class": "H",
            "embodiment": "agilex_cobot", "camera_layout_id": "robotwin_head_only", "pe_version": "v3",
            "normalization_id": "none_metric_eef20", "task_success": "unknown", "split": "train",
            "start_frame": 0, "end_frame": VIDEO_FRAMES, "length": VIDEO_FRAMES, "num_frames": VIDEO_FRAMES,
            "raw_rows": RAW_ROWS, "action_horizon": ACTION_HORIZON, "action_target_offset": 1,
            "proprio_row": 0, "video_stride": VIDEO_STRIDE, "sampling_weight": 0,
        }
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"{row.get('sample_id')}: expected {key}={value!r}, got {row.get(key)!r}")
        if row.get("production_approved") is not False or row.get("native_ready") is not False:
            raise ValueError("Only non-approved H diagnostics may use this reader")
        if not isinstance(row.get("caption"), str) or not row["caption"].strip():
            raise ValueError("H-pack PE caption missing")
        if (row.get("decode_backend") not in {"taeh3", "h3-vae"}
                or row["decode_backend"] != row.get("video_decode_backend")):
            raise ValueError("H-pack decoder provenance missing or inconsistent")

    def __len__(self) -> int:
        return len(self.rows)

    def _read_pack(self, idx: int) -> tuple[dict, list[Image.Image], Image.Image]:
        row = self.rows[idx]
        actions = _actions(_media_path(row, "action_pack"))
        maps = torch.load(_media_path(row, "maps"), map_location="cpu", weights_only=True)["maps"]
        if (not isinstance(maps, torch.Tensor) or maps.ndim != 4 or maps.shape[-1] != 6
                or list(maps.shape) != row.get("maps_shape") or not torch.isfinite(maps).all()):
            raise ValueError(f"Invalid raw maps tensor for {row['sample_id']}")
        frames = _read_frames(_media_path(row, "video"))
        with Image.open(_media_path(row, "first_frame")) as image:
            first = image.convert("RGB")
        if any(frame.size != first.size for frame in frames):
            raise ValueError(f"Video/conditioning frame size mismatch: {row['sample_id']}")
        sample = {
            **actions, "maps": maps, "video_mask": torch.ones(VIDEO_FRAMES, dtype=torch.bool),
            "caption": row["caption"], "decode_backend": row["decode_backend"],
            "sample_id": row["sample_id"], "parent_episode_key": row["parent_episode_key"],
            "data_class": "H", "sampling_weight": row["sampling_weight"],
            "native_ready": False, "production_approved": False,
        }
        return sample, frames, first

    def __getitem__(self, idx: int) -> dict:
        sample, frames, first = self._read_pack(idx)
        video = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames])).permute(0, 3, 1, 2)
        first_frame = torch.from_numpy(np.array(first)).permute(2, 0, 1)
        return dict(sample, video=video.float().div_(127.5).sub_(1),
                    first_frame=first_frame.float().div_(127.5).sub_(1))


class OpenWAMRoboTwinHPackDataset(RoboTwinHPackDataset):
    """OpenWAM list[PIL] input and the official client's 20D wire convention."""

    @classmethod
    def from_config(cls, config, split: str = "train") -> OpenWAMRoboTwinHPackDataset:
        if split != "train" or any(config[key] != value for key, value in ROBOTWIN_CONTRACT.items()):
            raise ValueError("Only clean RoboTwin raw EEF20, head-only training is supported")
        dataset = cls(config["index"], task=config["task"], max_rows=config["max_rows"],
                      sampling_policy=config["sampling_policy"])
        dataset.height, dataset.width = config["height"], config["width"]
        if min(dataset.height, dataset.width) < 32 or dataset.height % 32 or dataset.width % 32:
            raise ValueError("Wan TI2V dimensions must be positive multiples of 32")
        dataset.instructions = []
        for row in dataset.rows:
            hdf5 = Path(row["raw_hdf5"])
            if hdf5.parent.parent.name != f"{ROBOTWIN_CONTRACT['embodiment']}_clean_50":
                raise ValueError(f"Expected clean ALOHA-AgileX episode lineage: {hdf5}")
            instructions = read_json(hdf5.parent.parent / "instructions" / hdf5.with_suffix(".json").name)["seen"]
            if (not isinstance(instructions, list) or not instructions
                    or not isinstance(instructions[0], str) or not instructions[0].strip()):
                raise ValueError(f"No seen RoboTwin instruction for {hdf5}")
            dataset.instructions.append(instructions[0])
        return dataset

    def __getitem__(self, idx: int) -> dict:
        from openwam.dataloader.transforms.multiview import crop_and_resize, format_prompt_for_inference

        sample, frames, first = self._read_pack(idx)
        for key in ("action", "proprio"):
            sample[key] = openwam_robotwin_wire_eef20(sample[key], sample[f"{key}_mask"])
        return dict(sample, video=[crop_and_resize(frame, self.height, self.width) for frame in frames],
                    first_frame_image=[crop_and_resize(first, self.height, self.width)],
                    prompt=format_prompt_for_inference(self.instructions[idx]))
