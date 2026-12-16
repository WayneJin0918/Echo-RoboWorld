"""Camera-frame EE trajectory for H3 action embedding.

Follows EchoWM's data contract, not the 7-D RT-1 vector:
relative to the first frame, shared translation scale, then resampled
to H3 video latent time. Audio is not used. EEF in the robot base
frame is converted here; the DiT only sees the packed feature.

OOD inference should send the same camera-frame object that training
stores in the traj sidecar — see ``parse_ood_traj``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from echo_rw.h3_flow import video_latent_t


N_EE = 2
SE3_FEAT = 12  # flattened R (9) + t (3)
TRAJ_FEAT_DIM = N_EE * SE3_FEAT + N_EE  # + gripper
TRAJ_VEL_DIM = N_EE * 3 + N_EE  # xyz Δ + gripper Δ
TRAJ_FEAT_DIM_VEL = TRAJ_FEAT_DIM + TRAJ_VEL_DIM
# Shared scale, EchoWM-style. 0.3 m is a typical AgiBot reach inside one clip.
TRAJ_TRANSLATION_SCALE = 0.30


def _as_tensor(x, *, dtype=torch.float32) -> torch.Tensor:
    t = torch.as_tensor(x)
    return t.to(dtype=dtype)


def rot_from_quat_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """AgiBot stores flange quaternion as xyzw. ``quat`` [..., 4] → [..., 3, 3]."""
    q = _as_tensor(quat)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    r00 = 1 - 2 * (yy + zz)
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)
    r10 = 2 * (xy + wz)
    r11 = 1 - 2 * (xx + zz)
    r12 = 2 * (yz - wx)
    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = 1 - 2 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def se3_from_quat_xyz(quat: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    """Build ``[..., 4, 4]`` from xyzw quat and meters."""
    xyz = _as_tensor(xyz)
    rot = rot_from_quat_xyzw(quat)
    eye = torch.zeros(*xyz.shape[:-1], 4, 4, dtype=xyz.dtype, device=xyz.device)
    eye[..., 3, 3] = 1
    eye[..., :3, :3] = rot
    eye[..., :3, 3] = xyz
    return eye


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    T = _as_tensor(T)
    rot = T[..., :3, :3]
    t = T[..., :3, 3]
    rot_t = rot.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -(rot_t @ t.unsqueeze(-1)).squeeze(-1)
    out[..., 3, 3] = 1
    return out


def relative_to_first(T: torch.Tensor) -> torch.Tensor:
    """``ΔT_t = T_0^{-1} T_t`` per EE stream. ``T`` is [F, N, 4, 4] or [F, 4, 4]."""
    T = _as_tensor(T)
    squeezed = False
    if T.ndim == 3:
        T = T.unsqueeze(1)
        squeezed = True
    if T.ndim != 4 or T.shape[-2:] != (4, 4):
        raise ValueError(f"poses must be [F,N,4,4], got {tuple(T.shape)}")
    t0_inv = invert_se3(T[0])
    rel = t0_inv.unsqueeze(0) @ T
    return rel[:, 0] if squeezed else rel


def scale_translation(T: torch.Tensor, scale: float = TRAJ_TRANSLATION_SCALE) -> torch.Tensor:
    T = _as_tensor(T).clone()
    denom = float(scale) if float(scale) > 0 else 1.0
    T[..., :3, 3] = T[..., :3, 3] / denom
    return T


def resample_time(values: torch.Tensor, n_out: int) -> torch.Tensor:
    """Nearest-neighbor resample along the first (time) axis."""
    values = _as_tensor(values)
    n = int(values.shape[0])
    target = int(n_out)
    if n == target:
        return values
    if n <= 1:
        return values[:1].expand(target, *values.shape[1:]).contiguous()
    idx = torch.linspace(0, n - 1, target, device=values.device).round().to(torch.long)
    return values.index_select(0, idx)


def resample_to_latent(values: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Index-select along time onto H3 video latent frames."""
    return resample_time(values, video_latent_t(num_frames))


def flatten_se3(T: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` → ``[..., 12]`` (row-major R, then t)."""
    T = _as_tensor(T)
    rot = T[..., :3, :3].reshape(*T.shape[:-2], 9)
    t = T[..., :3, 3]
    return torch.cat([rot, t], dim=-1)


def traj_feature_dim(velocity: bool = False) -> int:
    return TRAJ_FEAT_DIM_VEL if velocity else TRAJ_FEAT_DIM


def poses_to_features(
    poses: torch.Tensor,
    gripper: torch.Tensor | None = None,
    *,
    num_frames: int,
    scale: float = TRAJ_TRANSLATION_SCALE,
    velocity: bool = False,
) -> torch.Tensor:
    """Camera-frame EE poses [F, 2, 4, 4] → latent features [lt, 26] or [lt, 34]."""
    poses = _as_tensor(poses)
    if poses.ndim == 3:
        poses = poses.unsqueeze(1)
    if poses.shape[1] == 1:
        poses = poses.repeat(1, N_EE, 1, 1)
    if poses.shape[1] != N_EE:
        raise ValueError(f"expected {N_EE} EE streams, got {poses.shape[1]}")
    rel = scale_translation(relative_to_first(poses), scale)
    rel = resample_to_latent(rel, num_frames)
    feat = flatten_se3(rel).reshape(rel.shape[0], N_EE * SE3_FEAT)
    if gripper is None:
        grip = torch.zeros(poses.shape[0], N_EE, dtype=feat.dtype, device=feat.device)
    else:
        grip = _as_tensor(gripper, dtype=feat.dtype)
        if grip.ndim == 1:
            grip = grip.unsqueeze(-1).expand(-1, N_EE)
        if grip.shape[-1] == 1:
            grip = grip.expand(-1, N_EE)
    grip = resample_to_latent(grip.to(device=feat.device, dtype=feat.dtype), num_frames)
    pose_feat = torch.cat([feat, grip], dim=-1)
    if not velocity:
        return pose_feat
    xyz = rel[..., :3, 3]
    vel_xyz = torch.zeros_like(xyz)
    vel_xyz[1:] = xyz[1:] - xyz[:-1]
    vel_g = torch.zeros_like(grip)
    vel_g[1:] = grip[1:] - grip[:-1]
    extra = torch.cat([vel_xyz.reshape(xyz.shape[0], N_EE * 3), vel_g], dim=-1)
    return torch.cat([pose_feat, extra], dim=-1)


def camera_ee_image_uv(
    poses: torch.Tensor,
    *,
    height: int,
    width: int,
    fx: float | None = None,
    fy: float | None = None,
) -> torch.Tensor:
    """Project camera-frame EE translations to image uv in ``[0, 1]``.

    ``poses`` is ``[F, 2, 4, 4]``. Optical axis is +Z, X right, Y down.
    Intrinsics default to a 600 px focal length at 640x480, scaled to canvas.
    """
    poses = _as_tensor(poses)
    if poses.ndim == 3:
        poses = poses.unsqueeze(1)
    xyz = poses[..., :3, 3]
    x, y, z = xyz.unbind(-1)
    z = z.clamp(min=5e-2)
    width = max(int(width), 1)
    height = max(int(height), 1)
    if fx is None:
        fx = 600.0 * (width / 640.0)
    if fy is None:
        fy = 600.0 * (height / 480.0)
    u = (float(fx) * x / z + 0.5 * width) / width
    v = (float(fy) * y / z + 0.5 * height) / height
    return torch.stack([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)], dim=-1)


def latent_spatial_gate(
    uv: torch.Tensor,
    ph: int,
    pw: int,
    *,
    sigma: float = 4.0,
) -> torch.Tensor:
    """Soft spatial mask ``[T, ph*pw]`` peaked at each EE's latent cell.

    ``uv`` is ``[T, 2, 2]`` in ``[0, 1]``. Max over the two arms, then
    normalized so the mean is 1 (does not shrink overall residual scale).
    """
    uv = _as_tensor(uv)
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv must be [T,N,2], got {tuple(uv.shape)}")
    ph = max(int(ph), 1)
    pw = max(int(pw), 1)
    ys = torch.linspace(0.0, float(ph - 1), ph, device=uv.device, dtype=uv.dtype)
    xs = torch.linspace(0.0, float(pw - 1), pw, device=uv.device, dtype=uv.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).view(1, 1, ph * pw, 2)
    loc = torch.stack([uv[..., 0] * (pw - 1), uv[..., 1] * (ph - 1)], dim=-1).unsqueeze(2)
    dist2 = (grid - loc).pow(2).sum(dim=-1)
    sig = max(float(sigma), 1e-3)
    heat = torch.exp(-0.5 * dist2 / (sig * sig)).max(dim=1).values
    mean = heat.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    return (heat / mean).contiguous()


def ee_heat_map(
    uv: torch.Tensor,
    h: int,
    w: int,
    *,
    sigma: float = 4.0,
) -> torch.Tensor:
    """Unnormalized EE heat ``[1, 1, T, H, W]`` in ``[0, 1]``.

    Unlike ``latent_spatial_gate`` this is not mean-normalized, so it can
    zero the extra motion weight on background cells.
    """
    uv = _as_tensor(uv)
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv must be [T,N,2], got {tuple(uv.shape)}")
    h = max(int(h), 1)
    w = max(int(w), 1)
    ys = torch.linspace(0.0, float(h - 1), h, device=uv.device, dtype=uv.dtype)
    xs = torch.linspace(0.0, float(w - 1), w, device=uv.device, dtype=uv.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).view(1, 1, h * w, 2)
    loc = torch.stack([uv[..., 0] * (w - 1), uv[..., 1] * (h - 1)], dim=-1).unsqueeze(2)
    dist2 = (grid - loc).pow(2).sum(dim=-1)
    sig = max(float(sigma), 1e-3)
    heat = torch.exp(-0.5 * dist2 / (sig * sig)).max(dim=1).values
    return heat.view(1, 1, uv.shape[0], h, w).contiguous()


def ee_heat_from_batch(
    batch: dict,
    x0: torch.Tensor,
    num_frames: int,
    *,
    height: int,
    width: int,
    sigma: float = 4.0,
) -> torch.Tensor | None:
    """EE heat aligned to video latents ``x0`` ([B,C,T,H,W] or [C,T,H,W])."""
    poses = batch.get("traj_poses")
    if poses is None:
        return None
    video = x0 if x0.ndim == 5 else x0.unsqueeze(0)
    _, _, t, h, w = (int(x) for x in video.shape)
    uv = resample_to_latent(camera_ee_image_uv(poses, height=height, width=width), num_frames)
    heat = ee_heat_map(uv, h, w, sigma=sigma)
    if heat.shape[2] != t or heat.shape[3] != h or heat.shape[4] != w:
        return None
    return heat.to(device=video.device, dtype=video.dtype)


def identity_poses(num_frames: int, n_ee: int = N_EE, *, device=None, dtype=torch.float32) -> torch.Tensor:
    eye = torch.eye(4, device=device, dtype=dtype)
    return eye.view(1, 1, 4, 4).expand(int(num_frames), n_ee, 4, 4).contiguous()


def pack_frame_count_at_most(num_frames: int) -> int:
    """Largest ``17k+5`` that fits in ``num_frames``.

    EEF-10s clips are 270–300 frames at 30 fps. This crops the tail so the
    VAE pack is legal. It does not resample the clip onto 243 frames.
    """
    n = int(num_frames)
    if n < 22:
        raise ValueError(f"need at least 22 frames to pack, got {n}")
    k = (n - 5) // 17
    packed = k * 17 + 5
    if packed > n or packed % 17 != 5:
        raise ValueError(f"pack frame count failed for {n}")
    return int(packed)


def eef6_to_poses(eef: torch.Tensor) -> torch.Tensor:
    """Dual-wrist xyz ``[T, 6]`` → identity-rotation poses ``[T, 2, 4, 4]``.

    Columns are left wrist xyz then right wrist xyz. No gripper, no quaternion.
    """
    xyz = _as_tensor(eef)
    if xyz.ndim != 2 or int(xyz.shape[-1]) != 6:
        raise ValueError(f"eef must be [T, 6], got {tuple(xyz.shape)}")
    poses = identity_poses(int(xyz.shape[0]), device=xyz.device, dtype=xyz.dtype)
    poses = poses.clone()
    poses[:, 0, :3, 3] = xyz[:, 0:3]
    poses[:, 1, :3, 3] = xyz[:, 3:6]
    return poses


def unify_dual_wrist_eef(eef: torch.Tensor) -> torch.Tensor:
    """Map e4 wrist and xmi gripper xyz into one body frame.

    Origin is the first-frame midpoint of the two wrists. +y points from the
    right wrist toward the left wrist in the horizontal plane, +z is up, +x
    is their cross product. Absolute base-frame offsets cancel. A clip whose
    wrists are stacked in xy is left unrotated.
    """
    xyz = _as_tensor(eef)
    if xyz.ndim != 2 or int(xyz.shape[-1]) != 6:
        raise ValueError(f"eef must be [T, 6], got {tuple(xyz.shape)}")
    left, right = xyz[:, :3], xyz[:, 3:]
    origin = 0.5 * (left[:1] + right[:1])
    lateral = (left[0] - right[0]).clone()
    lateral[2] = 0
    up = torch.zeros(3, dtype=xyz.dtype, device=xyz.device)
    up[2] = 1
    span = float(lateral.norm())
    if span < 1e-3:
        rot = torch.eye(3, dtype=xyz.dtype, device=xyz.device)
    else:
        y_axis = lateral / span
        x_axis = torch.cross(y_axis, up, dim=0)
        x_axis = x_axis / x_axis.norm().clamp_min(1e-8)
        y_axis = torch.cross(up, x_axis, dim=0)
        rot = torch.stack([x_axis, y_axis, up], dim=1)
    left_b = (left - origin) @ rot
    right_b = (right - origin) @ rot
    return torch.cat([left_b, right_b], dim=-1)


def load_eef10s_poses(row: dict) -> dict[str, torch.Tensor | int | str]:
    """Load one EEF-10s row. Clip time starts at frame 0; ``t0`` is episode time."""
    path = row.get("eef_path")
    if not path:
        raise ValueError("eef10s row missing eef_path")
    blob = np.load(path)
    eef = torch.as_tensor(np.asarray(blob["eef"])).float()
    length = int(row["length"])
    if tuple(eef.shape) != (length, 6):
        raise ValueError(f"{path} eef {tuple(eef.shape)} != ({length}, 6)")
    fps = float(row.get("fps") or 0)
    if abs(fps - 30.0) > 1e-3:
        raise ValueError(f"{path} fps {fps} is not 30")
    frames = pack_frame_count_at_most(length)
    unified = unify_dual_wrist_eef(eef[:frames])
    poses = eef6_to_poses(unified)
    caption = str(row.get("caption") or "")
    if "integrated_multimodal_description:" not in caption or "<Picture 1>" not in caption:
        raise ValueError(f"{path} caption is not an H3 scene caption")
    return {
        "traj_poses": poses,
        "num_frames": frames,
        "source_frames": length,
        "caption": caption,
        "eef_src": str(row.get("eef_src") or ""),
        "family": str(row.get("family") or ""),
    }


def eef10s_poses_at(row: dict, frame_idxs) -> torch.Tensor:
    """Unified poses for the same frame indices the video window uses."""
    path = row.get("eef_path")
    if not path:
        raise ValueError("eef10s row missing eef_path")
    eef = torch.as_tensor(np.asarray(np.load(path)["eef"])).float()
    idxs = torch.as_tensor(frame_idxs, dtype=torch.long).view(-1)
    if int(idxs.numel()) < 1:
        raise ValueError("empty frame index")
    if int(idxs.min()) < 0 or int(idxs.max()) >= int(eef.shape[0]):
        raise ValueError(f"frame index outside eef {tuple(eef.shape)} for {path}")
    return eef6_to_poses(unify_dual_wrist_eef(eef.index_select(0, idxs)))


def make_synthetic_traj(
    num_frames: int,
    *,
    n_ee: int = N_EE,
    seed: int = 0,
    device=None,
    dtype=torch.float32,
) -> dict[str, torch.Tensor]:
    """Two EE camera-frame paths with a short reach. First frame is identity."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    t = torch.linspace(0, 1, int(num_frames))
    poses = identity_poses(num_frames, n_ee, dtype=dtype)
    # Right arm reaches +x/+z; left mirrors. Rotation is a small yaw.
    yaw = 0.25 * t
    c, s = torch.cos(yaw), torch.sin(yaw)
    rot = torch.zeros(num_frames, 3, 3, dtype=dtype)
    rot[:, 0, 0] = c
    rot[:, 0, 2] = s
    rot[:, 1, 1] = 1
    rot[:, 2, 0] = -s
    rot[:, 2, 2] = c
    reach = 0.18 * t
    for i in range(n_ee):
        sign = 1.0 if i == 1 else -1.0
        poses[:, i, :3, :3] = rot
        poses[:, i, 0, 3] = sign * reach
        poses[:, i, 2, 3] = 0.12 * t
    jitter = 0.002 * torch.randn(num_frames, n_ee, 3, generator=g)
    poses[:, :, :3, 3] = poses[:, :, :3, 3] + jitter.to(dtype=dtype)
    grip = torch.stack([0.2 + 0.6 * t, 0.8 - 0.5 * t], dim=-1).to(dtype)
    if n_ee != 2:
        grip = grip[:, :n_ee]
    if device is not None:
        poses = poses.to(device)
        grip = grip.to(device)
    return {"traj_poses": poses, "traj_gripper": grip}


def eef_to_camera_poses(
    end_xyz: torch.Tensor,
    end_quat_xyzw: torch.Tensor,
    cam_xyz: torch.Tensor,
    cam_quat_xyzw: torch.Tensor,
) -> torch.Tensor:
    """Project flange poses into the camera frame: ``T_cam^{-1} T_ee``."""
    T_ee = se3_from_quat_xyz(end_quat_xyzw, end_xyz)
    T_cam = se3_from_quat_xyz(cam_quat_xyzw, cam_xyz)
    while T_cam.ndim < T_ee.ndim:
        T_cam = T_cam.unsqueeze(-3)
    return invert_se3(T_cam) @ T_ee


def clip_frame_indices(rec: dict, num_frames: int, window_align: str = "mid") -> np.ndarray:
    """Same mid/start window as ``prepare_h3_cache`` / probe decode."""
    s = int(rec.get("start_frame") or 0)
    end = rec.get("end_frame")
    e = max(int(end), s + 1) if end is not None else s + int(rec.get("length") or num_frames)
    span = e - s
    n = int(num_frames)
    if span >= n:
        extra = span - n
        if window_align == "start":
            off = 0
        else:
            off = extra // 2
        return np.arange(s + off, s + off + n, dtype=np.int64)
    return np.linspace(s, e - 1, n, dtype=np.int64)


def _extract_rt(item) -> tuple[np.ndarray, np.ndarray]:
    if item is None:
        raise ValueError("empty extrinsic")
    if isinstance(item, dict):
        if "rotation_matrix" in item:
            r = np.asarray(item["rotation_matrix"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(item.get("translation_vector") or item.get("translation"), dtype=np.float32).reshape(3)
            return r, t
        inner = item.get("extrinsic") or item.get("extrinsic_params")
        if inner is not None:
            return _extract_rt(inner)
        if "matrix" in item:
            item = item["matrix"]
    arr = np.asarray(item, dtype=np.float32)
    if arr.shape == (4, 4):
        return arr[:3, :3], arr[:3, 3]
    if arr.shape == (3, 4):
        return arr[:, :3], arr[:, 3]
    raise ValueError(f"unrecognized extrinsic {getattr(arr, 'shape', type(item))}")


def load_head_extrinsic(cam_dir: str | Path, n_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Load head ``(R, t)`` as camera-pose-in-world. Official AgiBot formula:

    ``p_cam = R.T @ (p_world - t)``
    """
    cam_dir = Path(cam_dir)
    names = (
        "head_extrinsic_params_aligned.json",
        "head_color_extrinsic_params_aligned.json",
        "head_extrinsic_params.json",
        "head_color_extrinsic_params.json",
        "head_center_fisheye_extrinsic_params.json",
    )
    path = next((cam_dir / n for n in names if (cam_dir / n).is_file()), None)
    if path is None:
        hits = sorted(cam_dir.rglob("*head*extrinsic*.json"))
        path = hits[0] if hits else None
    if path is None:
        raise FileNotFoundError(f"no head extrinsic under {cam_dir}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        frames = obj
    elif isinstance(obj, dict):
        frames = obj.get("data") or obj.get("frames") or obj.get("extrinsics") or obj
    else:
        frames = obj
    if isinstance(frames, dict) and ("rotation_matrix" in frames or "extrinsic" in frames or "matrix" in frames):
        r, t = _extract_rt(frames)
        r = np.broadcast_to(r[None], (n_frames, 3, 3)).copy()
        t = np.broadcast_to(t[None], (n_frames, 3)).copy()
    elif isinstance(frames, list):
        rs, ts = zip(*(_extract_rt(x) for x in frames))
        r = np.stack(rs, axis=0)
        t = np.stack(ts, axis=0)
        if r.shape[0] == 1:
            r = np.broadcast_to(r, (n_frames, 3, 3)).copy()
            t = np.broadcast_to(t, (n_frames, 3)).copy()
    else:
        r, t = _extract_rt(frames)
        r = np.broadcast_to(r[None], (n_frames, 3, 3)).copy()
        t = np.broadcast_to(t[None], (n_frames, 3)).copy()
    if r.shape[0] != n_frames:
        idx = np.clip(np.round(np.linspace(0, r.shape[0] - 1, n_frames)).astype(np.int64), 0, r.shape[0] - 1)
        r = r[idx]
        t = t[idx]
    return torch.from_numpy(np.ascontiguousarray(r)), torch.from_numpy(np.ascontiguousarray(t))


def _as_gripper(raw: np.ndarray) -> torch.Tensor:
    g = np.asarray(raw, dtype=np.float32)
    if g.ndim == 1:
        g = np.stack([g, g], axis=-1)
    g = g[..., :2]
    if float(np.nanmax(g)) > 1.5:
        g = np.clip(g / 120.0, 0.0, 1.0)
    return torch.from_numpy(np.clip(g, 0.0, 1.0))


def _resolve_camera_dir(root: Path, task_id: int, episode_id: int) -> Path:
    base = Path(root) / "parameters" / str(task_id) / str(episode_id)
    for cand in (base / "camera", base / "parameters" / "camera"):
        if cand.is_dir():
            return cand
    hits = sorted(base.rglob("head*extrinsic*.json")) if base.is_dir() else []
    if hits:
        return hits[0].parent
    return base / "camera"


def load_agibot_episode(
    agibot_root: str | Path,
    task_id: int,
    episode_id: int,
    *,
    allow_missing_camera: bool = False,
) -> dict[str, torch.Tensor]:
    """Read proprio + head extrinsic for one episode (full length, not yet windowed)."""
    root = Path(agibot_root)
    h5 = root / "proprio_stats" / str(task_id) / str(episode_id) / "proprio_stats.h5"
    cam = _resolve_camera_dir(root, task_id, episode_id)
    if not h5.is_file():
        raise FileNotFoundError(h5)
    import h5py

    with h5py.File(h5, "r") as f:
        xyz = np.asarray(f["state/end/position"], dtype=np.float32)
        quat = np.asarray(f["state/end/orientation"], dtype=np.float32)
        if "action/effector/position" in f:
            grip = np.asarray(f["action/effector/position"], dtype=np.float32)
        else:
            grip = np.asarray(f["state/effector/position"], dtype=np.float32)
    n = int(xyz.shape[0])
    convention = "camera_ee"
    try:
        r, t = load_head_extrinsic(cam, n)
        T_cam = torch.eye(4).view(1, 4, 4).repeat(n, 1, 1)
        T_cam[:, :3, :3] = r
        T_cam[:, :3, 3] = t
    except FileNotFoundError:
        if not allow_missing_camera:
            raise
        # Relative-to-first is identical in any *static* camera. Walking scenes
        # need aligned extrinsics; those overwrite the sidecar in a second pass.
        convention = "world_as_camera"
        T_cam = torch.eye(4).view(1, 4, 4).expand(n, 4, 4)
    T_ee = se3_from_quat_xyz(torch.from_numpy(quat), torch.from_numpy(xyz))
    poses = invert_se3(T_cam.unsqueeze(1)) @ T_ee
    return {
        "traj_poses": poses.float(),
        "traj_gripper": _as_gripper(grip),
        "n_frames": torch.tensor(n),
        "convention": convention,
    }


def window_episode_traj(full: dict[str, torch.Tensor], rec: dict, num_frames: int, window_align: str = "mid") -> dict[str, torch.Tensor]:
    idxs = clip_frame_indices(rec, num_frames, window_align=window_align)
    n = int(full["traj_poses"].shape[0])
    idxs = np.clip(idxs, 0, n - 1)
    poses = full["traj_poses"][torch.from_numpy(idxs.copy())]
    grip = full["traj_gripper"]
    if grip.shape[0] != n:
        gidx = np.clip(np.round(np.linspace(0, grip.shape[0] - 1, n)).astype(np.int64), 0, grip.shape[0] - 1)
        grip = grip[torch.from_numpy(gidx)]
    grip = grip[torch.from_numpy(idxs.copy())]
    return {"traj_poses": poses.contiguous(), "traj_gripper": grip.contiguous()}


def traj_sidecar_path(cache_dir: str | Path, rec: dict, num_frames: int) -> Path:
    from echo_rw.h3_cache import cache_name

    return Path(cache_dir) / "traj" / cache_name(rec, num_frames).replace(".pt", "_traj.pt")


def save_traj_sidecar(path: str | Path, item: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "traj_poses": torch.as_tensor(item["traj_poses"]).float(),
            "traj_gripper": torch.as_tensor(item["traj_gripper"]).float(),
            "convention": item.get("convention") or "camera_ee",
        },
        path,
    )
    return path


def load_traj_sidecar(path: str | Path) -> dict[str, torch.Tensor] | None:
    path = Path(path)
    if not path.is_file():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "traj_poses": torch.as_tensor(blob["traj_poses"]).float(),
        "traj_gripper": torch.as_tensor(blob["traj_gripper"]).float(),
    }


def rot_from_rot6d(r6: torch.Tensor) -> torch.Tensor:
    """First two rotation-matrix columns ``[..., 6]`` → ``[..., 3, 3]`` (Gram-Schmidt)."""
    r6 = _as_tensor(r6)
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=1e-8)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


EEF_V2_GRIP_MASKED = 0.5


def eef_v2_to_traj(eef: dict) -> dict[str, Any]:
    """robot10s v2 ``eef_v2`` → first-frame-relative ``traj_poses [T,2,4,4]``.

    ``pos``/``rot6d`` sit in a per-source robot frame (``agibot_base``,
    ``galaxea_torso``, ``robocoin_sim``). The wash drops windows where the
    head/torso/chassis moves, so that frame is fixed relative to the head
    camera. Per docs/robot_head10s_unified.md 3.4 the condition is relative:
    translation ``p_t - p_0`` in that frame and rotation ``R_0^T R_t``.
    Row 0 is identity, so ``poses_to_features`` (``T_0^{-1} T_t``) leaves it as is.

    An arm needs both ``mask_pos`` and ``mask_rot``; otherwise it is parked at
    identity. ``traj_valid`` is False when no arm qualifies (teleop has no FK
    yet, xmi has no rotation); training then zeroes the action embedding.
    ``grip`` is kept absolute (1 = open, 0 = closed); masked grippers are 0.5.
    """
    pos = _as_tensor(eef["pos"])
    rot6d = _as_tensor(eef["rot6d"])
    grip = _as_tensor(eef["grip"])
    frames = int(pos.shape[0])
    mask_pos = torch.as_tensor(eef.get("mask_pos"), dtype=torch.bool).reshape(-1)
    mask_rot = torch.as_tensor(eef.get("mask_rot"), dtype=torch.bool).reshape(-1)
    mask_grip = torch.as_tensor(eef.get("mask_grip"), dtype=torch.bool).reshape(-1)
    arm_ok = mask_pos & mask_rot

    poses = identity_poses(frames).clone()
    for arm in range(N_EE):
        if not bool(arm_ok[arm]):
            continue
        rot = rot_from_rot6d(rot6d[:, arm])
        poses[:, arm, :3, :3] = rot[0].transpose(-1, -2).unsqueeze(0) @ rot
        poses[:, arm, :3, 3] = pos[:, arm] - pos[0, arm]
    gripper = torch.where(
        mask_grip.view(1, N_EE),
        grip.float().clamp(0.0, 1.0),
        torch.full_like(grip.float(), EEF_V2_GRIP_MASKED),
    )
    return {
        "traj_poses": poses,
        "traj_gripper": gripper,
        "traj_valid": bool(arm_ok.any()),
        "convention": "eef_v2_rel",
    }


def _waypoint_to_pose(wp: dict, key: str) -> torch.Tensor:
    arm = wp.get(key) or {}
    xyz = arm.get("xyz") or arm.get("position") or [0.0, 0.0, 0.0]
    quat = arm.get("quat_xyzw") or arm.get("orientation") or [0.0, 0.0, 0.0, 1.0]
    return se3_from_quat_xyz(torch.as_tensor(quat, dtype=torch.float32), torch.as_tensor(xyz, dtype=torch.float32))


def apply_traj_variant(traj, num_frames: int, variant: str = "gt"):
    """GT / reverse / identity / null + hard negatives for content-specificity CF.

    Soft negatives: ``reverse`` (time flip), ``identity`` (parked at origin).
    Hard negatives (v5): ``hold`` (repeat t0 pose), ``shift`` (temporal roll),
    ``permute`` (swap left/right EE), ``noise`` (xyz jitter). ``null`` sets
    ``action_drop=True`` (control off).
    """
    name = str(variant or "gt").lower()
    if name in {"gt", "none", ""}:
        return traj
    parsed = parse_ood_traj(traj, int(num_frames))
    poses = parsed["traj_poses"]
    grip = parsed["traj_gripper"]
    if name in {"reverse", "rev", "time_reverse"}:
        return {
            "convention": "camera_ee",
            "traj_poses": poses.flip(0).contiguous(),
            "traj_gripper": grip.flip(0).contiguous(),
        }
    if name in {"identity", "zero", "id"}:
        n = int(num_frames)
        return {
            "convention": "camera_ee",
            "traj_poses": identity_poses(n),
            "traj_gripper": torch.zeros(n, 2, dtype=torch.float32),
        }
    if name in {"null", "drop", "uncond", "cfg_uncond"}:
        n = int(num_frames)
        return {
            "convention": "camera_ee",
            "traj_poses": identity_poses(n),
            "traj_gripper": torch.zeros(n, 2, dtype=torch.float32),
            "action_drop": True,
        }
    if name in {"hold", "park", "freeze"}:
        # Stay at the clip's own t0 pose (harder than origin identity).
        return {
            "convention": "camera_ee",
            "traj_poses": poses[:1].expand_as(poses).contiguous().clone(),
            "traj_gripper": grip[:1].expand_as(grip).contiguous().clone(),
        }
    if name in {"shift", "time_shift", "roll"}:
        n = int(poses.shape[0])
        off = max(1, n // 4)
        return {
            "convention": "camera_ee",
            "traj_poses": torch.roll(poses, shifts=off, dims=0).contiguous(),
            "traj_gripper": torch.roll(grip, shifts=off, dims=0).contiguous(),
        }
    if name in {"permute", "swap_arms", "joint_permute", "lr_swap"}:
        if int(poses.shape[1]) < 2:
            raise ValueError("permute variant needs ≥2 EE")
        return {
            "convention": "camera_ee",
            "traj_poses": poses[:, [1, 0]].contiguous(),
            "traj_gripper": grip[:, [1, 0]].contiguous(),
        }
    if name in {"noise", "gaussian", "jitter"}:
        # Jitter translations only; keep rotations. Deterministic-ish via pose mean.
        out = poses.clone()
        # SE3 translation sits in [:3, 3]
        scale = float(out[:, :, :3, 3].std().clamp_min(1e-3))
        # Use a fixed generator from pose checksum so CF is reproducible.
        seed = int(out.view(-1)[:8].sum().abs().item() * 1e4) % (2**31 - 1)
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        noise = torch.randn(out.shape[0], out.shape[1], 3, generator=g) * (0.5 * scale)
        out[:, :, :3, 3] = out[:, :, :3, 3] + noise.to(dtype=out.dtype)
        return {
            "convention": "camera_ee",
            "traj_poses": out.contiguous(),
            "traj_gripper": grip.clone(),
        }
    raise ValueError(f"unknown traj variant {variant!r}")


def parse_ood_traj(payload, num_frames: int) -> dict[str, torch.Tensor]:
    """Accept the formats OOD inference should send.

    Preferred (same as training sidecar)::

        {"convention": "camera_ee", "traj_poses": [T,2,4,4], "traj_gripper": [T,2]}

    Waypoints in the head camera frame (meters, xyzw)::

        {"convention": "camera_ee", "waypoints": [
            {"t": 0, "left": {"xyz": [..], "quat_xyzw": [..], "grip": 0.2},
                     "right": {"xyz": [..], "quat_xyzw": [..], "grip": 0.8}},
            ...
        ]}

    Raw AgiBot EEF + camera pose in the shared world (official formula)::

        {"convention": "agibot_world",
         "end_xyz": [T,2,3], "end_quat_xyzw": [T,2,4],
         "cam_R": [T,3,3] or [3,3], "cam_t": [T,3] or [3],
         "gripper": [T,2]}
    """
    if payload is None:
        raise ValueError("traj payload is None")
    if isinstance(payload, (str, Path)):
        path = Path(payload)
        if path.suffix in {".pt", ".pth"}:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        elif path.suffix == ".npz":
            z = np.load(path, allow_pickle=True)
            payload = {k: z[k] for k in z.files}
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"traj payload must be dict/path, got {type(payload)}")
    conv = str(payload.get("convention") or "camera_ee")
    if payload.get("traj_poses") is not None:
        poses = torch.as_tensor(payload["traj_poses"]).float()
        grip = payload.get("traj_gripper")
        if grip is None:
            grip = torch.zeros(poses.shape[0], 2)
        else:
            grip = torch.as_tensor(grip).float()
        if poses.shape[0] != int(num_frames):
            poses = resample_time(poses, num_frames)
            grip = resample_time(grip, num_frames)
        return {"traj_poses": poses, "traj_gripper": grip}
    if payload.get("waypoints"):
        wps = list(payload["waypoints"])
        if not wps:
            raise ValueError("empty waypoints")
        ts = [float(w.get("t", i / max(len(wps) - 1, 1))) for i, w in enumerate(wps)]
        t0, t1 = min(ts), max(ts)
        grid = torch.linspace(t0, t1 if t1 > t0 else t0 + 1.0, int(num_frames))
        poses = torch.stack([torch.stack([_waypoint_to_pose(w, "left"), _waypoint_to_pose(w, "right")], dim=0) for w in wps], dim=0)
        grip = torch.tensor(
            [[float((w.get("left") or {}).get("grip") or 0.0), float((w.get("right") or {}).get("grip") or 0.0)] for w in wps],
            dtype=torch.float32,
        )
        src = torch.tensor(ts, dtype=torch.float32)
        idx = torch.bucketize(grid, src).clamp(max=len(wps) - 1)
        # nearest waypoint is enough for OOD sketches; dense files should send traj_poses
        return {"traj_poses": poses[idx], "traj_gripper": grip[idx]}
    if conv in {"agibot_world", "agibot"} or payload.get("end_xyz") is not None:
        xyz = torch.as_tensor(payload["end_xyz"]).float()
        quat = torch.as_tensor(payload["end_quat_xyzw"]).float()
        r = torch.as_tensor(payload["cam_R"]).float()
        t = torch.as_tensor(payload["cam_t"]).float()
        if r.ndim == 2:
            r = r.unsqueeze(0).expand(xyz.shape[0], 3, 3)
            t = t.unsqueeze(0).expand(xyz.shape[0], 3)
        T_cam = torch.eye(4).view(1, 4, 4).repeat(xyz.shape[0], 1, 1)
        T_cam[:, :3, :3] = r
        T_cam[:, :3, 3] = t
        T_ee = se3_from_quat_xyz(quat, xyz)
        poses = invert_se3(T_cam.unsqueeze(1)) @ T_ee
        grip = payload.get("gripper") or payload.get("traj_gripper")
        if grip is None:
            grip = torch.zeros(xyz.shape[0], 2)
        else:
            grip = _as_gripper(np.asarray(grip))
        if poses.shape[0] != int(num_frames):
            poses = resample_time(poses, num_frames)
            grip = resample_time(grip, num_frames)
        return {"traj_poses": poses.float(), "traj_gripper": torch.as_tensor(grip).float()}
    raise ValueError(
        "OOD traj needs traj_poses[T,2,4,4] or waypoints[] or "
        "agibot_world {end_xyz,end_quat_xyzw,cam_R,cam_t}"
    )
