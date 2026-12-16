"""Stage-B / F7: dense EEF control maps + Teleop-style early patch fusion.

DiffSynth stays read-only: we wrap ``DiT._embed`` and add a zero-init linear on
video token rows. Control maps are rendered in the patched latent grid so each
video token gets one K-channel vector (heat / depth / grip × 2 arms).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from echo_rw.h3_eef_xa import apply_eef_variant
from echo_rw.h3_traj import rot_from_rot6d

EEF_SPATIAL_INJECT = "eef_spatial"
CTRL_CH = 6  # 2 arms × (heat, z, grip)
HEAT_SIGMA = 1.5
Z_NEAR, Z_FAR = 0.15, 1.8
# Sidecar dir name under the H3 cache root (see spatial_maps_path).
SPATIAL_MAPS_SUBDIR = "eef_spatial_maps"


def spatial_maps_path(cache_path: str | Path) -> Path:
    """``.../foo_f243.pt`` → ``.../eef_spatial_maps/foo_f243.pt``."""
    p = Path(cache_path)
    return p.parent / SPATIAL_MAPS_SUBDIR / f"{p.stem}.pt"


def load_precomputed_maps(cache_path: str | Path | None) -> torch.Tensor | None:
    if not cache_path:
        return None
    path = spatial_maps_path(cache_path)
    if not path.is_file():
        return None
    maps = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(maps, dict):
        maps = maps["maps"]
    return torch.as_tensor(maps).float()


def load_maps_file(path: str | Path | None) -> torch.Tensor | None:
    """Load a raw ``.pt`` control volume (tensor or ``{'maps': ...}``)."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    maps = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(maps, dict):
        maps = maps.get("maps")
    if maps is None:
        return None
    return torch.as_tensor(maps).float()


def resolve_sample_maps(traj: dict | None) -> torch.Tensor | None:
    """Sample-time map lookup: explicit tensor/path, then ``ctrl_cache`` or ``cache``."""
    if not isinstance(traj, dict):
        return None
    if "maps_tensor" in traj:
        maps = traj["maps_tensor"]
        if not torch.is_tensor(maps):
            raise ValueError("Explicit maps_tensor must be a tensor")
        return maps.float()
    maps = load_maps_file(traj.get("maps_path"))
    if maps is not None:
        return maps
    ctrl = traj.get("ctrl_cache") or traj.get("cache")
    return load_precomputed_maps(ctrl)


def _as_tensor(x, dtype=torch.float32) -> torch.Tensor:
    """Always CPU float — control-map render must not mix CUDA batch EEF with CPU calib."""
    if torch.is_tensor(x):
        return x.detach().to(device="cpu", dtype=dtype)
    return torch.as_tensor(x, dtype=dtype)


def _resample_bt(x: torch.Tensor, n: int) -> torch.Tensor:
    """``[T, ...]`` → ``[n, ...]`` by nearest index."""
    t = int(x.shape[0])
    if t == n:
        return x
    idx = torch.linspace(0, t - 1, n, device=x.device).round().long()
    return x.index_select(0, idx)


class HeadCalibIndex:
    """``head_calib/index.jsonl`` + per-clip PnP JSON / AgiBot official params."""

    def __init__(self, index_path: str | Path, clips_dir: str | Path | None = None):
        self.index_path = Path(index_path)
        root = self.index_path.parent
        self.clips_dir = Path(clips_dir) if clips_dir else root / "clips"
        self.by_video: dict[str, dict] = {}
        self.by_stem: dict[str, dict] = {}
        for line in open(self.index_path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            v = str(r.get("video") or "")
            if not v:
                continue
            self.by_video[v] = r
            self.by_stem[Path(v).stem] = r

    def get(self, video: str | None) -> dict | None:
        if not video:
            return None
        rec = self.by_video.get(str(video)) or self.by_stem.get(Path(str(video)).stem)
        return rec

    def is_good(self, video: str | None) -> bool:
        rec = self.get(video)
        return bool(rec and rec.get("quality") == "good")


def _load_pnp_clip(rec: dict, clips_dir: Path) -> dict:
    path = Path(rec["calib"]) if rec.get("calib") else clips_dir / f"{Path(str(rec['video'])).stem}.json"
    if not path.is_file():
        stem = Path(str(rec["video"])).stem
        path = clips_dir / f"{stem}.json"
        if not path.is_file():
            # refined v2/v3 layouts
            for sub in ("clips", "clips_v2", "clips_v3"):
                alt = clips_dir.parent / sub / f"{stem}.json"
                if alt.is_file():
                    path = alt
                    break
    raw = json.loads(path.read_text())
    return {
        "kind": "pnp",
        "R_wc": _as_tensor(raw["R_wc"]),
        "t": _as_tensor(raw["t"]).reshape(3),
        "fx_norm": float(raw["fx_norm"]),
        "fy_norm": float(raw["fy_norm"]),
        "tool": float(raw.get("tool") or 0.0),
        "lag_rows": int(raw.get("lag_rows") or 0),
        "size": tuple(raw.get("size") or (640, 480)),
    }


def _load_official(rec: dict, src_idx: torch.Tensor) -> dict:
    d = Path(rec["params_dir"])
    k = json.loads((d / "head_intrinsic_params.json").read_text())["intrinsic"]
    ext = json.loads((d / "head_extrinsic_params_aligned.json").read_text())
    start = int(rec.get("src_start_frame") or 0)
    frames = (start + src_idx.long()).clamp(0, len(ext) - 1)
    rot = torch.stack(
        [_as_tensor(ext[int(i)]["extrinsic"]["rotation_matrix"]) for i in frames.tolist()]
    )
    tr = torch.stack(
        [_as_tensor(ext[int(i)]["extrinsic"]["translation_vector"]).reshape(3) for i in frames.tolist()]
    )
    return {
        "kind": "official",
        "K": k,
        "R": rot,  # [F,3,3]
        "t": tr,  # [F,3]
        "tool": float(rec.get("tool") or 0.17),
        "size": (640, 480),
    }


def load_calib_for_eef(rec: dict, eef: dict, clips_dir: Path) -> dict | None:
    if not rec or rec.get("quality") != "good":
        return None
    src = str(rec.get("source") or "")
    if src == "agibot_official" and rec.get("params_dir"):
        src_idx = _as_tensor(eef["src_idx"]).long().reshape(-1)
        return _load_official(rec, src_idx)
    if src == "pnp":
        return _load_pnp_clip(rec, clips_dir)
    return None


def project_eef_uvz(
    eef: dict,
    calib: dict,
    *,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """→ ``uv [T,2,2]`` in pixel coords, ``z [T,2]``, ``mask [T,2]``."""
    pos = _as_tensor(eef["pos"])
    r6 = _as_tensor(eef["rot6d"])
    t = int(pos.shape[0])
    rot = rot_from_rot6d(r6)  # [T,2,3,3]
    tool = float(calib["tool"])
    tip = pos + rot[..., :, 2] * tool
    if calib["kind"] == "official":
        # Align official extrinsics (indexed by src frames) onto the T eef rows.
        R, tr = _as_tensor(calib["R"]), _as_tensor(calib["t"])
        if R.shape[0] != t:
            R = _resample_bt(R, t)
            tr = _resample_bt(tr, t)
        pc = torch.einsum("fji,faj->fai", R, tip - tr[:, None, :])
        z = pc[..., 2]
        zc = z.clamp(min=1e-3)
        k = calib["K"]
        sx, sy = width / 640.0, height / 480.0
        u = (float(k["fx"]) * pc[..., 0] / zc + float(k["ppx"])) * sx
        v = (float(k["fy"]) * pc[..., 1] / zc + float(k["ppy"])) * sy
    else:
        R = _as_tensor(calib["R_wc"])
        tr = _as_tensor(calib["t"]).reshape(3)
        pc = torch.einsum("ji,faj->fai", R, tip - tr.view(1, 1, 3))
        z = pc[..., 2]
        zc = z.clamp(min=1e-3)
        u = (float(calib["fx_norm"]) * pc[..., 0] / zc + 0.5) * width
        v = (float(calib["fy_norm"]) * pc[..., 1] / zc + 0.5) * height
    uv = torch.stack([u, v], dim=-1)
    mpos = _as_tensor(eef["mask_pos"]).bool().reshape(2)
    mrot = _as_tensor(eef["mask_rot"]).bool().reshape(2)
    arm_ok = (mpos & mrot).to(uv.dtype).view(1, 2)
    valid = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    mask = valid.to(uv.dtype) * arm_ok
    return uv, z, mask


def render_control_maps(
    eef: dict,
    calib: dict,
    *,
    latent_t: int,
    ph: int,
    pw: int,
    pixel_h: int = 480,
    pixel_w: int = 832,
    sigma: float = HEAT_SIGMA,
) -> torch.Tensor:
    """``[lt, ph, pw, 6]`` float32 control volume in patched latent space."""
    uv, z, mask = project_eef_uvz(eef, calib, width=pixel_w, height=pixel_h)
    grip = _as_tensor(eef["grip"]).clamp(0, 1)
    # Map raw eef timeline → latent frames.
    uv = _resample_bt(uv, latent_t)
    z = _resample_bt(z, latent_t)
    mask = _resample_bt(mask, latent_t)
    grip = _resample_bt(grip, latent_t)
    # Pixel → patched grid (VAE 16× then patch 2× ⇒ /32).
    scale_x = pw / float(pixel_w)
    scale_y = ph / float(pixel_h)
    gx = uv[..., 0] * scale_x
    gy = uv[..., 1] * scale_y
    ys = torch.arange(ph, dtype=torch.float32).view(1, 1, ph, 1)
    xs = torch.arange(pw, dtype=torch.float32).view(1, 1, 1, pw)
    # [lt,2,ph,pw]
    heat = torch.exp(-((xs - gx[..., None, None]) ** 2 + (ys - gy[..., None, None]) ** 2) / (2.0 * sigma**2))
    heat = heat * mask[..., None, None]
    z_n = ((z.clamp(Z_NEAR, Z_FAR) - Z_NEAR) / (Z_FAR - Z_NEAR)).clamp(0, 1)
    depth = heat * z_n[..., None, None]
    gmap = heat * grip[..., None, None]
    # Interleave arms: [lt,ph,pw,6]
    chans = []
    for a in range(2):
        chans.extend([heat[:, a], depth[:, a], gmap[:, a]])
    return torch.stack(chans, dim=-1).contiguous()


def control_map_variant(maps: torch.Tensor, variant: str) -> torch.Tensor | None:
    name = str(variant or "gt").lower()
    if name in {"gt", ""}:
        return maps
    if name in {"null", "drop", "none"}:
        return None
    if name in {"reverse", "rev"}:
        return maps.flip(0).contiguous()
    if name in {"hold", "identity", "id"}:
        return maps[:1].expand_as(maps).contiguous()
    raise ValueError(f"unknown control variant {variant!r}")


def maps_to_token_rows(maps: torch.Tensor) -> torch.Tensor:
    """``[lt,ph,pw,C]`` → ``[lt*ph*pw, C]`` matching video token order (t-major)."""
    lt, ph, pw, c = maps.shape
    return maps.reshape(lt * ph * pw, c)


def resize_control_maps(maps: torch.Tensor, *, latent_t: int, ph: int, pw: int) -> torch.Tensor:
    """Nearest-resample precomputed maps onto the packed video grid."""
    maps = torch.as_tensor(maps).float()
    if maps.ndim != 4:
        raise ValueError(f"maps must be [lt,ph,pw,C], got {tuple(maps.shape)}")
    if (
        int(maps.shape[0]) == int(latent_t)
        and int(maps.shape[1]) == int(ph)
        and int(maps.shape[2]) == int(pw)
    ):
        return maps
    # [1,C,lt,ph,pw] → interpolate time/space, then back.
    x = maps.permute(3, 0, 1, 2).unsqueeze(0).float()
    x = F.interpolate(x, size=(int(latent_t), int(ph), int(pw)), mode="nearest")
    return x.squeeze(0).permute(1, 2, 3, 0).contiguous()


class EefSpatialModule(nn.Module):
    """Zero-init early fusion: ``video_embed += scale · α · proj(align(control_rows))``.

    Matches RynnWorld-Teleop / Teleop-VLN: channel-wise distribution alignment,
    zero-init proj, small learnable gate α, optional residual scale to amplify
    the additive control without raising α alone (α also appears in logs).
    """

    def __init__(
        self,
        hidden: int,
        ctrl_ch: int = CTRL_CH,
        alpha_init: float = 0.1,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.ctrl_ch = int(ctrl_ch)
        self.residual_scale = float(residual_scale)
        self.proj = nn.Linear(self.ctrl_ch, int(hidden), bias=False)
        nn.init.zeros_(self.proj.weight)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        # Running stats for Teleop-style distribution alignment (updated in train).
        self.register_buffer("c_mean", torch.zeros(self.ctrl_ch))
        self.register_buffer("c_var", torch.ones(self.ctrl_ch))
        self.register_buffer("c_count", torch.zeros(()))
        self.fp32_alignment = False  # SFT/legacy stays opt-in; fresh posttrain is v2.

    def enable_fp32_alignment(self, *, reset=False):
        """v2: all running statistics remain fp32 under .to(bf16).

        This changes the old SFT numerical baseline. Fresh post-training resets
        inherited legacy buffers; old post-training checkpoints are rejected.
        """
        self.fp32_alignment = True
        for name in ("c_mean", "c_var", "c_count"):
            self._buffers[name] = self._buffers[name].float()
        if reset:
            self.c_mean.zero_()
            self.c_var.fill_(1)
            self.c_count.zero_()
        return self

    def _apply(self, fn, recurse=True):
        # Save BEFORE fn: converting bf16-rounded values back to fp32 is too late.
        stats = {n: self._buffers[n] for n in ("c_mean", "c_var", "c_count")} if self.fp32_alignment else {}
        result = super()._apply(fn, recurse=recurse)
        for name, value in stats.items():
            self._buffers[name] = value.to(device=self._buffers[name].device, dtype=torch.float32)
        return result

    def align(self, rows: torch.Tensor) -> torch.Tensor:
        if self.training and rows.numel():
            with torch.no_grad():
                m = rows.float().mean(0)
                v = rows.float().var(0, unbiased=False).clamp(min=1e-4)
                n = self.c_count
                self.c_count = n + 1
                w = (1.0 / self.c_count.clamp(min=1.0)).to(m.dtype)
                self.c_mean = (1 - w) * self.c_mean + w * m.to(self.c_mean.dtype)
                self.c_var = (1 - w) * self.c_var + w * v.to(self.c_var.dtype)
        std = self.c_var.clamp(min=1e-4).sqrt().to(device=rows.device, dtype=rows.dtype)
        mean = self.c_mean.to(device=rows.device, dtype=rows.dtype)
        return (rows - mean) / std

    def delta(self, rows: torch.Tensor) -> torch.Tensor:
        # Train embeddings are bf16; keep Linear math in the module weight dtype.
        w = self.proj.weight
        x = rows.to(device=w.device, dtype=w.dtype)
        gain = self.alpha.to(device=w.device, dtype=w.dtype) * float(self.residual_scale)
        return gain * self.proj(self.align(x))


def attach_spatial_embed(dit: nn.Module) -> None:
    if getattr(dit, "_echo_spatial_hooked", False):
        return
    if not hasattr(dit, "_embed"):
        raise RuntimeError("DiT has no _embed; cannot attach spatial early fusion")
    orig = dit._embed

    def _embed_with_spatial(*args, **kwargs):
        embeddings, t_emb = orig(*args, **kwargs)
        payload = getattr(dit, "_echo_spatial", None)
        if payload is None:
            return embeddings, t_emb
        # FL2VA img_pos includes frozen keyframe cond rows; inject only update_mask video rows.
        pos = payload["vpos"].view(-1).to(device=embeddings.device, dtype=torch.long)
        rows = payload["rows"]
        if int(rows.shape[0]) != int(pos.shape[0]):
            raise ValueError(f"spatial rows {rows.shape[0]} != video vpos {pos.shape[0]}")
        mod = payload["module"]
        # Action-drop / CFG-uncond: must NOT run delta→align(0). align(0)=-mean/std
        # is a false control offset. Still touch α/proj (zeros rows, *0) so
        # train_action_only + drop keeps a grad_fn for DeepSpeed backward.
        if payload.get("gain0"):
            if payload.get("diag") is not None:
                payload["diag"].append(0.0)
            w = mod.proj.weight
            x = rows.to(device=w.device, dtype=w.dtype)
            touch = mod.alpha.to(device=w.device, dtype=w.dtype) * mod.proj(x)
            delta = (touch * 0).to(device=embeddings.device, dtype=embeddings.dtype)
            return embeddings.index_add(0, pos, delta), t_emb
        delta = mod.delta(rows).to(device=embeddings.device, dtype=embeddings.dtype)
        embeddings = embeddings.index_add(0, pos, delta)
        if payload.get("diag") is not None:
            with torch.no_grad():
                base = embeddings.index_select(0, pos).float().pow(2).mean().sqrt().clamp(min=1e-6)
                payload["diag"].append(float(delta.float().pow(2).mean().sqrt() / base))
        return embeddings, t_emb

    dit._embed = _embed_with_spatial
    dit._echo_spatial_hooked = True
    dit._echo_spatial = None
    dit._echo_action_hooked = True


def bind_spatial(
    dit: nn.Module,
    module: EefSpatialModule,
    packed: dict,
    maps: torch.Tensor | None,
    *,
    ref_maps: list[torch.Tensor] | None = None,
    keep_graph: bool = False,
    diag: bool = False,
) -> None:
    """Bind control rows for the next DiT forward.

    With ``ref_maps`` (hold / transplant): use ``maps - mean(refs)`` so
    trajectory-independent residual cancels (same spirit as differential XA).
    """
    from echo_rw.h3_action import video_token_positions

    lt = int(packed["latent_t"])
    ph = int(packed["latent_h_patched"])
    pw = int(packed["latent_w_patched"])
    vpos = video_token_positions(packed).to(torch.long)
    expect = lt * ph * pw
    if int(vpos.numel()) != expect:
        raise ValueError(f"video vpos {int(vpos.numel())} != latent_t*P {lt}*{ph * pw}")

    if maps is None:
        if keep_graph:
            maps = torch.zeros(lt, ph, pw, module.ctrl_ch)
            rows = maps_to_token_rows(maps)
            dit._echo_spatial = {
                "module": module,
                "rows": rows,
                "vpos": vpos,
                "diag": [] if diag else None,
                "gain0": True,
            }
            return
        dit._echo_spatial = None
        return
    maps = resize_control_maps(maps, latent_t=lt, ph=ph, pw=pw)
    rows = maps_to_token_rows(maps)
    if ref_maps:
        refs = [resize_control_maps(r, latent_t=lt, ph=ph, pw=pw) for r in ref_maps]
        rows = rows - torch.stack([maps_to_token_rows(r) for r in refs]).mean(0)
    dit._echo_spatial = {
        "module": module,
        "rows": rows,
        "vpos": vpos,
        "diag": [] if diag else None,
    }


def spatial_heat_gate_for_x0(maps: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """EE heat gate ``[B,1,T,H,W]`` from control maps ``[lt,ph,pw,6]`` (L/R heat).

    Upsamples patched heat onto the video-latent grid so ``motion_weighted_mse``
    can upweight the EEF locus (fixed-camera foreground reweight).
    """
    video = x0 if x0.ndim == 5 else x0.unsqueeze(0)
    b, _, t, h, w = (int(x) for x in video.shape)
    maps = torch.as_tensor(maps).float()
    if maps.ndim != 4 or int(maps.shape[-1]) < 4:
        raise ValueError(f"maps must be [lt,ph,pw,C>=4], got {tuple(maps.shape)}")
    heat = torch.maximum(maps[..., 0], maps[..., 3])  # L_heat, R_heat
    heat = heat.unsqueeze(0).unsqueeze(0)  # [1,1,lt,ph,pw]
    heat = F.interpolate(heat, size=(t, h, w), mode="nearest").clamp(0.0, 1.0)
    return heat.expand(b, -1, -1, -1, -1).to(device=video.device, dtype=video.dtype)


def spatial_heat_gate_from_batch(batch: dict, x0: torch.Tensor) -> torch.Tensor | None:
    """Load precomputed maps for ``batch['cache']`` and align heat to ``x0``."""
    maps = load_precomputed_maps(batch.get("cache"))
    if maps is None:
        return None
    return spatial_heat_gate_for_x0(maps, x0)


def pop_spatial_diag(dit: nn.Module) -> dict[str, float]:
    payload = getattr(dit, "_echo_spatial", None) or {}
    vals = payload.get("diag") or []
    dropped = bool(payload.get("gain0"))
    payload["diag"] = None
    out: dict[str, float] = {"action_drop": 1.0 if dropped else 0.0}
    if vals:
        out["spatial_ratio"] = float(sum(vals) / len(vals))
        out["spatial_ratio_max"] = float(max(vals))
    elif dropped:
        out["spatial_ratio"] = 0.0
        out["spatial_ratio_max"] = 0.0
    return out


def build_maps_for_batch(
    eef: dict | None,
    calib_rec: dict | None,
    clips_dir: Path,
    packed: dict,
    *,
    variant: str = "gt",
    pixel_h: int = 480,
    pixel_w: int = 832,
) -> torch.Tensor | None:
    if eef is None or calib_rec is None:
        return None
    eef_v = apply_eef_variant(eef, variant)
    if eef_v is None:
        return None
    calib = load_calib_for_eef(calib_rec, eef_v, clips_dir)
    if calib is None:
        return None
    return render_control_maps(
        eef_v,
        calib,
        latent_t=int(packed["latent_t"]),
        ph=int(packed["latent_h_patched"]),
        pw=int(packed["latent_w_patched"]),
        pixel_h=pixel_h,
        pixel_w=pixel_w,
    )


def describe(module: EefSpatialModule) -> str:
    n = sum(p.numel() for p in module.parameters())
    return (
        f"EEF-spatial early-fusion ctrl_ch={module.ctrl_ch} "
        f"hidden={module.proj.out_features} α={float(module.alpha):.3f} "
        f"resid_scale={float(module.residual_scale):.3g} params={n / 1e6:.3f}M"
    )


__all__ = [
    "CTRL_CH",
    "EEF_SPATIAL_INJECT",
    "SPATIAL_MAPS_SUBDIR",
    "EefSpatialModule",
    "HeadCalibIndex",
    "attach_spatial_embed",
    "bind_spatial",
    "build_maps_for_batch",
    "control_map_variant",
    "describe",
    "load_calib_for_eef",
    "load_maps_file",
    "load_precomputed_maps",
    "maps_to_token_rows",
    "resolve_sample_maps",
    "pop_spatial_diag",
    "project_eef_uvz",
    "render_control_maps",
    "resize_control_maps",
    "spatial_heat_gate_for_x0",
    "spatial_heat_gate_from_batch",
    "spatial_maps_path",
]


def video_token_positions(packed: dict) -> torch.Tensor:
    img_pos = torch.as_tensor(packed["img_pos"]).view(-1).to(torch.long)
    mask = packed.get("update_mask")
    if mask is None:
        return img_pos
    return img_pos[torch.as_tensor(mask).view(-1).to(torch.bool)]


class EefSpatialModule(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.residual_scale = 12.0
        self.proj = nn.Linear(CTRL_CH, hidden, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.register_buffer("c_mean", torch.zeros(CTRL_CH))
        self.register_buffer("c_var", torch.ones(CTRL_CH))
        self.register_buffer("c_count", torch.zeros(()))

    def align(self, rows: torch.Tensor) -> torch.Tensor:
        std = self.c_var.clamp(min=1e-4).sqrt().to(device=rows.device, dtype=rows.dtype)
        mean = self.c_mean.to(device=rows.device, dtype=rows.dtype)
        return (rows - mean) / std

    def delta(self, rows: torch.Tensor) -> torch.Tensor:
        weight = self.proj.weight
        rows = rows.to(device=weight.device, dtype=weight.dtype)
        gain = self.alpha.to(device=weight.device, dtype=weight.dtype) * self.residual_scale
        return gain * self.proj(self.align(rows))


def spatial_rows(packed: dict, maps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract the held-first-plane reference and target only generated video rows."""
    grid = dict(latent_t=int(packed["latent_t"]), ph=int(packed["latent_h_patched"]), pw=int(packed["latent_w_patched"]))
    held = maps[:1].expand_as(maps).contiguous()
    rows = maps_to_token_rows(resize_control_maps(maps, **grid))
    ref = maps_to_token_rows(resize_control_maps(held, **grid))
    positions = video_token_positions(packed)
    if positions.numel() != len(rows):
        raise ValueError(f"Expected {len(rows)} target video positions, got {positions.numel()}")
    return positions, rows - ref
