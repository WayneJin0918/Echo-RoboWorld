"""Ref2VA spatial action conditioning, extracted from the original backend."""

import torch
import torch.nn as nn
import torch.nn.functional as F

CTRL_CH = 6
HEAT_SIGMA = 1.5
Z_NEAR, Z_FAR = 0.15, 1.8


def _as_tensor(value, dtype=torch.float32) -> torch.Tensor:
    """Always CPU float — control-map render must not mix CUDA batch EEF with CPU calib."""
    if torch.is_tensor(value):
        return value.detach().to(device="cpu", dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _resample_bt(values: torch.Tensor, count: int) -> torch.Tensor:
    """``[T, ...]`` → ``[n, ...]`` by nearest index."""
    length = int(values.shape[0])
    if length == count:
        return values
    indices = torch.linspace(0, length - 1, count, device=values.device).round().long()
    return values.index_select(0, indices)


def rot_from_rot6d(r6: torch.Tensor) -> torch.Tensor:
    """First two rotation-matrix columns ``[..., 6]`` → ``[..., 3, 3]`` (Gram-Schmidt)."""
    r6 = _as_tensor(r6)
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=1e-8)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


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
    frame_count = int(pos.shape[0])
    rot = rot_from_rot6d(r6)
    tool = float(calib["tool"])
    tip = pos + rot[..., :, 2] * tool
    if calib["kind"] == "official":
        rotation, translation = _as_tensor(calib["R"]), _as_tensor(calib["t"])
        if rotation.shape[0] != frame_count:
            rotation = _resample_bt(rotation, frame_count)
            translation = _resample_bt(translation, frame_count)
        pc = torch.einsum("fji,faj->fai", rotation, tip - translation[:, None, :])
        z = pc[..., 2]
        zc = z.clamp(min=1e-3)
        intrinsics = calib["K"]
        sx, sy = width / 640.0, height / 480.0
        pixel_x = (float(intrinsics["fx"]) * pc[..., 0] / zc + float(intrinsics["ppx"])) * sx
        pixel_y = (float(intrinsics["fy"]) * pc[..., 1] / zc + float(intrinsics["ppy"])) * sy
    elif calib["kind"] == "pnp":
        rotation = _as_tensor(calib["R_wc"])
        translation = _as_tensor(calib["t"]).reshape(3)
        pc = torch.einsum("ji,faj->fai", rotation, tip - translation.view(1, 1, 3))
        z = pc[..., 2]
        zc = z.clamp(min=1e-3)
        pixel_x = (float(calib["fx_norm"]) * pc[..., 0] / zc + 0.5) * width
        pixel_y = (float(calib["fy_norm"]) * pc[..., 1] / zc + 0.5) * height
    else:
        raise ValueError("calib.kind must be 'official' or 'pnp'")
    uv = torch.stack([pixel_x, pixel_y], dim=-1)
    mpos = _as_tensor(eef["mask_pos"]).bool().reshape(2)
    mrot = _as_tensor(eef["mask_rot"]).bool().reshape(2)
    arm_ok = (mpos & mrot).to(uv.dtype).view(1, 2)
    valid = (z > 0.05) & (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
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
    uv = _resample_bt(uv, latent_t)
    z = _resample_bt(z, latent_t)
    mask = _resample_bt(mask, latent_t)
    grip = _resample_bt(grip, latent_t)
    scale_x = pw / float(pixel_w)
    scale_y = ph / float(pixel_h)
    gx = uv[..., 0] * scale_x
    gy = uv[..., 1] * scale_y
    ys = torch.arange(ph, dtype=torch.float32).view(1, 1, ph, 1)
    xs = torch.arange(pw, dtype=torch.float32).view(1, 1, 1, pw)
    heat = torch.exp(-((xs - gx[..., None, None]) ** 2 + (ys - gy[..., None, None]) ** 2) / (2.0 * sigma**2))
    heat = heat * mask[..., None, None]
    z_n = ((z.clamp(Z_NEAR, Z_FAR) - Z_NEAR) / (Z_FAR - Z_NEAR)).clamp(0, 1)
    depth = heat * z_n[..., None, None]
    gmap = heat * grip[..., None, None]
    chans = []
    for arm in range(2):
        chans.extend([heat[:, arm], depth[:, arm], gmap[:, arm]])
    return torch.stack(chans, dim=-1).contiguous()


def maps_to_token_rows(maps: torch.Tensor) -> torch.Tensor:
    """``[lt,ph,pw,C]`` → ``[lt*ph*pw, C]`` matching video token order (t-major)."""
    return maps.reshape(-1, maps.shape[-1])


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
    volume = maps.permute(3, 0, 1, 2).unsqueeze(0)
    volume = F.interpolate(volume, size=(int(latent_t), int(ph), int(pw)), mode="nearest")
    return volume.squeeze(0).permute(1, 2, 3, 0).contiguous()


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


def attach_spatial_embed(dit: nn.Module) -> None:
    original_embed = dit._embed
    dit._echo_spatial = None

    def embed_with_spatial(*args, **kwargs):
        embeddings, time_embed = original_embed(*args, **kwargs)
        payload = dit._echo_spatial
        if payload is None:
            return embeddings, time_embed
        module, positions, rows = payload
        delta = module.delta(rows).to(device=embeddings.device, dtype=embeddings.dtype)
        return embeddings.index_add(0, positions.to(embeddings.device), delta), time_embed

    dit._embed = embed_with_spatial
