"""Zero-init trajectory action embedding for MiniMax H3.

Legacy EchoWM pattern: residual on video tokens (``add`` / ``film``) or
official audio rows (``audio``). Those packing-slot injects were falsified
for following (W/X/Y/Z).

``traj_inject=frame_ada`` follows IRASim / Cosmos: encode each latent-frame
action and fold it into DiT AdaLN via ``t_emb`` (per-frame scale/shift).
Text / keyframe cond stay put. Last linear is zeros so step-0 equals the
FL2VA prior.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from echo_rw.h3_eef_spatial import EEF_SPATIAL_INJECT
from echo_rw.h3_eef_xa import EEF_XA_INJECT
from echo_rw.h3_traj import (
    TRAJ_FEAT_DIM,
    camera_ee_image_uv,
    identity_poses,
    latent_spatial_gate,
    make_synthetic_traj,
    poses_to_features,
    resample_time,
    resample_to_latent,
)
from echo_rw.h3_traj_ctrl import TRAJ_CTRL_INJECT

# Official H3 AdaLN modalities: video=0, text=1, audio=2.
H3_ADALN_MODALITY_NUM = 3
# FL2VA time_embedder.proj_out out_features.
H3_TIME_EMBED_DIM = 2688
# H3 feeds t∈[0,1]; measured t_emb RMS is ~0.01–0.03. Used only for act/t logs.
H3_T_EMB_RMS_REF = 0.02
FRAME_ADA_INJECT = "frame_ada"
FRAME_ADA_CENTERS = frozenset({"none", "mean", "first"})
TOKEN_INJECTS = frozenset({"add", "film", "audio"})
ALL_INJECTS = TOKEN_INJECTS | {
    FRAME_ADA_INJECT,
    EEF_XA_INJECT,
    EEF_SPATIAL_INJECT,
    TRAJ_CTRL_INJECT,
}


class FrameAdaActionEncoder(nn.Module):
    """Frame-Ada with the official AdaLN frozen: one zero-init head per DiT block.

    Each block gets its own ``t_emb`` offset per latent frame, then its frozen
    ``adaln_proj``. Zero heads make step 0 the FL2VA prior, and a dropped or
    invalid action stays exactly the prior during training.
    ``embodiment_id`` indexes a learned embedding added to the first hidden layer,
    since EE rotation axes differ per robot.
    """

    def __init__(
        self,
        in_dim: int = TRAJ_FEAT_DIM,
        hidden: int = 512,
        out_dim: int = H3_TIME_EMBED_DIM,
        n_heads: int = 1,
        n_embodiments: int = 32,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_heads = int(n_heads)
        self.n_embodiments = int(n_embodiments)
        h = int(hidden)
        self.inp = nn.Linear(self.in_dim, h)
        self.embodiment = nn.Embedding(self.n_embodiments, h)
        nn.init.normal_(self.embodiment.weight, std=0.02)
        self.mid = nn.Linear(h, h)
        self.head_weight = nn.Parameter(torch.zeros(self.n_heads, h, self.out_dim))
        self.head_bias = nn.Parameter(torch.zeros(self.n_heads, self.out_dim))

    def forward(self, feat: torch.Tensor, embodiment_id=None) -> torch.Tensor:
        """[lt, in] → [n_heads, lt, out]."""
        w = self.inp.weight
        feat = torch.as_tensor(feat).to(device=w.device, dtype=w.dtype)
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        z = self.inp(feat)
        if embodiment_id is not None:
            eid = int(torch.as_tensor(embodiment_id).reshape(-1)[0])
            if 0 <= eid < self.n_embodiments:
                z = z + self.embodiment.weight[eid].to(dtype=z.dtype)
        z = nn.functional.silu(self.mid(nn.functional.silu(z)))
        out = torch.einsum("th,nho->nto", z, self.head_weight.to(dtype=z.dtype))
        return out + self.head_bias.to(dtype=z.dtype).unsqueeze(1)


class TrajectoryActionEmbedder(nn.Module):
    def __init__(self, in_dim: int = TRAJ_FEAT_DIM, hidden: int = 256, out_dim: int = 32):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), self.out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        feat = torch.as_tensor(feat)
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        w = self.net[0].weight
        return self.net(feat.to(device=w.device, dtype=w.dtype))

    def expand_spatial(self, emb: torch.Tensor, frame_rows: int, gate: torch.Tensor | None = None) -> torch.Tensor:
        """[lt, C] → [lt * frame_rows, C], matching FL2VA t-major video rows."""
        if emb.ndim != 2:
            raise ValueError(f"emb must be [lt, C], got {tuple(emb.shape)}")
        rows = int(frame_rows)
        tiled = emb.unsqueeze(1).expand(-1, rows, -1)
        if gate is not None:
            g = torch.as_tensor(gate, device=tiled.device, dtype=tiled.dtype)
            if g.ndim == 1:
                g = g.view(emb.shape[0], rows)
            if tuple(g.shape) != (emb.shape[0], rows):
                raise ValueError(f"gate {tuple(g.shape)} != {(emb.shape[0], rows)}")
            tiled = tiled * g.unsqueeze(-1)
        return tiled.reshape(-1, emb.shape[-1]).contiguous()


def video_token_positions(packed: dict) -> torch.Tensor:
    img_pos = torch.as_tensor(packed["img_pos"]).view(-1).to(torch.long)
    mask = packed.get("update_mask")
    if mask is None:
        return img_pos
    return img_pos[torch.as_tensor(mask).view(-1).to(torch.bool)]


def audio_token_positions(packed: dict) -> torch.Tensor:
    return torch.as_tensor(packed["audio_pos"]).view(-1).to(torch.long)


def action_token_positions(packed: dict, slot: str = "video") -> torch.Tensor:
    name = str(slot or "video").lower()
    if name == "audio":
        return audio_token_positions(packed)
    if name == "video":
        return video_token_positions(packed)
    raise ValueError(f"unknown action slot {slot!r}")


def apply_action_to_embeddings(
    embeddings: torch.Tensor,
    packed: dict,
    rows: torch.Tensor,
    *,
    mode: str = "add",
    slot: str = "video",
) -> torch.Tensor:
    """Write action onto video or official audio rows. The other streams stay put."""
    pos = action_token_positions(packed, slot).to(device=embeddings.device)
    rows = rows.to(device=embeddings.device, dtype=embeddings.dtype)
    if pos.numel() != rows.shape[0]:
        kind = "audio" if str(slot).lower() == "audio" else "video"
        raise ValueError(f"action rows {tuple(rows.shape)} != {kind} tokens {int(pos.numel())}")
    out = embeddings.clone()
    name = str(mode or "add").lower()
    if name == "add":
        out.index_add_(0, pos, rows)
        return out
    if name == "film":
        cur = out.index_select(0, pos)
        scale, shift = rows.chunk(2, dim=-1)
        if scale.shape[-1] != cur.shape[-1]:
            raise ValueError(f"film rows {tuple(rows.shape)} != 2x embed {tuple(cur.shape)}")
        out.index_copy_(0, pos, cur * (1.0 + scale) + shift)
        return out
    raise ValueError(f"unknown traj inject mode {mode!r}")


def attach_action_hook(dit: nn.Module) -> None:
    """Patch ``dit._embed`` so packed video or audio rows get the extra embedding."""
    if getattr(dit, "_echo_action_hooked", False):
        return
    if not hasattr(dit, "_embed"):
        raise RuntimeError("DiT has no _embed; cannot attach traj action hook")
    orig = dit._embed

    def _embed_with_action(*args, **kwargs):
        embeddings, t_emb = orig(*args, **kwargs)
        payload = getattr(dit, "_echo_action_add", None)
        if payload is None:
            return embeddings, t_emb
        if len(payload) == 2:
            pos, rows = payload
            mode = "add"
        else:
            pos, rows, mode = payload
        pos = pos.to(device=embeddings.device)
        rows = rows.to(device=embeddings.device, dtype=embeddings.dtype)
        n = min(int(pos.numel()), int(rows.shape[0]))
        embeddings = embeddings.clone()
        mode = str(mode or "add").lower()
        if mode == "film":
            cur = embeddings.index_select(0, pos[:n])
            scale, shift = rows[:n].chunk(2, dim=-1)
            embeddings.index_copy_(0, pos[:n], cur * (1.0 + scale) + shift)
        else:
            embeddings.index_add_(0, pos[:n], rows[:n])
        return embeddings, t_emb

    dit._embed = _embed_with_action
    dit._echo_action_hooked = True
    dit._echo_action_add = None


class _FrameAdaBlockWrapper(nn.Module):
    """Expand ``t_emb`` with per-frame action before the official AdaLN proj."""

    def __init__(self, inner: nn.Module, host: nn.Module, index: int = 0):
        super().__init__()
        self.inner = inner
        self.block_index = int(index)
        # Host holds ``_echo_frame_ada``; not a submodule (avoid param dup).
        object.__setattr__(self, "_echo_host", host)

    def forward(self, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen):
        host = object.__getattribute__(self, "_echo_host")
        payload = getattr(host, "_echo_frame_ada", None)
        if payload is not None:
            emb = payload["emb"]
            if emb.ndim == 3:
                emb = emb[self.block_index]
            t_emb, combined_indices = expand_frame_ada_temb(
                t_emb,
                combined_indices,
                emb,
                payload["frame_ids"],
                modality_num=int(payload.get("modality_num") or H3_ADALN_MODALITY_NUM),
            )
        return self.inner(
            x,
            t_emb=t_emb,
            combined_indices=combined_indices,
            rope_freqs=rope_freqs,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )


def attach_frame_ada_blocks(dit: nn.Module) -> int:
    """Wrap each DiT block so Frame-Ada can expand AdaLN ``t_emb`` per latent frame."""
    if getattr(dit, "_echo_frame_ada_hooked", False):
        return int(getattr(dit, "_echo_frame_ada_nblocks", 0) or 0)
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise RuntimeError("DiT has no blocks; cannot attach Frame-Ada")
    wrapped = nn.ModuleList()
    for i, block in enumerate(blocks):
        wrapped.append(_FrameAdaBlockWrapper(block, dit, index=i))
    dit.blocks = wrapped
    dit._echo_frame_ada_hooked = True
    dit._echo_frame_ada_nblocks = len(wrapped)
    dit._echo_frame_ada = None
    # Token-slot hook flag: Frame-Ada bind checks either hook.
    dit._echo_action_hooked = True
    return len(wrapped)


def sequence_frame_ids(packed: dict, seq_len: int | None = None) -> torch.Tensor:
    """Per-token latent-frame id for AdaLN remap. ``-1`` = no action (text/audio/cond)."""
    if seq_len is None:
        tags = packed.get("token_tags")
        if tags is not None:
            seq_len = int(torch.as_tensor(tags).numel())
        else:
            pos = torch.as_tensor(packed["img_pos"]).view(-1)
            aud = torch.as_tensor(packed["audio_pos"]).view(-1)
            seq_len = int(max(int(pos.max()) if pos.numel() else 0, int(aud.max()) if aud.numel() else 0) + 1)
    frame_ids = torch.full((int(seq_len),), -1, dtype=torch.long)
    ph = int(packed["latent_h_patched"])
    pw = int(packed["latent_w_patched"])
    rows = max(ph * pw, 1)
    vpos = video_token_positions(packed)
    if vpos.numel() == 0:
        return frame_ids
    # FL2VA video rows are t-major after the keyframe cond rows.
    order = torch.arange(int(vpos.numel()), dtype=torch.long)
    frame_ids[vpos.to(torch.long)] = order // rows
    return frame_ids


def expand_frame_ada_temb(
    t_emb: torch.Tensor,
    combined_indices: torch.Tensor,
    action_emb: torch.Tensor,
    frame_ids: torch.Tensor,
    *,
    modality_num: int = H3_ADALN_MODALITY_NUM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IRASim-style Frame-Ada: ``t_emb[u] + action[f]`` → new AdaLN slots.

    Tokens with ``frame_ids < 0`` get a null (zero) action row so text/audio/cond
    keep the original timestep AdaLN.
    """
    if action_emb.ndim != 2:
        raise ValueError(f"action_emb must be [lt, D], got {tuple(action_emb.shape)}")
    if t_emb.ndim != 2:
        raise ValueError(f"t_emb must be [M, D], got {tuple(t_emb.shape)}")
    if action_emb.shape[-1] != t_emb.shape[-1]:
        raise ValueError(
            f"action_emb dim {action_emb.shape[-1]} != t_emb dim {t_emb.shape[-1]}"
        )
    m = int(modality_num)
    null = torch.zeros(1, t_emb.shape[-1], device=t_emb.device, dtype=t_emb.dtype)
    act = torch.cat([null, action_emb.to(device=t_emb.device, dtype=t_emb.dtype)], dim=0)
    n_act = int(act.shape[0])
    expanded = (t_emb.unsqueeze(1) + act.unsqueeze(0)).reshape(t_emb.shape[0] * n_act, t_emb.shape[-1])

    idx = combined_indices.view(-1).to(device=t_emb.device, dtype=torch.long)
    fid = frame_ids.view(-1).to(device=t_emb.device, dtype=torch.long)
    if fid.numel() != idx.numel():
        raise ValueError(f"frame_ids {fid.numel()} != combined_indices {idx.numel()}")
    u = torch.div(idx, m, rounding_mode="floor")
    tag = idx - u * m
    slot = (fid + 1).clamp(0, n_act - 1)
    new_u = u * n_act + slot
    return expanded, new_u * m + tag


def clear_action_hook_state(dit: nn.Module | None) -> None:
    if dit is None:
        return
    dit._echo_action_add = None
    dit._echo_frame_ada = None
    dit._echo_frame_ada_diag = None
    dit._echo_eef_xa = None
    dit._echo_spatial = None
    dit._echo_traj_ctrl = None


def features_from_batch(
    batch: dict[str, Any],
    num_frames: int,
    *,
    synthetic_if_missing: bool = False,
    require: bool = False,
    velocity: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    poses = batch.get("traj_poses")
    gripper = batch.get("traj_gripper")
    if poses is None:
        if synthetic_if_missing:
            syn = make_synthetic_traj(num_frames, seed=int(batch.get("seed") or 0))
            poses, gripper = syn["traj_poses"], syn["traj_gripper"]
        elif require:
            raise RuntimeError(
                "action_embed requires traj_poses on the batch; "
                "identity fallback is disabled (recipe.require_traj)"
            )
        else:
            poses = identity_poses(num_frames)
            gripper = None
    kwargs = {"num_frames": num_frames, "velocity": velocity}
    if scale is not None:
        kwargs["scale"] = float(scale)
    return poses_to_features(poses, gripper, **kwargs)


def spatial_gate_from_batch(
    batch: dict[str, Any],
    packed: dict,
    num_frames: int,
    *,
    height: int,
    width: int,
    sigma: float = 4.0,
) -> torch.Tensor | None:
    poses = batch.get("traj_poses")
    if poses is None:
        return None
    uv = camera_ee_image_uv(poses, height=height, width=width)
    uv = resample_to_latent(uv, num_frames)
    ph = int(packed["latent_h_patched"])
    pw = int(packed["latent_w_patched"])
    return latent_spatial_gate(uv, ph, pw, sigma=sigma)


def center_frame_ada(emb: torch.Tensor, center: str = "none") -> torch.Tensor:
    """Remove the frame-constant AdaLN shift (Cosmos / IRASim motion polish).

    Global (DC) offsets on ``t_emb`` look like a wrong noise level and erase the
    scene; only the per-frame delta carries path direction. ``first`` pins latent
    frame 0 to the FL2VA prior; ``mean`` is mean-free over latent time.
    """
    name = str(center or "none").lower()
    if name in ("", "none", "off", "0"):
        return emb
    if name not in FRAME_ADA_CENTERS:
        raise ValueError(f"frame_ada center must be one of {sorted(FRAME_ADA_CENTERS)}, got {center!r}")
    if emb.ndim not in (2, 3):
        raise ValueError(f"frame_ada emb must be [lt,D] or [H,lt,D], got {tuple(emb.shape)}")
    if name == "mean":
        return emb - emb.mean(dim=-2, keepdim=True)
    # first
    return emb - emb.narrow(dim=-2, start=0, length=1)


def frame_ada_signal_stats(
    emb: torch.Tensor,
    *,
    scale: float = 1.0,
    drop: bool = False,
    center: str = "none",
    t_emb_rms_ref: float = H3_T_EMB_RMS_REF,
) -> dict[str, float]:
    """Strength diagnostics for the bound Frame-Ada residual (post center/scale)."""
    x = emb.detach().float()
    rms = float(x.pow(2).mean().sqrt()) if x.numel() else 0.0
    absmax = float(x.abs().max()) if x.numel() else 0.0
    if x.ndim >= 2 and x.shape[-2] >= 2:
        dT = x.narrow(-2, 1, x.shape[-2] - 1) - x.narrow(-2, 0, x.shape[-2] - 1)
        dT_rms = float(dT.pow(2).mean().sqrt()) if dT.numel() else 0.0
    else:
        dT_rms = 0.0
    # Mean-over-time RMS (~0 after center=mean). Frame-0 RMS (~0 after center=first).
    dc = float(x.mean(dim=-2).pow(2).mean().sqrt()) if x.ndim >= 2 and x.numel() else 0.0
    f0 = float(x.narrow(-2, 0, 1).pow(2).mean().sqrt()) if x.ndim >= 2 and x.shape[-2] >= 1 else 0.0
    ref = max(float(t_emb_rms_ref), 1e-8)
    out: dict[str, float] = {
        "act_rms": rms,
        "act_absmax": absmax,
        "act_dT": dT_rms,
        "act_dc": dc,
        "act_f0": f0,
        "act_scale": float(scale),
        "act_drop": 1.0 if drop else 0.0,
        "act_t_ratio": rms / ref,
        "act_dT_ratio": dT_rms / ref,
    }
    if x.ndim == 3 and x.shape[0] > 0:
        # Per-head RMS over (lt, D); surface mean + max head strength.
        per = x.pow(2).mean(dim=(-1, -2)).sqrt()
        out["act_head_rms_mean"] = float(per.mean())
        out["act_head_rms_max"] = float(per.max())
        out["act_n_heads"] = float(x.shape[0])
    cname = str(center or "none").lower()
    out["act_center_first"] = 1.0 if cname == "first" else 0.0
    out["act_center_mean"] = 1.0 if cname == "mean" else 0.0
    return out


def pop_frame_ada_diag(dit: nn.Module) -> dict[str, float]:
    diag = getattr(dit, "_echo_frame_ada_diag", None)
    dit._echo_frame_ada_diag = None
    return dict(diag) if isinstance(diag, dict) else {}


def frame_ada_head_rms(embedder: nn.Module | None) -> float:
    """RMS of Frame-Ada per-block head weights (grows from zero-init)."""
    w = getattr(embedder, "head_weight", None) if embedder is not None else None
    if w is None:
        return 0.0
    return float(w.detach().float().pow(2).mean().sqrt())


def bind_action_rows(
    dit: nn.Module,
    embedder: TrajectoryActionEmbedder | FrameAdaActionEncoder,
    packed: dict,
    feat: torch.Tensor,
    *,
    drop: bool = False,
    gate: torch.Tensor | None = None,
    scale: float = 1.0,
    mode: str = "add",
    embodiment_id=None,
    center: str = "none",
) -> torch.Tensor | None:
    """Stash action on ``dit`` for the next forward.

    ``mode=add|film`` writes video rows via ``_embed`` hook.
    ``mode=audio`` writes official audio slots.
    ``mode=frame_ada`` stashes per-latent-frame embeddings for AdaLN ``t_emb``.
    ``center=mean|first`` (frame_ada only) removes the frame-constant part of
    the residual: it is a global AdaLN shift on video tokens that cannot encode
    motion. ``first`` keeps latent frame 0 on the FL2VA prior.
    ``drop=True`` still runs the embedder and writes zeros. Skipping the
    module leaves a frozen-DiT loss with no ``grad_fn`` (V4 first-step crash).
    """
    if feat is None:
        dit._echo_action_add = None
        dit._echo_frame_ada = None
        dit._echo_frame_ada_diag = None
        return None
    name = str(mode or "add").lower()
    if name == FRAME_ADA_INJECT:
        if gate is not None:
            raise ValueError("traj_inject=frame_ada cannot use a video spatial gate")
        if isinstance(embedder, FrameAdaActionEncoder):
            emb = embedder(feat, embodiment_id)
        else:
            emb = embedder(feat)
        # Cosmos polish: strip DC before scale so resid budget buys motion, not scene wipe.
        emb = center_frame_ada(emb, center)
        if float(scale) != 1.0:
            emb = emb * float(scale)
        if drop:
            emb = emb * 0
        tags = packed.get("token_tags")
        seq_len = int(torch.as_tensor(tags).numel()) if tags is not None else None
        frame_ids = sequence_frame_ids(packed, seq_len=seq_len)
        lt = int(packed.get("latent_t") or emb.shape[-2])
        if emb.shape[-2] != lt:
            # feats are already resampled to video_latent_t; pack latent_t must match.
            raise ValueError(f"frame_ada emb T={emb.shape[-2]} != packed latent_t={lt}")
        dit._echo_action_add = None
        dit._echo_frame_ada = {
            "emb": emb,
            "frame_ids": frame_ids,
            "modality_num": H3_ADALN_MODALITY_NUM,
            "center": str(center or "none"),
            "scale": float(scale),
        }
        diag = frame_ada_signal_stats(emb, scale=scale, drop=drop, center=center)
        diag["act_head_w_rms"] = frame_ada_head_rms(embedder)
        dit._echo_frame_ada_diag = diag
        _maybe_write_action_diag(name, drop, emb, extra=diag)
        return emb
    if name == "audio":
        if gate is not None:
            raise ValueError("traj_inject=audio cannot use a video spatial gate")
        n_ch = int(packed.get("audio_channel") or 2)
        n_t = int(packed.get("audio_t") or max(int(audio_token_positions(packed).numel()) // max(n_ch, 1), 1))
        feat_a = resample_time(feat, n_t)
        emb = embedder(feat_a)
        # Pack is channel-major: [ch0 all t | ch1 all t].
        rows = emb.repeat(n_ch, 1)
        pos = audio_token_positions(packed)
        write = "add"
    else:
        ph = int(packed["latent_h_patched"])
        pw = int(packed["latent_w_patched"])
        emb = embedder(feat)
        rows = embedder.expand_spatial(emb, ph * pw, gate=gate)
        pos = video_token_positions(packed)
        write = name
    if float(scale) != 1.0:
        rows = rows * float(scale)
    if drop:
        rows = rows * 0
    if pos.numel() != rows.shape[0]:
        raise ValueError(f"action rows {tuple(rows.shape)} != token slots {int(pos.numel())} mode={name}")
    dit._echo_frame_ada = None
    dit._echo_frame_ada_diag = None
    dit._echo_action_add = (pos, rows, write)
    _maybe_write_action_diag(name, drop, rows)
    return rows


def _maybe_write_action_diag(
    mode: str,
    drop: bool,
    rows: torch.Tensor,
    *,
    extra: dict[str, float] | None = None,
) -> None:
    import json
    import os
    from pathlib import Path

    dest = os.environ.get("ECHO_H3_ACTION_DIAG")
    if not dest:
        return
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "mode": str(mode),
        "drop": bool(drop),
        "rows_l2": float(rows.detach().float().pow(2).mean().sqrt()),
        "rows_absmax": float(rows.detach().float().abs().max()) if rows.numel() else 0.0,
        "n": int(rows.shape[0]),
        "c": int(rows.shape[-1]) if rows.ndim > 1 else 0,
    }
    if extra:
        rec.update({k: float(v) for k, v in extra.items()})
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
