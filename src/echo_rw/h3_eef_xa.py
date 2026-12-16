"""EEF-XA: unified-spec EEF tokens read by zero-init cross-attention in every DiT block.

Representation follows docs/robot_head10s_unified.md 3.4:

- per arm, per frame: ``p_t - p_0``, ``rot6d(R_0^T R_t) - rot6d(I)``, velocity over
  one latent step, and absolute gripper opening;
- one first-frame token per arm with absolute ``p_0`` / ``rot6d(R_0)``;
- translation-like channels are standardized per ``(embodiment_id, frame)``
  (``eef_stats.json``); gripper is not;
- masked components are zeroed and their projection (bias included) is not added.

Injection mirrors Omni-world's keyboard cross-attention: video tokens of latent
frame ``f`` query the EEF tokens of frames ``f-1..f+1`` plus the first-frame
tokens and a learned null token. ``out`` is zero-init, so step 0 is FL2VA.
The DiT stays frozen; only this module trains.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EEF_XA_INJECT = "eef_xa"
N_ARM = 2
RAW_PER_LATENT = 4
WINDOW = 1
ROT6D_EYE = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
POS_DIM, ROT_DIM, VEL_DIM, GRIP_DIM = 3, 6, 3, 1
FIRST_DIM = POS_DIM + ROT_DIM
STD_FLOOR = {"dpos": 1e-3, "vel": 5e-4, "drot": 1e-3, "p0": 1e-2, "r0": 1e-2}
CLIP = 5.0


def _as_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.detach().to(device="cpu", dtype=dtype)
    return torch.as_tensor(x, dtype=dtype)


def _mask(eef: dict, key: str) -> torch.Tensor:
    m = eef.get(key)
    if m is None:
        return torch.zeros(N_ARM, dtype=torch.bool)
    if torch.is_tensor(m):
        m = m.detach().cpu()
    return torch.as_tensor(m, dtype=torch.bool).reshape(-1)[:N_ARM]


def _resample(x: torch.Tensor, n: int) -> torch.Tensor:
    """Linear resample along dim 0 to ``n`` rows."""
    t = x.shape[0]
    if t == n:
        return x
    flat = x.reshape(t, -1).T.unsqueeze(0)
    out = F.interpolate(flat, size=n, mode="linear", align_corners=True)
    return out.squeeze(0).T.reshape(n, *x.shape[1:])


def _gram_schmidt6(r6: torch.Tensor) -> torch.Tensor:
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-8)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)


def _mat_to_rot6d(r: torch.Tensor) -> torch.Tensor:
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def group_key(eef: dict) -> str:
    eid = int(torch.as_tensor(eef.get("embodiment_id", -1)).reshape(-1)[0])
    return f"{eid}|{eef.get('frame') or 'unknown'}"


def eef_raw_features(eef: dict, latent_t: int) -> dict[str, torch.Tensor]:
    """Unnormalized features on a ``RAW_PER_LATENT * latent_t`` grid.

    Returns ``dpos [R,2,3]``, ``drot [R,2,6]``, ``vel [R,2,3]``, ``grip [R,2,1]``,
    ``p0 [2,3]``, ``r0 [2,6]``, ``mask [2,3]`` (pos, rot, grip).
    """
    r = RAW_PER_LATENT * int(latent_t)
    pos = _resample(_as_tensor(eef["pos"]), r)
    rot6d = _resample(_as_tensor(eef["rot6d"]), r)
    grip = _resample(_as_tensor(eef["grip"]), r).clamp(0.0, 1.0)
    m_pos, m_rot, m_grip = _mask(eef, "mask_pos"), _mask(eef, "mask_rot"), _mask(eef, "mask_grip")

    rot = _gram_schmidt6(rot6d)
    rel = rot[0].transpose(-1, -2).unsqueeze(0) @ rot
    eye = torch.tensor(ROT6D_EYE, dtype=pos.dtype)
    dpos = pos - pos[:1]
    lag = torch.clamp(torch.arange(r) - RAW_PER_LATENT, min=0)
    vel = dpos - dpos[lag]
    out = {
        "dpos": dpos,
        "drot": _mat_to_rot6d(rel) - eye,
        "vel": vel,
        "grip": grip.unsqueeze(-1),
        "p0": pos[0],
        "r0": _mat_to_rot6d(rot[0]),
        "mask": torch.stack([m_pos, m_rot, m_grip], dim=-1),
    }
    zero_pos = ~m_pos.view(1, N_ARM, 1)
    zero_rot = ~m_rot.view(1, N_ARM, 1)
    for k in ("dpos", "vel"):
        out[k] = out[k].masked_fill(zero_pos, 0.0)
    out["drot"] = out["drot"].masked_fill(zero_rot, 0.0)
    out["grip"] = out["grip"].masked_fill(~m_grip.view(1, N_ARM, 1), 0.0)
    out["p0"] = out["p0"].masked_fill(~m_pos.view(N_ARM, 1), 0.0)
    out["r0"] = out["r0"].masked_fill(~m_rot.view(N_ARM, 1), 0.0)
    return out


class EefStats:
    """Per ``(embodiment_id, frame)`` channel statistics from ``eef_stats.json``."""

    def __init__(self, path: str | Path | None):
        self.groups: dict[str, dict[str, list[float]]] = {}
        self.path = str(path) if path else None
        if path:
            blob = json.loads(Path(path).read_text(encoding="utf-8"))
            self.groups = blob["groups"]

    def _get(self, key: str, name: str, dim: int, stat: str, default: float) -> torch.Tensor:
        g = self.groups.get(key) or {}
        v = g.get(f"{name}_{stat}")
        if v is None:
            return torch.full((dim,), float(default))
        return torch.as_tensor(v, dtype=torch.float32)

    def normalize(self, raw: dict[str, torch.Tensor], key: str) -> dict[str, torch.Tensor]:
        if key not in self.groups:
            raise KeyError(f"eef_stats has no group {key!r} ({self.path})")
        out = dict(raw)
        for name, dim in (("dpos", 3), ("vel", 3), ("drot", 6)):
            std = self._get(key, name, dim, "std", 1.0).clamp(min=STD_FLOOR[name])
            out[name] = (raw[name] / std).clamp(-CLIP, CLIP)
        for name, dim in (("p0", 3), ("r0", 6)):
            mean = self._get(key, name, dim, "mean", 0.0)
            std = self._get(key, name, dim, "std", 1.0).clamp(min=STD_FLOOR[name])
            out[name] = ((raw[name] - mean) / std).clamp(-CLIP, CLIP)
        m = raw["mask"]
        out["p0"] = out["p0"] * m[:, 0:1]
        out["r0"] = out["r0"] * m[:, 1:2]
        return out


def transplant_motion(eef: dict, other: dict) -> dict:
    """``eef``'s first pose with ``other``'s relative motion and gripper (same embodiment frame)."""
    out = dict(eef)
    p = _as_tensor(eef["pos"])
    n = p.shape[0]
    # Pool refs are CPU; batch EEF may be CUDA — unify on eef's device before arithmetic.
    po = _resample(_as_tensor(other["pos"]), n).to(device=p.device, dtype=p.dtype)
    out["pos"] = p[:1] + (po - po[:1])
    r0 = _gram_schmidt6(_as_tensor(eef["rot6d"])[:1])
    ro = _gram_schmidt6(
        _resample(_as_tensor(other["rot6d"]), n).to(device=r0.device, dtype=r0.dtype)
    )
    out["rot6d"] = _mat_to_rot6d(r0 @ (ro[:1].transpose(-1, -2) @ ro))
    g = _as_tensor(eef["grip"])
    out["grip"] = _resample(_as_tensor(other["grip"]), n).to(device=g.device, dtype=g.dtype)
    for k in ("mask_pos", "mask_rot", "mask_grip"):
        out[k] = torch.as_tensor(eef[k]).bool().cpu() & torch.as_tensor(other[k]).bool().cpu()
    return out


def apply_eef_variant(eef: dict, variant: str = "gt") -> dict | None:
    """Counterfactual EEF for probes.

    ``reverse`` flips time (same path, opposite direction). ``hold`` keeps every
    component at its first-frame value (arm and gripper parked, not "closed").
    ``null`` returns None: the adapter is skipped, which must equal FL2VA.
    """
    name = str(variant or "gt").lower()
    if name in {"gt", ""}:
        return eef
    if name in {"null", "drop", "none"}:
        return None
    out = dict(eef)
    if name in {"reverse", "rev"}:
        for k in ("pos", "rot6d", "grip"):
            out[k] = _as_tensor(eef[k]).flip(0).contiguous()
        return out
    if name in {"hold", "identity", "id"}:
        for k in ("pos", "rot6d", "grip"):
            x = _as_tensor(eef[k])
            out[k] = x[:1].expand_as(x).contiguous()
        return out
    raise ValueError(f"unknown eef variant {variant!r}")


def window_index(latent_t: int) -> torch.Tensor:
    """``[lt, (2W+1)*RAW_PER_LATENT]`` raw-frame indices, edge-clamped."""
    lt = int(latent_t)
    f = torch.arange(lt).view(lt, 1, 1)
    off = torch.arange(-WINDOW, WINDOW + 1).view(1, -1, 1)
    sub = torch.arange(RAW_PER_LATENT).view(1, 1, -1)
    j = (f + off).clamp(0, lt - 1)
    return (j * RAW_PER_LATENT + sub).reshape(lt, -1)


class _RMS(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class EefTokenEncoder(nn.Module):
    """Per-component linears → per-arm/frame tokens → per-latent-frame windows."""

    def __init__(self, dim: int = 512, n_embodiments: int = 32):
        super().__init__()
        self.dim = int(dim)
        self.n_embodiments = int(n_embodiments)
        self.proj_pos = nn.Linear(POS_DIM, dim)
        self.proj_rot = nn.Linear(ROT_DIM, dim)
        self.proj_vel = nn.Linear(VEL_DIM, dim)
        self.proj_grip = nn.Linear(GRIP_DIM, dim)
        self.proj_p0 = nn.Linear(POS_DIM, dim)
        self.proj_r0 = nn.Linear(ROT_DIM, dim)
        self.mask_emb = nn.Linear(3, dim, bias=False)
        self.arm_emb = nn.Parameter(torch.randn(N_ARM, dim) * 0.02)
        n_pos = (2 * WINDOW + 1) * RAW_PER_LATENT
        self.pos_emb = nn.Parameter(torch.randn(n_pos, dim) * 0.02)
        self.first_emb = nn.Parameter(torch.randn(1, dim) * 0.02)
        self.null_tok = nn.Parameter(torch.randn(1, dim) * 0.02)
        self.embodiment = nn.Embedding(self.n_embodiments, dim)
        nn.init.normal_(self.embodiment.weight, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))

    def forward(self, feat: dict[str, torch.Tensor], latent_t: int, embodiment_id=None) -> torch.Tensor:
        """→ ``[lt, K, dim]`` with ``K = 2 * (2W+1) * 4 + 2 + 1``."""
        w = self.proj_pos.weight
        dev, dt = w.device, w.dtype
        g = {k: v.to(device=dev, dtype=dt) for k, v in feat.items()}
        m = g["mask"]
        mp, mr, mg = m[:, 0].view(1, N_ARM, 1), m[:, 1].view(1, N_ARM, 1), m[:, 2].view(1, N_ARM, 1)
        tok = (
            self.proj_pos(g["dpos"]) * mp
            + self.proj_vel(g["vel"]) * mp
            + self.proj_rot(g["drot"]) * mr
            + self.proj_grip(g["grip"]) * mg
        )
        missing = self.mask_emb(1.0 - m)
        tok = tok + (self.arm_emb + missing).unsqueeze(0)
        first = self.proj_p0(g["p0"]) * m[:, 0:1] + self.proj_r0(g["r0"]) * m[:, 1:2]
        first = first + self.arm_emb + missing + self.first_emb

        lt = int(latent_t)
        idx = window_index(lt).to(dev)
        win = tok[idx]
        win = win + self.pos_emb.view(1, -1, 1, self.dim)
        win = win.reshape(lt, -1, self.dim)
        head = torch.cat([first, self.null_tok], dim=0).unsqueeze(0).expand(lt, -1, -1)
        out = torch.cat([win, head], dim=1)
        if embodiment_id is not None:
            eid = int(torch.as_tensor(embodiment_id).reshape(-1)[0])
            if 0 <= eid < self.n_embodiments:
                out = out + self.embodiment.weight[eid].view(1, 1, -1)
        out = self.norm(out)
        return out + self.mlp(out)


class EefXAAdapter(nn.Module):
    """Video tokens of one latent frame attend to that frame's EEF window."""

    def __init__(self, hidden: int, act_dim: int, dim: int = 1024, heads: int = 8):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} not divisible by heads {heads}")
        self.heads = int(heads)
        self.head_dim = int(dim) // int(heads)
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.q = nn.Linear(hidden, dim, bias=False)
        self.k = nn.Linear(act_dim, dim, bias=False)
        self.v = nn.Linear(act_dim, dim, bias=False)
        self.q_norm = _RMS(self.head_dim)
        self.k_norm = _RMS(self.head_dim)
        self.out = nn.Linear(dim, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def _attend(self, q: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        lt, k_len = act.shape[0], act.shape[1]
        a = act.to(q.dtype)
        k = F.linear(a, self.k.weight.to(q.dtype)).view(lt, k_len, self.heads, self.head_dim).transpose(1, 2)
        v = F.linear(a, self.v.weight.to(q.dtype)).view(lt, k_len, self.heads, self.head_dim).transpose(1, 2)
        return F.scaled_dot_product_attention(q, self.k_norm(k), v)

    def forward(self, xv: torch.Tensor, act: torch.Tensor, refs: list[torch.Tensor] | None = None) -> torch.Tensor:
        """``xv [lt,P,D]``, ``act [lt,K,A]`` → ``[lt,P,D]`` in ``xv.dtype``.

        With ``refs``: ``attend(act) - mean(attend(ref))``. Anything the adapter
        would add regardless of the trajectory cancels, so it can only lower the
        loss through what differs between the trajectory and its references.
        """
        lt, p, _ = xv.shape
        dt = xv.dtype
        h = self.norm(xv)
        q = self.q_norm(F.linear(h, self.q.weight.to(dt)).view(lt, p, self.heads, self.head_dim).transpose(1, 2))
        o = self._attend(q, act)
        if refs:
            o = o - torch.stack([self._attend(q, r) for r in refs]).mean(0)
        o = o.transpose(1, 2).reshape(lt, p, self.heads * self.head_dim)
        return F.linear(o, self.out.weight.to(dt))


class EefXAModule(nn.Module):
    """Encoder + one adapter per DiT block. Registered as ``action_embedder``."""

    def __init__(
        self,
        n_blocks: int,
        hidden: int,
        act_dim: int = 512,
        dim: int = 1024,
        heads: int = 8,
        n_embodiments: int = 32,
    ):
        super().__init__()
        self.encoder = EefTokenEncoder(act_dim, n_embodiments)
        self.adapters = nn.ModuleList(
            [EefXAAdapter(hidden, act_dim, dim, heads) for _ in range(int(n_blocks))]
        )

    @property
    def n_heads(self) -> int:
        return len(self.adapters)


class _EefXABlockWrapper(nn.Module):
    def __init__(self, inner: nn.Module, host: nn.Module, index: int):
        super().__init__()
        self.inner = inner
        self.block_index = int(index)
        object.__setattr__(self, "_echo_host", host)

    def forward(self, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen):
        out = self.inner(
            x,
            t_emb=t_emb,
            combined_indices=combined_indices,
            rope_freqs=rope_freqs,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        host = object.__getattribute__(self, "_echo_host")
        payload = getattr(host, "_echo_eef_xa", None)
        if payload is None:
            return out
        vpos = payload["vpos"].to(out.device)
        lt, p = int(payload["lt"]), int(payload["p"])
        xv = out.index_select(0, vpos).view(lt, p, out.shape[-1])
        delta = payload["module"].adapters[self.block_index](xv, payload["tokens"], payload.get("refs"))
        gain = float(payload.get("gain", 1.0))
        if gain != 1.0:
            delta = delta * gain
        diag = payload.get("diag")
        if diag is not None:
            with torch.no_grad():
                diag.append(delta.float().pow(2).mean().sqrt() / xv.float().pow(2).mean().sqrt().clamp(min=1e-6))
        return out.index_add(0, vpos, delta.reshape(-1, out.shape[-1]).to(out.dtype))


def attach_eef_xa_blocks(dit: nn.Module) -> int:
    if getattr(dit, "_echo_eef_xa_hooked", False):
        return int(getattr(dit, "_echo_eef_xa_nblocks", 0) or 0)
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise RuntimeError("DiT has no blocks; cannot attach EEF-XA")
    dit.blocks = nn.ModuleList(_EefXABlockWrapper(b, dit, i) for i, b in enumerate(blocks))
    dit._echo_eef_xa_hooked = True
    dit._echo_eef_xa_nblocks = len(dit.blocks)
    dit._echo_eef_xa = None
    dit._echo_action_hooked = True
    return len(dit.blocks)


def bind_eef_xa(
    dit: nn.Module,
    module: EefXAModule,
    packed: dict,
    feat: dict[str, torch.Tensor] | None,
    *,
    embodiment_id=None,
    keep_graph: bool = False,
    diag: bool = False,
    ref_feats: list[dict[str, torch.Tensor]] | None = None,
) -> dict | None:
    """Encode tokens and stash them for the next DiT forward.

    ``feat=None`` skips the adapters (exact FL2VA) unless ``keep_graph``: with a
    frozen DiT the loss then has no ``grad_fn``, so training runs the adapters on
    null features with ``gain=0`` instead.
    """
    from echo_rw.h3_action import video_token_positions

    lt = int(packed["latent_t"])
    gain = 1.0
    if feat is None:
        if not keep_graph:
            dit._echo_eef_xa = None
            return None
        feat = null_features(lt)
        gain = 0.0
        ref_feats = None
    p = int(packed["latent_h_patched"]) * int(packed["latent_w_patched"])
    vpos = video_token_positions(packed).to(torch.long)
    if int(vpos.numel()) != lt * p:
        raise ValueError(f"video tokens {int(vpos.numel())} != latent_t*P {lt}*{p}")
    tokens = module.encoder(feat, lt, embodiment_id)
    payload = {"tokens": tokens, "vpos": vpos, "lt": lt, "p": p, "module": module, "gain": gain}
    if ref_feats:
        payload["refs"] = [module.encoder(f, lt, embodiment_id) for f in ref_feats]
    if diag:
        payload["diag"] = []
    dit._echo_eef_xa = payload
    return payload


def null_features(latent_t: int) -> dict[str, torch.Tensor]:
    r = RAW_PER_LATENT * int(latent_t)
    return {
        "dpos": torch.zeros(r, N_ARM, POS_DIM),
        "drot": torch.zeros(r, N_ARM, ROT_DIM),
        "vel": torch.zeros(r, N_ARM, VEL_DIM),
        "grip": torch.zeros(r, N_ARM, GRIP_DIM),
        "p0": torch.zeros(N_ARM, POS_DIM),
        "r0": torch.zeros(N_ARM, ROT_DIM),
        "mask": torch.zeros(N_ARM, 3, dtype=torch.bool),
    }


def pop_diag(dit: nn.Module) -> dict[str, float]:
    payload = getattr(dit, "_echo_eef_xa", None)
    vals = (payload or {}).get("diag")
    if not vals:
        return {}
    n = int(getattr(dit, "_echo_eef_xa_nblocks", 0) or len(vals))
    x = torch.stack(vals[:n]).float()
    payload["diag"] = None
    return {"xa_ratio": float(x.mean()), "xa_ratio_max": float(x.max())}


def eef_xa_features(eef: dict | None, latent_t: int, stats: EefStats) -> dict[str, torch.Tensor] | None:
    if eef is None:
        return None
    raw = eef_raw_features(eef, latent_t)
    if not bool(raw["mask"].any()):
        return None
    return stats.normalize(raw, group_key(eef))


def ac_energy_fraction(feat: dict[str, torch.Tensor]) -> float:
    """Share of time-varying energy in the per-frame channels (diagnostic)."""
    x = torch.cat([feat["dpos"], feat["drot"], feat["vel"], feat["grip"]], dim=-1).float()
    total = x.pow(2).mean()
    if float(total) <= 0:
        return 0.0
    ac = (x - x.mean(dim=0, keepdim=True)).pow(2).mean()
    return float(ac / total)


DIFF_MODES = ("none", "hold", "transplant")


class EefRefPool:
    """Per-(embodiment, frame) bank of EEF windows for transplant differential XA."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        raw = torch.load(self.path, map_location="cpu", weights_only=False)
        self.by_group = {str(k): list(v) for k, v in dict(raw).items()}

    def sample(self, eef: dict, *, n: int = 1, exclude_video: str | None = None, rng=None) -> list[dict]:
        import random

        key = group_key(eef)
        cands = list(self.by_group.get(key) or [])
        if exclude_video:
            cands = [c for c in cands if str(c.get("video") or "") != str(exclude_video)]
        if not cands or n <= 0:
            return []
        k = min(int(n), len(cands))
        if hasattr(rng, "choice") and not isinstance(rng, random.Random):
            idx = rng.choice(len(cands), size=k, replace=False)
            return [cands[int(i)] for i in idx]
        r = rng if isinstance(rng, random.Random) else random.Random()
        return r.sample(cands, k=k)


def diff_ref_eefs(
    eef: dict,
    mode: str,
    pool: EefRefPool | None = None,
    *,
    n_refs: int = 1,
    exclude_video: str | None = None,
    rng=None,
) -> list[dict]:
    """Reference EEFs for ``A(x,traj) - mean_r A(x,ref_r)``."""
    name = str(mode or "none").lower()
    if name in {"", "none", "off", "false", "0"}:
        return []
    if name == "hold":
        held = apply_eef_variant(eef, "hold")
        return [] if held is None else [held]
    if name == "transplant":
        if pool is None:
            raise ValueError("eef_xa_diff=transplant needs recipe.eef_ref_pool")
        others = pool.sample(eef, n=max(int(n_refs), 1), exclude_video=exclude_video, rng=rng)
        if not others:
            held = apply_eef_variant(eef, "hold")
            return [] if held is None else [held]
        return [transplant_motion(eef, o) for o in others]
    raise ValueError(f"eef_xa_diff must be one of {DIFF_MODES}, got {mode!r}")


def eef_xa_ref_feats(
    eef: dict,
    latent_t: int,
    stats: EefStats,
    mode: str,
    pool: EefRefPool | None = None,
    *,
    n_refs: int = 1,
    exclude_video: str | None = None,
    rng=None,
) -> list[dict[str, torch.Tensor]]:
    refs = diff_ref_eefs(eef, mode, pool, n_refs=n_refs, exclude_video=exclude_video, rng=rng)
    out = []
    for r in refs:
        f = eef_xa_features(r, latent_t, stats)
        if f is not None:
            out.append(f)
    return out


def xa_param_count(module: EefXAModule) -> int:
    return sum(p.numel() for p in module.parameters())


def describe(module: EefXAModule) -> str:
    n = xa_param_count(module)
    a = module.adapters[0] if len(module.adapters) else None
    dims = f"dim={a.heads * a.head_dim} heads={a.heads}" if a is not None else ""
    return f"EEF-XA blocks={len(module.adapters)} act_dim={module.encoder.dim} {dims} params={n / 1e6:.1f}M"


__all__ = [
    "DIFF_MODES",
    "EEF_XA_INJECT",
    "EefRefPool",
    "EefStats",
    "EefXAModule",
    "apply_eef_variant",
    "attach_eef_xa_blocks",
    "bind_eef_xa",
    "diff_ref_eefs",
    "eef_raw_features",
    "eef_xa_features",
    "eef_xa_ref_feats",
    "group_key",
    "null_features",
    "pop_diag",
    "transplant_motion",
    "window_index",
    "ac_energy_fraction",
    "describe",
]
