"""Traj-Ctrl: AC3D / ControlNet-lite branch for camera-frame trajectories.

Frozen DiT. Per latent frame, a small token set is encoded from the 26-d traj
features; the first ``n_active`` DiT blocks run video→traj cross-attention with
zero-init ``out`` (step 0 = FL2VA). Later blocks are untouched so appearance /
text pathways stay intact (AC3D's "inject early" finding).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from echo_rw.h3_traj import TRAJ_FEAT_DIM

TRAJ_CTRL_INJECT = "traj_ctrl"


class _RMS(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class TrajCtrlEncoder(nn.Module):
    """``[lt, in_dim]`` → ``[lt, n_tokens, act_dim]``."""

    def __init__(
        self,
        in_dim: int = TRAJ_FEAT_DIM,
        hidden: int = 512,
        act_dim: int = 512,
        n_tokens: int = 8,
        n_embodiments: int = 32,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.act_dim = int(act_dim)
        self.n_tokens = int(n_tokens)
        self.n_embodiments = int(n_embodiments)
        h = int(hidden)
        self.inp = nn.Linear(self.in_dim, h)
        self.mid = nn.Linear(h, h)
        self.embodiment = nn.Embedding(self.n_embodiments, h)
        nn.init.normal_(self.embodiment.weight, std=0.02)
        self.to_tokens = nn.Linear(h, self.n_tokens * self.act_dim)
        self.tok_type = nn.Parameter(torch.zeros(1, self.n_tokens, self.act_dim))
        nn.init.normal_(self.tok_type, std=0.02)
        self.norm = nn.LayerNorm(self.act_dim)
        self.null = nn.Parameter(torch.zeros(1, 1, self.act_dim))

    def forward(self, feat: torch.Tensor, embodiment_id=None) -> torch.Tensor:
        w = self.inp.weight
        feat = torch.as_tensor(feat).to(device=w.device, dtype=w.dtype)
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        z = F.silu(self.inp(feat))
        if embodiment_id is not None:
            eid = int(torch.as_tensor(embodiment_id).reshape(-1)[0])
            if 0 <= eid < self.n_embodiments:
                z = z + self.embodiment.weight[eid].to(dtype=z.dtype)
        z = F.silu(self.mid(z))
        tok = self.to_tokens(z).view(z.shape[0], self.n_tokens, self.act_dim)
        tok = tok + self.tok_type.to(dtype=tok.dtype)
        # Append a learned null token so drop/uncond can still keep graph via gain=0.
        null = self.null.to(dtype=tok.dtype).expand(tok.shape[0], -1, -1)
        return self.norm(torch.cat([tok, null], dim=1))


class TrajCtrlAdapter(nn.Module):
    """Video tokens of one latent frame attend to that frame's traj tokens."""

    def __init__(self, hidden: int, act_dim: int, dim: int = 512, heads: int = 8):
        super().__init__()
        if int(dim) % int(heads):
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

    def forward(self, xv: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """``xv [lt,P,D]``, ``act [lt,K,A]`` → residual ``[lt,P,D]``."""
        lt, p, _ = xv.shape
        dt = xv.dtype
        h = self.norm(xv)
        q = self.q_norm(
            F.linear(h, self.q.weight.to(dt)).view(lt, p, self.heads, self.head_dim).transpose(1, 2)
        )
        a = act.to(dtype=dt)
        k_len = a.shape[1]
        k = F.linear(a, self.k.weight.to(dt)).view(lt, k_len, self.heads, self.head_dim).transpose(1, 2)
        v = F.linear(a, self.v.weight.to(dt)).view(lt, k_len, self.heads, self.head_dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, self.k_norm(k), v)
        o = o.transpose(1, 2).reshape(lt, p, self.heads * self.head_dim)
        return F.linear(o, self.out.weight.to(dt))


def pack_read(attn: nn.Module, xv: torch.Tensor, act_h: torch.Tensor) -> torch.Tensor:
    """Per-frame read through the block's own ``qkv_proj`` / ``out_proj``.

    ``xv [lt,P,H]`` queries, ``act_h [lt,K,H]`` keys/values. Frame ``t`` cannot
    see frame ``t'``. Zero ``act_h`` with a bias-free projection is an exact
    zero residual, so step 0 matches FL2VA. LoRA on those projections trains
    the same weights the distilled self-attention uses.
    """
    lt, p, hidden = xv.shape
    k_len = int(act_h.shape[1])
    heads = int(attn.num_heads)
    head_dim = int(attn.head_dim)
    dt = xv.dtype
    act_h = act_h.to(dtype=dt)
    qkv_v = attn.qkv_proj(xv.reshape(lt * p, hidden)).view(lt, p, heads, 3, head_dim)
    q = attn.q_norm(qkv_v[:, :, :, 0, :]).permute(0, 2, 1, 3)
    qkv_a = attn.qkv_proj(act_h.reshape(lt * k_len, hidden)).view(lt, k_len, heads, 3, head_dim)
    k = attn.k_norm(qkv_a[:, :, :, 1, :]).permute(0, 2, 1, 3)
    v = qkv_a[:, :, :, 2, :].permute(0, 2, 1, 3)
    o = F.scaled_dot_product_attention(q, k, v)
    o = o.permute(0, 2, 1, 3).reshape(lt * p, heads * head_dim)
    return attn.out_proj(o).view(lt, p, hidden)


class TrajCtrlModule(nn.Module):
    """Encoder + adapters for the first ``n_active`` DiT blocks.

    ``pack=True`` skips the side adapters. Trajectory tokens are projected into
    the DiT hidden size with a zero-init linear and read by each block's own
    QKV (see ``pack_read``).
    """

    def __init__(
        self,
        n_active: int,
        hidden: int,
        in_dim: int = TRAJ_FEAT_DIM,
        act_dim: int = 512,
        dim: int = 512,
        heads: int = 8,
        n_tokens: int = 8,
        n_embodiments: int = 32,
        enc_hidden: int = 512,
        pack: bool = False,
    ):
        super().__init__()
        self.n_active = int(n_active)
        self.pack = bool(pack)
        self.encoder = TrajCtrlEncoder(
            in_dim=in_dim,
            hidden=enc_hidden,
            act_dim=act_dim,
            n_tokens=n_tokens,
            n_embodiments=n_embodiments,
        )
        if self.pack:
            self.to_dit = nn.Linear(self.encoder.act_dim, int(hidden), bias=False)
            nn.init.zeros_(self.to_dit.weight)
            self.adapters = nn.ModuleList()
        else:
            self.to_dit = None
            self.adapters = nn.ModuleList(
                [TrajCtrlAdapter(hidden, act_dim, dim, heads) for _ in range(self.n_active)]
            )

    @property
    def n_heads(self) -> int:
        return self.n_active if self.pack else len(self.adapters)


class _TrajCtrlBlockWrapper(nn.Module):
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
        payload = getattr(host, "_echo_traj_ctrl", None)
        if payload is None:
            return out
        idx = self.block_index
        n_active = int(payload.get("n_active") or 0)
        if idx >= n_active:
            return out
        # Drop sets gain=0, but every rank must still run the read. Skipping it
        # on only the dropped ranks desynchronizes ZeRO allgather on qkv_proj
        # and the first grad allreduce times out.
        gain = float(payload.get("gain", 1.0))
        vpos = payload["vpos"].to(out.device)
        lt, p = int(payload["lt"]), int(payload["p"])
        xv = out.index_select(0, vpos).view(lt, p, out.shape[-1])
        if payload.get("pack"):
            act_h = payload["hidden_tokens"].to(device=out.device, dtype=out.dtype)
            attn = self.inner.attn

            def _read(video, action):
                return pack_read(attn, video, action)

            if torch.is_grad_enabled() and (xv.requires_grad or act_h.requires_grad):
                delta = grad_checkpoint(_read, xv, act_h, use_reentrant=False)
            else:
                delta = pack_read(attn, xv, act_h)
        else:
            delta = payload["module"].adapters[idx](xv, payload["tokens"])
        if gain != 1.0:
            delta = delta * gain
        diag = payload.get("diag")
        if diag is not None:
            with torch.no_grad():
                diag.append(
                    delta.float().pow(2).mean().sqrt()
                    / xv.float().pow(2).mean().sqrt().clamp(min=1e-6)
                )
        return out.index_add(0, vpos, delta.reshape(-1, out.shape[-1]).to(out.dtype))


def attach_traj_ctrl_blocks(dit: nn.Module) -> int:
    if getattr(dit, "_echo_traj_ctrl_hooked", False):
        return int(getattr(dit, "_echo_traj_ctrl_nblocks", 0) or 0)
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise RuntimeError("DiT has no blocks; cannot attach traj_ctrl")
    dit.blocks = nn.ModuleList(_TrajCtrlBlockWrapper(b, dit, i) for i, b in enumerate(blocks))
    dit._echo_traj_ctrl_hooked = True
    dit._echo_traj_ctrl_nblocks = len(dit.blocks)
    dit._echo_traj_ctrl = None
    dit._echo_action_hooked = True
    return len(dit.blocks)


def bind_traj_ctrl(
    dit: nn.Module,
    module: TrajCtrlModule,
    packed: dict,
    feat: torch.Tensor | None,
    *,
    embodiment_id=None,
    keep_graph: bool = False,
    diag: bool = False,
) -> dict | None:
    """Encode traj tokens for the next DiT forward.

    ``feat=None`` with ``keep_graph`` runs adapters on zeros at ``gain=0`` so the
    frozen DiT still exposes a ``grad_fn`` through the zero-init path.
    """
    from echo_rw.h3_action import video_token_positions

    lt = int(packed["latent_t"])
    gain = 1.0
    if feat is None:
        if not keep_graph:
            dit._echo_traj_ctrl = None
            return None
        feat = torch.zeros(lt, int(module.encoder.in_dim), dtype=torch.float32)
        gain = 0.0
    p = int(packed["latent_h_patched"]) * int(packed["latent_w_patched"])
    vpos = video_token_positions(packed).to(torch.long)
    if int(vpos.numel()) != lt * p:
        raise ValueError(f"video tokens {int(vpos.numel())} != latent_t*P {lt}*{p}")
    tokens = module.encoder(feat, embodiment_id)
    payload = {
        "tokens": tokens,
        "vpos": vpos,
        "lt": lt,
        "p": p,
        "module": module,
        "gain": gain,
        "n_active": int(module.n_active),
        "pack": bool(module.pack),
    }
    if module.pack:
        # Zero-init to_dit ⇒ hidden tokens are 0 ⇒ pack_read residual is 0.
        payload["hidden_tokens"] = module.to_dit(tokens)
    if diag:
        payload["diag"] = []
    dit._echo_traj_ctrl = payload
    return payload


def pop_diag(dit: nn.Module) -> dict[str, float]:
    payload = getattr(dit, "_echo_traj_ctrl", None)
    vals = (payload or {}).get("diag")
    if not vals:
        return {}
    x = torch.stack(vals).float()
    return {
        "xa_ratio": float(x.mean()),
        "xa_ratio_max": float(x.max()),
        "xa_n": float(x.numel()),
    }


def to_dit_rms(module: TrajCtrlModule | None) -> float:
    """RMS of pack-path ``to_dit`` weights (gate openness). 0 if non-pack / missing."""
    if module is None:
        return 0.0
    td = getattr(module, "to_dit", None)
    w = getattr(td, "weight", None) if td is not None else None
    if w is None:
        return 0.0
    return float(w.detach().float().pow(2).mean().sqrt())


def describe(module: TrajCtrlModule) -> str:
    n = sum(p.numel() for p in module.parameters())
    kind = "traj_pack" if module.pack else "traj_ctrl"
    return (
        f"{kind} n_active={module.n_active} tokens={module.encoder.n_tokens} "
        f"act={module.encoder.act_dim} params={n / 1e6:.1f}M"
    )
