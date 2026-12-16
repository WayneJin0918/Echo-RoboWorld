"""Local MiniMaxH3DiT student-only tile64 VSA reduction adapter.

Native EEF early fusion, QKV projections, RMSNorm, RoPE, out_proj and packed
segment boundaries are preserved. Detached block-mean QK scores choose top-k
KV tiles; gradients flow through the selected fine attention, not selection.
Sparsity=0 traverses all tiles via Triton (no speedup claimed). No learned
compression/coarse-output gate and no official FastVideo model/FSDP shim.
Patching is per attention INSTANCE, never a global torch/diffsynth override.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from echo_rw.h3_vsa_triton_student import (
    DEFAULT_ROOT, DeviceTile64Metadata, student_triton_attention,
)


@torch.no_grad()
def reduction_plan(q, k, valid_tokens: int, sparsity: float):
    """BHSD padded self-attention -> GPU forward/inverse compact adjacency."""
    if not math.isfinite(sparsity) or not 0 <= sparsity < 1:
        raise ValueError("VSA sparsity must be finite in [0,1)")
    b, h, length, dim = q.shape
    if k.shape != q.shape or length % 64 or not 0 < valid_tokens <= length:
        raise ValueError("tile64 self-attention and valid token count required")
    blocks = length // 64
    keep = max(1, math.ceil(blocks * (1 - sparsity)))
    sizes = torch.full((blocks,), 64, dtype=torch.int32, device=q.device)
    sizes[-1] = valid_tokens - 64 * (blocks - 1)
    if keep == blocks:
        qi = torch.arange(blocks, dtype=torch.int32, device=q.device).view(1, 1, 1, blocks)
        qi = qi.expand(b, h, blocks, blocks).contiguous()
        ki = qi.clone()
        qn = torch.full((b, h, blocks), blocks, dtype=torch.int32, device=q.device)
        kn = qn.clone()
    else:
        # Count-normalized means exclude padded K/Q rows. Selection is a
        # discrete, stop-gradient operation, as with ordinary top-k VSA.
        denom = sizes.float().view(1, 1, blocks, 1)
        qm = q.float().reshape(b, h, blocks, 64, dim).sum(-2) / denom
        km = k.float().reshape(b, h, blocks, 64, dim).sum(-2) / denom
        scores = (qm @ km.transpose(-2, -1)) / math.sqrt(dim)
        qi = scores.topk(keep, dim=-1).indices.sort(-1).values.to(torch.int32).contiguous()
        qn = torch.full((b, h, blocks), keep, dtype=torch.int32, device=q.device)
        mask = torch.zeros((b, h, blocks, blocks), dtype=torch.bool, device=q.device)
        mask.scatter_(-1, qi.long(), True)
        inverse = mask.transpose(-2, -1)
        kn = inverse.sum(-1, dtype=torch.int32).contiguous()
        # Valid query IDs sort to the front; unused inverse slots stay -1.
        query = torch.arange(blocks, device=q.device).view(1, 1, 1, blocks)
        ids = torch.where(inverse, query, blocks).sort(-1).values
        ki = torch.where(ids < blocks, ids, -1).to(torch.int32).contiguous()
    return DeviceTile64Metadata(b, h, blocks, blocks, (qi, qn, ki, kn, sizes))


@dataclass
class StudentVSAAdapter:
    attention: object
    sparsity: float
    fastvideo_root: Path
    role: str = "teacher"
    calls: dict = field(default_factory=lambda: {"student_triton": 0, "dense": 0, "reduced": 0})
    last_reduction: dict = field(default_factory=dict)

    def __post_init__(self):
        self.dense_forward = self.attention.forward

    def forward(self, x, *, rope_freqs, cu_seqlens, max_seqlen=None):
        if self.role != "student":
            self.calls["dense"] += 1
            return self.dense_forward(x, rope_freqs=rope_freqs,
                                      cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        from diffsynth.models.minimax_h3_dit import _apply_rope
        a = self.attention
        total = x.shape[0]
        qkv = a.qkv_proj(x).view(total, a.num_heads, 3, a.head_dim)
        q = a.q_norm(qkv[:, :, 0, :])
        k = a.k_norm(qkv[:, :, 1, :])
        v = qkv[:, :, 2, :]
        if rope_freqs is not None:
            q, k = _apply_rope(q, rope_freqs), _apply_rope(k, rope_freqs)
        bounds = cu_seqlens.tolist()
        if not bounds or bounds[0] != 0 or bounds[-1] != total or any(
                s > e for s, e in zip(bounds[:-1], bounds[1:])):
            raise ValueError("packed cu_seqlens must cover all tokens in order")
        outputs = []
        for start, stop in zip(bounds[:-1], bounds[1:]):
            count = stop - start
            if count == 0:
                continue
            padding = (-count) % 64
            sq, sk, sv = (F.pad(t[start:stop].transpose(0, 1).unsqueeze(0),
                                (0, 0, 0, padding)).contiguous() for t in (q, k, v))
            plan = reduction_plan(sq, sk, count, self.sparsity)
            out, _ = student_triton_attention(sq, sk, sv, plan, role=self.role,
                                               fastvideo_root=self.fastvideo_root)
            self.calls["student_triton"] += 1
            self.last_reduction = dict(tokens=count, blocks=plan.q_blocks,
                kept_per_query=plan.adjacency[0].shape[-1], sparsity=self.sparsity,
                tile_size=64, selector="detached_block_mean_qk_topk")
            if plan.adjacency[0].shape[-1] < plan.q_blocks:
                self.calls["reduced"] += 1
            outputs.append(out[0, :, :count].transpose(0, 1))
        merged = torch.cat(outputs, dim=0).reshape(total, a.num_heads * a.head_dim)
        return a.out_proj(merged)


def attach_student_vsa(dit, *, sparsity=0.0, tile_size=64, fastvideo_root=DEFAULT_ROOT):
    if tile_size != 64 or not math.isfinite(sparsity) or not 0 <= sparsity < 1:
        raise ValueError("local student VSA requires tile64 / sparsity in [0,1)")
    if getattr(dit, "_echo_vsa_adapters", None) is not None:
        raise ValueError("student VSA already attached")
    adapters = []
    for block in dit.blocks:
        a = block.attn
        if a.head_dim not in (64, 128) or any(not hasattr(a, name) for name in (
                "qkv_proj", "q_norm", "k_norm", "out_proj")):
            raise ValueError("unsupported MiniMaxH3DiT native attention layout")
        adapter = StudentVSAAdapter(a, sparsity, Path(fastvideo_root).resolve())
        a.forward = adapter.forward
        adapters.append(adapter)
    if not adapters:
        raise ValueError("MiniMaxH3DiT main blocks required")
    dit._echo_vsa_adapters = tuple(adapters)
    return tuple(adapters)
