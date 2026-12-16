"""Eager student-only fine-attention bridge, not the full FastVideo H3 backend.

Loads one hash-pinned official source file without importing either package
initializer or registering custom ops. Callers supply already tile-ordered,
padded BHSD BF16 tensors and an explicit tile64 mask. The local h3_vsa_adapter
preserves native packing/RoPE and implements detached block-mean top-k.
A learned coarse-output compression gate is not implemented or claimed.
No weights, FSDP shim, torch monkeypatch or global role override is used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import types

import torch

REVISION = "866a3cdb91a85aef8561847365fc8564add9e4c8"
SOURCE_BLOB = "22d0b13e57f885b3bcadafbc6a03a33ec90df50f"
SOURCE_RELATIVE = "fastvideo-kernel/python/fastvideo_kernel/triton_kernels/block_sparse_attn_triton.py"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "FastVideo-vsa-h200"


@lru_cache(maxsize=2)
def load_official_triton(root: str = str(DEFAULT_ROOT)) -> types.ModuleType:
    """Verify source identity before executing it; never fetch Git blobs."""
    root_path = Path(root).resolve()
    head = subprocess.run(["git", "-C", str(root_path), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    if head != REVISION:
        raise ValueError("FastVideo revision mismatch; isolated source left untouched")
    source = root_path / SOURCE_RELATIVE
    data = source.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != SOURCE_BLOB:
        raise ValueError("official Triton source blob mismatch; refusing modified source")
    spec = importlib.util.spec_from_file_location("echo_h3_official_triton_diagnostic", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("triton_block_sparse_attn_forward", "triton_block_sparse_attn_backward"):
        if not callable(getattr(module, name, None)):
            raise ImportError(f"official entry missing: {name}")
    return module


@dataclass(frozen=True)
class Tile64Metadata:
    """Immutable CPU plan; both forward and transposed backward adjacency."""
    batch: int
    heads: int
    q_blocks: int
    kv_blocks: int
    rows: tuple[tuple[int, ...], ...]
    variable_block_sizes: tuple[int, ...]

    @classmethod
    def from_block_mask(cls, mask: torch.Tensor, variable_block_sizes: tuple[int, ...]):
        if mask.device.type != "cpu" or mask.dtype != torch.bool or mask.ndim != 4:
            raise ValueError("mask must be CPU bool [B,H,Q_blocks,KV_blocks]")
        if any(d <= 0 for d in mask.shape) or mask.numel() > 1_048_576:
            raise ValueError("nonempty, diagnostic-sized tile mask required")
        rows = tuple(tuple(row.nonzero().flatten().tolist())
                     for row in mask.reshape(-1, mask.shape[-1]))
        result = cls(*mask.shape, rows, tuple(variable_block_sizes))
        result.validate()
        return result

    def validate(self):
        dims = (self.batch, self.heads, self.q_blocks, self.kv_blocks)
        if any(type(d) is not int or d <= 0 for d in dims):
            raise ValueError("positive integer metadata dimensions required")
        if self.batch * self.heads * self.q_blocks * self.kv_blocks > 1_048_576:
            raise ValueError("metadata exceeds diagnostic bridge limit")
        if len(self.rows) != self.batch * self.heads * self.q_blocks:
            raise ValueError("query adjacency shape mismatch")
        if len(self.variable_block_sizes) != self.kv_blocks or any(
                type(n) is not int or not 1 <= n <= 64 for n in self.variable_block_sizes):
            raise ValueError("one valid size in [1,64] per KV tile required; tile128 forbidden")
        for row in self.rows:
            if not row or any(type(i) is not int or not 0 <= i < self.kv_blocks for i in row):
                raise ValueError("each query tile needs at least one in-range KV tile")
            if len(set(row)) != len(row):
                raise ValueError("duplicate KV tile would change softmax")

    def tensors(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
        """Compact adjacency with -1 unused slots; empty inverse rows are valid."""
        self.validate()
        inverse = [[] for _ in range(self.batch * self.heads * self.kv_blocks)]
        for row_number, row in enumerate(self.rows):
            bh, query = divmod(row_number, self.q_blocks)
            for key in row:
                inverse[bh * self.kv_blocks + key].append(query)

        def compact(rows, blocks):
            width = max(1, max(map(len, rows)))
            indices = torch.full((len(rows), width), -1, dtype=torch.int32)
            counts = torch.tensor([len(row) for row in rows], dtype=torch.int32)
            for i, row in enumerate(rows):
                indices[i, :len(row)] = torch.tensor(row, dtype=torch.int32)
            return (indices.view(self.batch, self.heads, blocks, width).to(device),
                    counts.view(self.batch, self.heads, blocks).to(device))

        return (*compact(self.rows, self.q_blocks), *compact(inverse, self.kv_blocks),
                torch.tensor(self.variable_block_sizes, dtype=torch.int32, device=device))


@dataclass(frozen=True)
class DeviceTile64Metadata:
    """Production-sized adjacency built on device by the local adapter.

    Unlike the CPU diagnostic plan, this does not round-trip masks to CPU.
    Factory construction guarantees index/count values; validate checks layout.
    """
    batch: int
    heads: int
    q_blocks: int
    kv_blocks: int
    adjacency: tuple[torch.Tensor, ...]

    def validate(self):
        qi, qn, ki, kn, sizes = self.adjacency
        if (qi.shape[:3] != (self.batch, self.heads, self.q_blocks)
                or ki.shape[:3] != (self.batch, self.heads, self.kv_blocks)
                or qn.shape != qi.shape[:3] or kn.shape != ki.shape[:3]
                or sizes.shape != (self.kv_blocks,)
                or qi.ndim != 4 or ki.ndim != 4
                or qi.shape[-1] < 1 or ki.shape[-1] < 1):
            raise ValueError("device tile64 adjacency layout mismatch")
        if any(t.dtype != torch.int32 or not t.is_contiguous() or t.device != qi.device
               for t in self.adjacency):
            raise ValueError("device adjacency requires contiguous colocated int32")

    def tensors(self, device):
        self.validate()
        if self.adjacency[0].device != torch.device(device):
            raise ValueError("metadata and attention must share device")
        return self.adjacency


def validate_inputs(q, k, v, metadata: Tile64Metadata, role: str):
    if role != "student":
        raise ValueError("Triton diagnostic bridge is student-only; teacher/fake must stay dense")
    metadata.validate()
    if any(t.ndim != 4 or t.dtype != torch.bfloat16 or not t.is_cuda for t in (q, k, v)):
        raise ValueError("official fine kernel requires CUDA BF16 BHSD tensors")
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Q/K/V batch, heads, head_dim or KV shape mismatch")
    if any(t.device != q.device for t in (k, v)):
        raise ValueError("Q/K/V must be on the same device")
    if q.shape[-1] not in (64, 128):
        raise ValueError("diagnostic bridge supports head_dim 64/128 only")
    if (tuple(q.shape[:3]) != (metadata.batch, metadata.heads, metadata.q_blocks * 64)
            or k.shape[2] != metadata.kv_blocks * 64):
        raise ValueError("BHSD lengths must match tile64 metadata including zero-padded rows")


class _StudentFineAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, metadata, module):
        q, k, v = (t.contiguous() for t in (q, k, v))
        q2k, qnum, k2q, knum, sizes = metadata.tensors(q.device)
        out, lse = module.triton_block_sparse_attn_forward(q, k, v, q2k, qnum, sizes)
        ctx.module = module
        ctx.save_for_backward(q, k, v, out, lse, q2k, qnum, k2q, knum, sizes)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out, grad_lse):
        q, k, v, out, lse, q2k, qnum, k2q, knum, sizes = ctx.saved_tensors
        dq, dk, dv = ctx.module.triton_block_sparse_attn_backward(
            grad_out.contiguous(), q, k, v, out, lse, q2k, qnum, k2q, knum, sizes)
        return dq, dk, dv, None, None


def student_triton_attention(q, k, v, metadata: Tile64Metadata, *, role: str = "student",
                             fastvideo_root: Path = DEFAULT_ROOT):
    """Return (fine output, log2 LSE). Eager first-order autograd only.

    Padded queries are not real model tokens: callers must untile/discard them.
    KV padding is masked by variable_block_sizes. The model adapter supplies
    per-segment padding and discards query padding before the native out_proj.
    """
    validate_inputs(q, k, v, metadata, role)
    module = load_official_triton(str(Path(fastvideo_root).resolve()))
    if module.triton.__version__.startswith("3.1.") and os.environ.get("DISABLE_MMA_V3") != "1":
        raise RuntimeError("Triton3.1/sm90 diagnostic requires DISABLE_MMA_V3=1 before JIT; use setup --gpu-smoke")
    return _StudentFineAttention.apply(q, k, v, metadata, module)
