"""Muon (Keller Jordan) + AdamW hybrid for H3 LoRA / action-embed training.

2D matrices (LoRA A/B, spatial ``proj``) → Muon (momentum + Newton–Schulz).
1D / scalar / tiny tensors → AdamW. Single ``Optimizer`` so Accelerate/DeepSpeed
ZeRO-2 can wrap it.

  train:
    optimizer: muon   # adamw | muon | adamw_b095
    muon_lr_mult: 10  # muon_group_lr = group_base_lr * mult
    muon_momentum: 0.95
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalize a 2D update (Keller Jordan / Moonlight NS5)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(dtype=torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(int(steps)):
        aa = x @ x.T
        bb = b * aa + c * aa @ aa
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


def _is_muon_param(p: torch.Tensor, *, min_dim: int = 2) -> bool:
    if p.ndim < 2:
        return False
    # Skip tiny vectors disguised as 2D (e.g. [1, H]).
    if min(p.shape) < int(min_dim):
        return False
    return True


class MuonAdamW(Optimizer):
    """Per-group ``algo``: ``muon`` | ``adamw``."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        algo: str = "adamw",
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            algo=str(algo).lower(),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            algo = str(group.get("algo") or "adamw").lower()
            if algo == "muon":
                self._step_muon(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_muon(self, group: dict) -> None:
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        wd = float(group["weight_decay"])
        ns = int(group["ns_steps"])
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            if g.ndim < 2:
                # Fallback (shouldn't be in muon group).
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(g, alpha=-lr)
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g)
            upd = g.add(buf, alpha=momentum) if group["nesterov"] else buf
            upd = zeropower_via_newtonschulz5(upd, steps=ns)
            scale = (max(1.0, float(upd.size(-2)) / float(upd.size(-1)))) ** 0.5
            upd = upd.float() * scale
            if wd:
                p.mul_(1 - lr * wd)
            p.add_(upd.to(dtype=p.dtype), alpha=-lr)

    def _step_adamw(self, group: dict) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            bias1 = 1 - beta1 ** state["step"]
            bias2 = 1 - beta2 ** state["step"]
            denom = (exp_avg_sq.sqrt() / (bias2**0.5)).add_(eps)
            step_size = lr / bias1
            if wd:
                p.mul_(1 - lr * wd)
            p.addcdiv_(exp_avg, denom, value=-step_size)


def split_muon_adamw_groups(
    param_groups: list[dict[str, Any]],
    *,
    muon_lr_mult: float = 10.0,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
) -> list[dict[str, Any]]:
    """Expand H3 lr groups into muon (2D) + adamw (rest) subgroups."""
    out: list[dict[str, Any]] = []
    for g in param_groups:
        params: Iterable[torch.nn.Parameter] = list(g["params"])
        muon_p = [p for p in params if p.requires_grad and _is_muon_param(p)]
        adam_p = [p for p in params if p.requires_grad and p not in set(muon_p)]
        base_lr = float(g.get("lr") or g.get("base_lr") or 1e-4)
        wd = float(g.get("weight_decay", 0.0))
        if muon_p:
            out.append(
                {
                    "params": muon_p,
                    "lr": base_lr * float(muon_lr_mult),
                    "base_lr": base_lr * float(muon_lr_mult),
                    "weight_decay": wd,
                    "algo": "muon",
                    "momentum": float(momentum),
                    "nesterov": True,
                    "ns_steps": 5,
                    "betas": betas,
                    "eps": 1e-8,
                }
            )
        if adam_p:
            out.append(
                {
                    "params": adam_p,
                    "lr": base_lr,
                    "base_lr": base_lr,
                    "weight_decay": wd,
                    "algo": "adamw",
                    "momentum": float(momentum),
                    "nesterov": True,
                    "ns_steps": 5,
                    "betas": betas,
                    "eps": 1e-8,
                }
            )
    if not out:
        raise RuntimeError("no trainable params for MuonAdamW")
    return out


def build_h3_optimizer(
    param_groups: list[dict[str, Any]],
    *,
    name: str = "adamw",
    weight_decay: float = 0.0,
    muon_lr_mult: float = 10.0,
    muon_momentum: float = 0.95,
    adamw_betas: tuple[float, float] = (0.9, 0.95),
) -> Optimizer:
    name = str(name or "adamw").lower()
    if name in {"adamw", "adam", "adamw_default"}:
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay, betas=(0.9, 0.999))
    if name in {"adamw_b095", "adamw095", "adamw_beta095"}:
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay, betas=(0.9, 0.95))
    if name in {"muon", "muon_adamw", "muon+adamw"}:
        groups = []
        for g in param_groups:
            gg = dict(g)
            gg.setdefault("weight_decay", weight_decay)
            groups.append(gg)
        return MuonAdamW(
            split_muon_adamw_groups(
                groups, muon_lr_mult=muon_lr_mult, momentum=muon_momentum, betas=adamw_betas
            ),
            weight_decay=weight_decay,
            momentum=muon_momentum,
            betas=adamw_betas,
        )
    raise ValueError(f"unknown train.optimizer={name!r} (adamw|adamw_b095|muon)")
