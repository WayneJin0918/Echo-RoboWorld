"""Inference-only, condition-aware middle-block residual cache for H3.

The original DiT/model_fn still packs references, embeds spatial control and
produces video/audio outputs. Temporary forward interceptors split both CFG
branches at block 4 before making a *joint* refresh decision. They are removed
on exit, including when sampling raises. Nothing is cached across samples.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Callable

import torch


class _PrefixReady(Exception):
    pass


class H3DBCache(AbstractContextManager):
    def __init__(self, dit, packed, threshold: float = 0.05, log: bool = True):
        if not 0.0 <= threshold <= 0.05:
            raise ValueError("DBCache threshold must be in [0, 0.05]; do not loosen the safety gate")
        if len(dit.blocks) <= 8:
            raise ValueError("DBCache needs more than eight DiT blocks")
        self.dit = dit
        self.threshold = threshold
        self.log = log
        self.end = len(dit.blocks) - 4
        self.video_pos = packed.get("img_pos")
        if self.video_pos is not None:
            self.video_pos = self.video_pos[int(packed.get("cond_rows", 0)):].long()
        self.cache = {}
        self.live = {}
        self.history = []
        self.previous_reuse = False
        self.branch = "cond"
        self.phase = "full"
        self.heat_pos = None
        self.heat_weight = None
        self._restores = []

    def _replace(self, obj, name, replacement):
        self._restores.append((obj, name, name in obj.__dict__, obj.__dict__.get(name)))
        setattr(obj, name, replacement)

    def __enter__(self):
        original_embed = self.dit._embed

        def embed(*args, **kwargs):
            if self.phase in {"resume_full", "resume_reuse"}:
                live = self.live[self.branch]
                return live["prefix"], live["t_emb"]
            embeddings, t_emb = original_embed(*args, **kwargs)
            self.live[self.branch] = {"input": embeddings, "t_emb": t_emb}
            # Spatial control rows are fixed, but native EefSpatialModule's
            # alignment stats can adapt during sampling. Monitor the *actual*
            # projected control separately so a background-dominated residual
            # cannot hide a change in hand conditioning.
            payload = getattr(self.dit, "_echo_spatial", None)
            if payload is not None and not payload.get("gain0"):
                mod = payload["module"]
                w = mod.proj.weight
                rows = payload["rows"].to(device=w.device, dtype=w.dtype)
                mean = mod.c_mean.to(device=w.device, dtype=w.dtype)
                std = mod.c_var.clamp(min=1e-4).sqrt().to(device=w.device, dtype=w.dtype)
                self.live[self.branch]["control"] = (
                    mod.alpha.to(dtype=w.dtype) * float(mod.residual_scale) * mod.proj((rows - mean) / std)
                ).detach()
            return embeddings, t_emb

        self._replace(self.dit, "_embed", embed)
        for index, block in enumerate(self.dit.blocks):
            original_forward = block.forward

            def forward(x, _index=index, _original=original_forward, **kwargs):
                live = self.live[self.branch]
                if _index < 4 and self.phase.startswith("resume"):
                    return x
                if _index == 4:
                    if self.phase == "prefix":
                        raise _PrefixReady()
                    if self.phase in {"reuse", "resume_reuse"}:
                        return x + self.cache[self.branch]["middle"]
                if 4 < _index < self.end and self.phase in {"reuse", "resume_reuse"}:
                    return x
                result = _original(x, **kwargs)
                if _index == 3:
                    live["prefix"] = result
                    live["early"] = result - live.pop("input")
                if _index == self.end - 1:
                    live["middle"] = result - live["prefix"]
                return result

            self._replace(block, "forward", forward)
        return self

    def __exit__(self, *exc):
        for obj, name, existed, value in reversed(self._restores):
            if existed:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self._restores.clear()
        self.cache.clear()
        self.live.clear()
        return False

    def _relative_change(self, current, previous):
        if current.shape != previous.shape:
            return {"all": float("inf")}
        # FP32 subtraction/reduction, but keep large cached activations in bf16.
        a, b = current.float(), previous.float()
        delta = (a - b).abs()
        denom = b.abs()
        ratios = {"all": float(delta.mean() / denom.mean().clamp_min(1e-6))}
        if self.video_pos is not None:
            pos = self.video_pos.to(a.device)
            ratios["video"] = float(delta.index_select(0, pos).mean() /
                                    denom.index_select(0, pos).mean().clamp_min(1e-6))
        if self.heat_pos is not None:
            pos = self.heat_pos.to(a.device)
            weight = self.heat_weight.to(a.device).view(-1, 1)
            ratios["eef"] = float((delta.index_select(0, pos) * weight).sum() /
                                  (denom.index_select(0, pos) * weight).sum().clamp_min(1e-6))
        return ratios

    def evaluate(self, step: int, total: int, model_fn: Callable, bind=None, cfg=True):
        if torch.is_grad_enabled():
            raise RuntimeError("H3DBCache is inference-only; use torch.no_grad()")
        branches = [("cond", False), ("uncond", True)] if cfg else [("cond", False)]
        forced = step < 4 or step >= total - 4
        eligible = not forced and not self.previous_reuse and all(b in self.cache for b, _ in branches)
        self.live.clear()
        self.heat_pos = self.heat_weight = None
        changes = {}
        if eligible:
            for branch, drop in branches:
                self.branch, self.phase = branch, "prefix"
                if bind is not None:
                    bind(drop=drop)
                if not drop:
                    payload = getattr(self.dit, "_echo_spatial", None)
                    if payload is not None and not payload.get("gain0"):
                        rows = payload["rows"]
                        weights = rows[:, 0].abs() + rows[:, 3].abs()
                        mask = weights > 1e-6
                        if bool(mask.any()):
                            self.heat_pos = payload["vpos"].view(-1)[mask]
                            self.heat_weight = weights[mask]
                try:
                    model_fn()
                except _PrefixReady:
                    pass
                else:
                    raise RuntimeError("DiT did not reach the DBCache prefix boundary")
                changes[branch] = self._relative_change(self.live[branch]["early"], self.cache[branch]["early"])
                control = self.live[branch].get("control")
                previous_control = self.cache[branch].get("control")
                if control is not None and previous_control is not None:
                    changes[branch]["control"] = float((control.float() - previous_control.float()).abs().mean() /
                                                       previous_control.float().abs().mean().clamp_min(1e-6))
                elif (control is None) != (previous_control is None):
                    changes[branch]["control"] = float("inf")
        reuse = eligible and all(value < self.threshold for metrics in changes.values() for value in metrics.values())
        outputs = []
        for branch, drop in branches:
            self.branch = branch
            self.phase = ("resume_reuse" if reuse else "resume_full") if eligible else "full"
            if bind is not None:
                bind(drop=drop)
            outputs.append(model_fn())
            if not reuse:
                live = self.live[branch]
                self.cache[branch] = {"early": live["early"].detach(), "middle": live["middle"].detach()}
                if "control" in live:
                    self.cache[branch]["control"] = live["control"]
        self.previous_reuse = bool(reuse)
        reason = "threshold" if eligible else ("warmup/tail" if forced else "reuse-limit/empty")
        event = {"step": step + 1, "total": total, "reuse": bool(reuse), "reason": reason, "changes": changes}
        self.history.append(event)
        if self.log:
            details = " ".join(f"{b}.{k}={v:.5f}" for b, metrics in changes.items() for k, v in metrics.items())
            print(f"[h3-dbcache] {step + 1:02d}/{total} {'REUSE' if reuse else 'COMPUTE'} {reason} {details}", flush=True)
        self.live.clear()
        return outputs

    def stats(self):
        hits = sum(event["reuse"] for event in self.history)
        return {"steps": len(self.history), "hits": hits, "hit_rate": hits / max(len(self.history), 1),
                "threshold": self.threshold, "front_blocks": 4, "back_blocks": 4,
                "max_consecutive_reuse": 1, "history": self.history}
