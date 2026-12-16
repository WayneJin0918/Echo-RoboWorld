"""Omni-world / NanoWM conventions, implemented on the small Echo model.

Copy the *rules*, not LTX-22B or SpatialVid UCPE / WASD weights.
"""

from __future__ import annotations

import torch.nn as nn


def freeze_backbone(model: nn.Module) -> int:
    n = 0
    for name, param in model.named_parameters():
        if "action_embedder" in name:
            param.requires_grad = True
            continue
        param.requires_grad = False
        n += 1
    return n


def zero_init_action(model: nn.Module) -> int:
    n = 0
    embedder = getattr(model, "action_embedder", None)
    if embedder is None:
        return 0
    last = embedder.mlp[-1]
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)
    n += 1
    return n


def drop_actions(action, prob: float):
    """Zero a fraction of batch items (action CFG / Omni action_cond_drop)."""
    if prob <= 0 or action is None:
        return action
    drop = action.new_empty(action.shape[0]).uniform_() < prob
    if not drop.any():
        return action
    action = action.clone()
    action[drop] = 0
    return action
