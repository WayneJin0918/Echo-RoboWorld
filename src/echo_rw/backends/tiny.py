from __future__ import annotations

from typing import Any

import torch

from echo_rw.flow import flow_loss, flow_mix, flow_sample
from echo_rw.model import EchoVideoWM
from echo_rw.recipe import drop_actions, freeze_backbone, zero_init_action


class TinyBackend:
    def __init__(self, model: EchoVideoWM, opt, cfg: dict, device: str):
        self.model = model
        self.opt = opt
        self.cfg = cfg
        self.device = device
        self.n_context = int(cfg["model"].get("n_context_frames", 1))
        self.drop_p = float(cfg.get("recipe", {}).get("action_cond_drop_prob", 0.0))
        self.max_grad_norm = float(cfg["train"].get("max_grad_norm", 1.0))
        self.sample_steps = int(cfg.get("eval", {}).get("sample_steps", 8))

    @classmethod
    def build(cls, cfg: dict, device: str) -> "TinyBackend":
        model = EchoVideoWM(
            image_size=int(cfg["model"]["image_size"]),
            patch_size=int(cfg["model"]["patch_size"]),
            hidden_size=int(cfg["model"]["hidden_size"]),
            depth=int(cfg["model"]["depth"]),
            num_heads=int(cfg["model"]["num_heads"]),
            num_frames=int(cfg["model"]["num_frames"]),
            action_dim=int(cfg["model"]["action_dim"]),
        ).to(device)
        recipe = cfg.get("recipe", {})
        if recipe.get("zero_init_action"):
            zero_init_action(model)
        if recipe.get("freeze_backbone"):
            freeze_backbone(model)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]), weight_decay=0.01)
        return cls(model, opt, cfg, device)

    def train_step(self, batch: dict[str, torch.Tensor]) -> float:
        self.model.train()
        video = batch["video"].to(self.device)
        action = drop_actions(batch["action"].to(self.device), self.drop_p)
        x_t, t, target = flow_mix(video, n_context=self.n_context)
        pred = self.model(x_t, t, action)
        loss = flow_loss(pred, target, n_context=self.n_context)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.max_grad_norm,
        )
        self.opt.step()
        return float(loss.detach())

    @torch.no_grad()
    def sample(self, video: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        return flow_sample(
            self.model,
            video.to(self.device),
            action.to(self.device),
            n_context=self.n_context,
            steps=self.sample_steps,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "backend": "tiny"}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
