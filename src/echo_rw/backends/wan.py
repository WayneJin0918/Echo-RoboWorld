"""Wan 2.2 TI2V-5B LoRA backend via DiffSynth. Does not exec OpenWAM/Omni main.py.

Needs:
  ECHO_WAN_CKPT or backend_wan.ckpt  -> ./checkpoints/Wan2.2-TI2V-5B
  ECHO_DIFFSYNTH_ROOT or PYTHONPATH  -> DiffSynth-Studio
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def _missing(msg: str) -> RuntimeError:
    return RuntimeError(
        "Wan 2.2 TI2V-5B backend is not ready:\n"
        f"  {msg}\n"
        "Set ECHO_WAN_CKPT to the local Wan2.2-TI2V-5B dir "
        "(expected ./checkpoints/Wan2.2-TI2V-5B) and "
        "ECHO_DIFFSYNTH_ROOT=./third_party/DiffSynth-Studio "
        "(or put diffsynth on PYTHONPATH).\n"
        "This is LoRA SFT on TI2V-5B, not Wan 14B and not Echo tiny."
    )


def _ensure_diffsynth(root: str | None) -> None:
    try:
        import diffsynth  # noqa: F401
        return
    except ImportError:
        pass
    if root:
        import sys

        sys.path.insert(0, root)
        try:
            import diffsynth  # noqa: F401
            return
        except ImportError as exc:
            raise _missing(f"ECHO_DIFFSYNTH_ROOT={root} but import diffsynth failed") from exc
    raise _missing("diffsynth is not importable")


def _model_configs(ckpt: Path, device: str):
    from diffsynth.pipelines.wan_video import ModelConfig

    dit = sorted(ckpt.glob("diffusion_pytorch_model-*-of-*.safetensors"))
    t5 = ckpt / "models_t5_umt5-xxl-enc-bf16.pth"
    vae = ckpt / "Wan2.2_VAE.pth"
    if not dit or not t5.exists() or not vae.exists():
        raise _missing(f"incomplete Wan2.2-TI2V-5B under {ckpt}")
    # DiffSynth hashes all DiT shards together; one shard alone will not match.
    return [
        ModelConfig(path=[str(p) for p in dit]),
        ModelConfig(path=str(t5)),
        ModelConfig(path=str(vae)),
    ]


def video_to_pils(video: torch.Tensor, height: int, width: int):
    from PIL import Image

    x = video.detach().float().cpu()
    if x.ndim != 4:
        raise ValueError(f"video must be [T,3,H,W], got {tuple(x.shape)}")
    x = (x.clamp(-1, 1) + 1.0) * 127.5
    x = x.byte()
    frames = []
    for t in range(x.shape[0]):
        arr = x[t].permute(1, 2, 0).numpy()
        img = Image.fromarray(arr, mode="RGB")
        if img.size != (width, height):
            img = img.resize((width, height), Image.BICUBIC)
        frames.append(img)
    return frames


class WanTrainingModule(torch.nn.Module):
    """Thin wrap of DiffSynth WanVideoPipeline + LoRA + flow-match SFT loss."""

    def __init__(self, cfg: dict, device: str, *, inference_only: bool = False):
        super().__init__()
        spec = cfg.get("backend_wan", {})
        root = spec.get("diffsynth_root") or os.environ.get("ECHO_DIFFSYNTH_ROOT") or "./third_party/DiffSynth-Studio"
        ckpt = Path(spec.get("ckpt") or os.environ.get("ECHO_WAN_CKPT") or "./checkpoints/Wan2.2-TI2V-5B")
        if not ckpt.exists():
            raise _missing(f"checkpoint dir not found: {ckpt}")
        _ensure_diffsynth(root)

        from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

        self.inference_only = inference_only
        self.height = int(spec.get("height") or cfg["model"].get("height", cfg["model"]["image_size"]))
        self.width = int(spec.get("width") or cfg["model"].get("width", cfg["model"]["image_size"]))
        self.device = device
        tokenizer = spec.get("tokenizer") or str(ckpt / "google" / "umt5-xxl")
        if not Path(tokenizer).exists():
            tokenizer = None

        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
        model_configs = _model_configs(ckpt, device)
        tok_cfg = ModelConfig(path=tokenizer) if tokenizer else ModelConfig(
            path=str(ckpt / "google" / "umt5-xxl")
        )
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tok_cfg,
        )
        self._action_warned = False
        if inference_only:
            self.pipe.requires_grad_(False)
            self.pipe.dit.eval()
            return

        from diffsynth.diffusion.loss import FlowMatchSFTLoss
        from diffsynth.diffusion.training_module import DiffusionTrainingModule

        self._helper = DiffusionTrainingModule()
        self._flow_loss = FlowMatchSFTLoss
        self._helper.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models=None,
            lora_base_model=str(spec.get("lora_base_model", "dit")),
            lora_target_modules=str(spec.get("lora_target_modules", "q,k,v,o,ffn.0,ffn.2")),
            lora_rank=int(spec.get("lora_rank", 32)),
            task="sft",
        )
        self.use_gradient_checkpointing = bool(spec.get("gradient_checkpointing", True))

    def trainable_parameters(self):
        return [p for p in self.pipe.parameters() if p.requires_grad]

    def _inputs(self, batch: dict):
        video = batch["video"]
        if isinstance(video, torch.Tensor):
            if video.ndim == 5:
                video = video[0]
            frames = video_to_pils(video, self.height, self.width)
        else:
            frames = video
        prompt = batch.get("caption") or batch.get("prompt") or ""
        task = str(batch.get("task", "i2v"))
        shared = {
            "input_video": frames,
            "height": self.height,
            "width": self.width,
            "num_frames": len(frames),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": False,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": 1.0,
            "min_timestep_boundary": 0.0,
        }
        if task in {"i2v", "action2v"}:
            shared["input_image"] = frames[0]
        if task == "action2v" and not self._action_warned:
            print(
                "[wan] action2v currently uses I2V (first-frame) only; "
                "EE adapter is not patched into Wan DiT yet",
                flush=True,
            )
            self._action_warned = True
        return shared, {"prompt": prompt}, {}

    def forward(self, batch: dict[str, Any]):
        # DDP only forwards `.forward`; do not call train_step on the wrapped module.
        return self.train_step(batch)

    def sample_video(
        self,
        prompt: str,
        input_image=None,
        num_frames: int | None = None,
        steps: int = 8,
        seed: int = 1234,
        cfg_scale: float = 1.0,
    ):
        """I2V if input_image is set, else T2V. Restores train scheduler after."""

        def _passthrough(x, **kwargs):
            return x

        self.pipe.dit.eval()
        try:
            with torch.no_grad():
                video = self.pipe(
                    prompt=prompt or "",
                    negative_prompt="",
                    input_image=input_image,
                    height=self.height,
                    width=self.width,
                    num_frames=int(num_frames or 17),
                    num_inference_steps=int(steps),
                    cfg_scale=float(cfg_scale),
                    seed=int(seed),
                    rand_device="cpu",
                    tiled=False,
                    progress_bar_cmd=_passthrough,
                )
        finally:
            if not self.inference_only:
                self.pipe.dit.train()
                self.pipe.scheduler.set_timesteps(1000, training=True)
        return video

    def train_step(self, batch: dict[str, Any]):
        self.pipe.dit.train()
        inputs_shared, inputs_posi, inputs_nega = self._inputs(batch)
        packed = (inputs_shared, inputs_posi, inputs_nega)
        packed = self._helper.transfer_data_to_device(packed, self.pipe.device, self.pipe.torch_dtype)
        inputs_shared, inputs_posi, inputs_nega = packed
        triple = (inputs_shared, inputs_posi, inputs_nega)
        for unit in self.pipe.units:
            triple = self.pipe.unit_runner(unit, self.pipe, *triple)
        loss = self._flow_loss(self.pipe, **triple[0], **triple[1])
        return loss

    def state_dict(self) -> dict[str, Any]:
        return self._helper.export_trainable_state_dict(self.pipe.state_dict(), remove_prefix="dit.")


class WanBackend:
    @classmethod
    def build(cls, cfg: dict, device: str) -> "WanBackend":
        module = WanTrainingModule(cfg, device)
        params = module.trainable_parameters()
        if not params:
            raise _missing("LoRA injected but no trainable params")
        opt = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]), weight_decay=0.01)
        return cls(module, opt, cfg, device)

    def __init__(self, module: WanTrainingModule, opt, cfg: dict, device: str):
        self.module = module
        self.opt = opt
        self.cfg = cfg
        self.device = device
        self.max_grad_norm = float(cfg["train"].get("max_grad_norm", 0.5))

    def train_step(self, batch: dict[str, Any]) -> float:
        loss = self.module.train_step(batch)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.module.trainable_parameters(), self.max_grad_norm)
        self.opt.step()
        return float(loss.detach())

    def state_dict(self) -> dict[str, Any]:
        return {"lora": self.module.state_dict(), "backend": "wan"}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        missing = self.module.pipe.dit.load_state_dict(state.get("lora", state), strict=False)
        print(f"[wan] load_state_dict unexpected={missing}", flush=True)
