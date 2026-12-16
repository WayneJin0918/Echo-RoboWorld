"""LingBot-Video-Dense 1.3B LoRA backend via DiffSynth.

对照 Wan 2.2 TI2V-5B：同一套 RT-1 index / mix / probes，只换 init。
Does not exec OpenWAM or official lingbot-video train.py.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from echo_rw.backends.wan import video_to_pils


def _missing(msg: str) -> RuntimeError:
    return RuntimeError(
        "LingBot-Video-Dense 1.3B backend is not ready:\n"
        f"  {msg}\n"
        "Set ECHO_LINGBOT_CKPT to ./checkpoints/lingbot-video-dense-1.3b "
        "and ECHO_DIFFSYNTH_ROOT=./third_party/DiffSynth-Studio.\n"
        "This is LoRA SFT on Dense 1.3B, not MoE 30B."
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


def _model_configs(ckpt: Path):
    from diffsynth.pipelines.lingbot_video import ModelConfig

    dit = ckpt / "transformer" / "diffusion_pytorch_model.safetensors"
    vae = ckpt / "vae" / "diffusion_pytorch_model.safetensors"
    te = sorted((ckpt / "text_encoder").glob("*.safetensors"))
    if not dit.exists() or not vae.exists() or not te:
        raise _missing(f"incomplete LingBot-Video-Dense under {ckpt}")
    return [
        ModelConfig(path=str(dit)),
        ModelConfig(path=[str(p) for p in te]),
        ModelConfig(path=str(vae)),
    ]


class LingBotTrainingModule(torch.nn.Module):
    """DiffSynth LingBotVideoPipeline + attention LoRA + flow-match SFT."""

    def __init__(self, cfg: dict, device: str, *, inference_only: bool = False):
        super().__init__()
        spec = cfg.get("backend_lingbot", {})
        root = spec.get("diffsynth_root") or os.environ.get("ECHO_DIFFSYNTH_ROOT") or "./third_party/DiffSynth-Studio"
        ckpt = Path(spec.get("ckpt") or os.environ.get("ECHO_LINGBOT_CKPT") or "./checkpoints/lingbot-video-dense-1.3b")
        if not ckpt.exists():
            raise _missing(f"checkpoint dir not found: {ckpt}")
        _ensure_diffsynth(root)

        from diffsynth.pipelines.lingbot_video import ModelConfig, LingBotVideoPipeline

        self.inference_only = inference_only
        self.height = int(spec.get("height") or cfg["model"].get("height", cfg["model"]["image_size"]))
        self.width = int(spec.get("width") or cfg["model"].get("width", cfg["model"]["image_size"]))
        self.device = device
        processor = spec.get("processor") or str(ckpt / "processor")
        if not Path(processor).exists():
            raise _missing(f"processor not found: {processor}")

        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
        # 8 ranks safe_open(..., device=cuda:N) on the same shards → CUDA invalid argument.
        # Map on CPU (shared mmap is fine), then move each rank to its GPU.
        load_device = "cpu" if str(device).startswith("cuda") else device
        self.pipe = LingBotVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=load_device,
            model_configs=_model_configs(ckpt),
            processor_config=ModelConfig(path=processor),
        )
        if str(load_device) != str(device):
            print(f"[lingbot] moving pipe {load_device} -> {device}", flush=True)
            self.pipe.to(device)
        self._action_warned = False
        if inference_only:
            self.pipe.requires_grad_(False)
            self.pipe.dit.eval()
            return

        from diffsynth.diffusion.loss import FlowMatchSFTLoss
        from diffsynth.diffusion.training_module import DiffusionTrainingModule

        self._helper = DiffusionTrainingModule()
        self._flow_loss = FlowMatchSFTLoss
        init_dit = spec.get("init_dit") or (cfg.get("train") or {}).get("resume_dit")
        if init_dit:
            p = Path(init_dit)
            ready = p.is_file() or (p / "diffusion_pytorch_model.safetensors").is_file()
            if ready:
                from echo_rw.ckpt import load_full_dit

                class _Wrap:
                    pass

                wrap = _Wrap()
                wrap.pipe = self.pipe
                load_full_dit(wrap, p)
            else:
                print(f"[lingbot] init_dit missing, start from base: {p}", flush=True)
        self._helper.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models=None,
            lora_base_model=str(spec.get("lora_base_model", "dit")),
            lora_target_modules=str(spec.get("lora_target_modules", "to_q,to_k,to_v,to_out")),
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
            "seed": None,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": False,
            "max_timestep_boundary": 1.0,
            "min_timestep_boundary": 0.0,
        }
        if task in {"i2v", "action2v"}:
            shared["input_image"] = frames[0]
        if task == "action2v" and not self._action_warned:
            print(
                "[lingbot] action2v currently uses I2V (first-frame) only; "
                "EE adapter is not patched into LingBot DiT yet",
                flush=True,
            )
            self._action_warned = True
        return shared, {"prompt": prompt}, {}

    def forward(self, batch: dict[str, Any]):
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
        return self._flow_loss(self.pipe, **triple[0], **triple[1])

    def state_dict(self) -> dict[str, Any]:
        return self._helper.export_trainable_state_dict(self.pipe.state_dict(), remove_prefix="dit.")


class LingBotBackend:
    @classmethod
    def build(cls, cfg: dict, device: str) -> "LingBotBackend":
        module = LingBotTrainingModule(cfg, device)
        params = module.trainable_parameters()
        if not params:
            raise _missing("LoRA injected but no trainable params")
        opt = torch.optim.AdamW(params, lr=float(cfg["train"]["lr"]), weight_decay=0.01)
        return cls(module, opt, cfg, device)

    def __init__(self, module: LingBotTrainingModule, opt, cfg: dict, device: str):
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
        return {"lora": self.module.state_dict(), "backend": "lingbot"}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        missing = self.module.pipe.dit.load_state_dict(state.get("lora", state), strict=False)
        print(f"[lingbot] load_state_dict unexpected={missing}", flush=True)
