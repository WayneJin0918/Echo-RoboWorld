"""Ref2VA + EEF spatial (hold) path extracted from H3TrainingModule.sample_video."""

import gc
import re
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from echo_rw.ckpt import ACTION_EMBED_FILE, load_merged_dit, require_merged_h3_checkpoint
from echo_rw.h3_eef_spatial import CTRL_CH, EefSpatialModule, attach_spatial_embed, render_control_maps, spatial_rows
from echo_rw.h3_flow import AUDIO_SHIFT, VIDEO_SHIFT, audio_latent_t, cfg_warp, latent_hw, video_latent_t

PE_HEADER = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


def pe_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("prompt must not be empty")
    if prompt.startswith(PE_HEADER + "\n"):
        return prompt
    shot = " ".join(prompt.split())
    if not shot.startswith("[Shot 1]"):
        shot = f"[Shot 1] {shot}"
    if "<Picture 1>" not in shot:
        shot = shot.replace("[Shot 1]", "[Shot 1] <Picture 1>", 1)
    if re.search(r"\[Shot\s*[2-9]|\b\d{2}:\d{2}\.\d{3}\b", shot):
        raise ValueError("PE-v3 expects a single-shot caption")
    return (
        f"{PE_HEADER}\n\nintegrated_multimodal_description: {shot}\n\n"
        "overall_soundscape: Quiet indoor room tone, no score.\n\nnon_diegetic_music: None."
    )


def control_maps(condition, *, frames, height, width):
    if isinstance(condition, dict):
        if "eef_v2" in condition and "calib" in condition:
            condition = render_control_maps(
                condition["eef_v2"], condition["calib"], latent_t=video_latent_t(frames),
                ph=height // 32, pw=width // 32, pixel_h=height, pixel_w=width,
            )
        elif "maps_tensor" in condition:
            condition = condition["maps_tensor"]
        else:
            raise ValueError("Expected EEF trajectory with eef_v2 and calib, or a maps_tensor")
    if condition is None:
        raise ValueError("EEF control maps or a calibrated trajectory are required")
    maps = torch.as_tensor(condition, device="cpu", dtype=torch.float32)
    if maps.ndim != 4 or maps.shape[-1] != CTRL_CH or not maps.numel() or not torch.isfinite(maps).all():
        raise ValueError("Expected a finite, nonempty EEF volume [latent_t, patched_h, patched_w, 6]")
    return maps


class H3Sampler:
    def __init__(self, ckpt_dir, h3_root, device, *, height, width, num_frames):
        self.dit_path = require_merged_h3_checkpoint(ckpt_dir)
        self.action_path = ckpt_dir / ACTION_EMBED_FILE
        self.text_weights = sorted((h3_root / "text_encoder").glob("model*.safetensors"))
        self.processor = h3_root / "processor"
        self.vae_path = h3_root / "video_vae" / "source" / "model.safetensors"
        if not self.vae_path.is_file():
            self.vae_path = h3_root / "video_vae" / "model.safetensors"
        if not self.text_weights or not self.processor.is_dir() or not self.vae_path.is_file():
            raise FileNotFoundError(f"Expected Ref2VA text_encoder, processor and video_vae under {h3_root}")
        self.device = device
        self.dtype = torch.bfloat16
        self.height, self.width, self.num_frames = height, width, num_frames

    def _load_vae(self):
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=self.dtype, device="cpu",
            model_configs=[ModelConfig(path=str(self.vae_path))], processor_config=None,
        )
        if pipe.video_vae is None:
            raise RuntimeError("DiffSynth did not recognize the Ref2VA VisualVAE weights")
        return pipe.video_vae.to(self.device).eval()

    def _encode_text(self, prompt, image):
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, MiniMaxH3Unit_PromptEmbedder

        pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=self.dtype, device=self.device,
            model_configs=[ModelConfig(path=[str(path) for path in self.text_weights])],
            processor_config=ModelConfig(path=str(self.processor)),
        )
        if pipe.text_encoder is None:
            raise RuntimeError("DiffSynth did not recognize the Ref2VA text encoder weights")
        pipe.text_encoder.eval()
        encoded = MiniMaxH3Unit_PromptEmbedder().process(
            pipe, prompt=prompt, ref_blocks=[{"kind": "image", "prepared_image": image}],
        )
        embeds = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        tags = encoded["text_token_tags"].to(device=self.device)
        return embeds[0] if embeds.ndim == 3 else embeds, tags[0] if tags.ndim == 2 else tags

    @torch.no_grad()
    def sample_video(self, prompt, image, condition, *, steps, cfg_scale, seed):
        from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT, patchify_video
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder

        prompt = pe_prompt(prompt)
        maps = control_maps(condition, frames=self.num_frames, height=self.height, width=self.width)
        image = image.convert("RGB").resize((self.width, self.height), Image.Resampling.LANCZOS)
        embeds, tags = self._encode_text(prompt, image)
        gc.collect()
        vae = self._load_vae()
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        key_latents = vae.encode_video(pixels.to(self.device), dtype=self.dtype, process_image=True)
        key = patchify_video(key_latents.to(device=self.device, dtype=self.dtype))
        if key.ndim == 3:
            key = key[0]

        with torch.device("meta"):
            dit = MiniMaxH3DiT()
        load_merged_dit(dit, self.dit_path, self.device, self.dtype)
        dit.eval().requires_grad_(False)
        action = EefSpatialModule(int(getattr(dit, "hidden_size", 0) or 5376))
        action.load_state_dict(load_file(str(self.action_path), device="cpu"), strict=True)
        action.to(self.device).eval().requires_grad_(False)
        latent_h, latent_w = latent_hw(self.height, self.width)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        video = torch.randn(1, 24, video_latent_t(self.num_frames), latent_h, latent_w,
                            generator=rng, dtype=torch.float32)
        video = video.to(device=self.device, dtype=self.dtype)
        audio = torch.zeros(2, 32, audio_latent_t(self.num_frames), device=self.device, dtype=self.dtype)
        refs = [{"kind": "image", "latent_t": 1, "latent_h": latent_h, "latent_w": latent_w,
                 "ref_audio_t": 0, "visual_rows": key}]
        packed = MiniMaxH3Unit_PackedSequenceBuilder().process(
            SimpleNamespace(device=self.device), embeds, video, audio, text_token_tags=tags, ref_blocks=refs,
        )["packed"]
        positions, rows = spatial_rows(packed, maps)
        attach_spatial_embed(dit)
        try:
            video = self._denoise(dit, video, audio, packed, embeds, refs, (action, positions, rows), steps, cfg_scale)
        finally:
            dit._echo_spatial = None
            del dit._embed
        del dit

        frames = vae.decode_video(video, dtype=self.dtype).detach().float().cpu()
        pixels = (frames[0].permute(1, 2, 3, 0).clamp(0, 1).numpy() * 255.0).astype("uint8")
        return [Image.fromarray(frame) for frame in pixels]

    def _denoise(self, dit, video, audio, packed, embeds, refs, payload, steps, cfg_scale):
        from diffsynth.diffusion import FlowMatchScheduler
        from diffsynth.pipelines.minimax_h3_audio_video import model_fn_minimax_h3

        sched_v = FlowMatchScheduler("MiniMax-H3")
        sched_a = FlowMatchScheduler("MiniMax-H3")
        sched_v.set_timesteps(steps, shift=VIDEO_SHIFT)
        sched_a.set_timesteps(steps, shift=AUDIO_SHIFT)
        for index, (sigma_v, sigma_a) in enumerate(zip(sched_v.sigmas, sched_a.sigmas)):
            sigma_v, sigma_a = float(sigma_v), float(sigma_a)
            args = (dit, video, audio, packed, embeds, 1.0 - sigma_v, 1.0 - sigma_a, self.device)
            dit._echo_spatial = payload
            velocity_v, velocity_a = model_fn_minimax_h3(*args, ref_blocks=refs, imgvid_cond_noise_aug=0.999)
            if cfg_scale != 1.0:
                dit._echo_spatial = None
                drop_v, drop_a = model_fn_minimax_h3(*args, ref_blocks=refs, imgvid_cond_noise_aug=0.999)
                velocity_v = cfg_warp(drop_v, velocity_v, cfg_scale)
                velocity_a = cfg_warp(drop_a, velocity_a, cfg_scale)
            next_index = index + 1
            next_v = float(sched_v.sigmas[next_index]) if next_index < len(sched_v.sigmas) else 0.0
            next_a = float(sched_a.sigmas[next_index]) if next_index < len(sched_a.sigmas) else 0.0
            video = video + velocity_v * (next_v - sigma_v)
            audio = audio + velocity_a * (next_a - sigma_a)
        return video
