"""MiniMax H3 FL2VA training module (first-frame I2V LoRA).

Does not exec Omni / NanoWM / OpenWAM main.py. Does not go through
``train_wan.py``. Loss is locked to the official (pos) flow convention.
Audio is packed for shape alignment with weight 0. Sample with cfg=1.
"""

from __future__ import annotations

import gc
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from echo_rw.h3_action import (
    ALL_INJECTS,
    FRAME_ADA_INJECT,
    H3_TIME_EMBED_DIM,
    FrameAdaActionEncoder,
    TrajectoryActionEmbedder,
    attach_action_hook,
    attach_frame_ada_blocks,
    bind_action_rows,
    clear_action_hook_state,
    features_from_batch,
    frame_ada_head_rms,
    pop_frame_ada_diag,
    spatial_gate_from_batch,
)
from echo_rw.h3_traj_ctrl import (
    TRAJ_CTRL_INJECT,
    TrajCtrlModule,
    attach_traj_ctrl_blocks,
    bind_traj_ctrl,
    describe as describe_traj_ctrl,
    pop_diag as pop_traj_ctrl_diag,
    to_dit_rms as traj_to_dit_rms,
)
from echo_rw.h3_eef_spatial import (
    EEF_SPATIAL_INJECT,
    EefSpatialModule,
    HeadCalibIndex,
    attach_spatial_embed,
    bind_spatial,
    build_maps_for_batch,
    control_map_variant,
    describe as describe_eef_spatial,
    load_precomputed_maps,
    pop_spatial_diag,
)
from echo_rw.h3_eef_xa import (
    DIFF_MODES,
    EEF_XA_INJECT,
    EefRefPool,
    EefStats,
    EefXAModule,
    attach_eef_xa_blocks,
    bind_eef_xa,
    describe as describe_eef_xa,
    eef_xa_features,
    eef_xa_ref_feats,
    pop_diag,
)
from echo_rw.h3_flow import (
    AUDIO_SHIFT,
    VIDEO_SHIFT,
    align_frame_count,
    cfg_warp,
    dit_target,
    guidance_fit_pred,
    use_x0_loss,
    video_x0_from_modelfn,
    motion_weighted_mse,
    mse,
    noise_xt,
    placeholder_audio_latents,
    sample_u,
    shift_sigma,
    time_for,
    u_from_sigma,
)


LORA_ALIASES = {
    "to_qkv": "qkv_proj",
    "to_out": "out_proj",
    "linear_1": "fc1",
    "linear_2": "fc2",
}
DEFAULT_LORA_TARGETS = "to_qkv,to_out,linear_1,linear_2"
ADALN_BAN = ("adaln", "ada_ln", "adaLN")


def _missing(msg: str) -> RuntimeError:
    return RuntimeError(
        "H3 FL2VA/Ref2VA trainer is not ready:\n"
        f"  {msg}\n"
        "Set backend_h3.root=<PATH_TO_MINIMAX_H3>/{FL2VA|Ref2VA} and run "
        "scripts/prepare_h3_cache.py first. Do not launch on the live "
        "LingBot longmix 16-GPU job."
    )


def _noise_u_bounds(recipe: dict) -> tuple[float, float]:
    """Map recipe high-noise knobs → ``sample_u`` low/high in [0, 1]."""
    u_lo = recipe.get("noise_u_min")
    u_hi = recipe.get("noise_u_max")
    if u_lo is not None or u_hi is not None:
        lo = float(0.0 if u_lo is None else u_lo)
        hi = float(1.0 if u_hi is None else u_hi)
    else:
        s_lo = recipe.get("noise_sigma_min")
        s_hi = recipe.get("noise_sigma_max")
        if s_lo is None and s_hi is None:
            return 0.0, 1.0
        lo = float(u_from_sigma(0.0 if s_lo is None else float(s_lo), VIDEO_SHIFT))
        hi = float(u_from_sigma(1.0 if s_hi is None else float(s_hi), VIDEO_SHIFT))
    if not (0.0 <= lo < hi <= 1.0 + 1e-9):
        raise ValueError(f"noise u-bounds must satisfy 0 <= low < high <= 1, got [{lo}, {hi}]")
    return lo, min(hi, 1.0)


def _release_cuda_cache(device: str | None = None) -> None:
    """Drop shard staging blocks so cublasCreate can get a contiguous workspace."""
    gc.collect()
    if not torch.cuda.is_available():
        return
    if device is not None and not str(device).startswith("cuda"):
        return
    if device is not None:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        alloc = torch.cuda.memory_allocated(device) / (1024**3)
        reserved = torch.cuda.memory_reserved(device) / (1024**3)
        print(f"[h3] cuda cache released {device} alloc={alloc:.1f}G reserved={reserved:.1f}G", flush=True)
        return
    torch.cuda.empty_cache()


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


def _dit_load_lock():
    import fcntl
    from contextlib import contextmanager

    @contextmanager
    def _lock():
        path = Path(os.environ.get("ECHO_H3_LOAD_LOCK", "/tmp/echo_h3_dit_load.lock"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    return _lock()


def resolve_lora_targets(spec: str) -> list[str]:
    names = []
    for raw in spec.split(","):
        name = raw.strip()
        if not name:
            continue
        mapped = LORA_ALIASES.get(name, name)
        low = mapped.lower()
        if any(ban in low for ban in ADALN_BAN):
            continue
        names.append(mapped)
    return names


def _freeze_except_proj_out(dit: nn.Module) -> int:
    """Heads-only probe: train ``final_layer.video_out`` (~1M), freeze the rest."""
    n = 0
    for name, param in dit.named_parameters():
        allow = "final_layer.video_out" in name
        param.requires_grad_(allow)
        n += int(allow)
    return n


def _unfreeze_inject_modules(dit: nn.Module) -> int:
    """Frame-Ada: train AdaLN projs that consume ``t_emb + action``; freeze the body."""
    n = 0
    for name, param in dit.named_parameters():
        allow = "adaln_proj" in name
        param.requires_grad_(allow)
        n += int(allow)
    return n


def _unfreeze_dit_patterns(dit: nn.Module, patterns) -> tuple[int, int]:
    """Full-rank train DiT block tensors whose name contains a pattern (e.g. ``attn.qkv_proj``).

    Only ``blocks.*`` (not the token refiner); ``adaln_proj`` is never opened here.
    """
    pats = [str(p) for p in patterns or [] if str(p)]
    if not pats:
        return 0, 0
    n_t = n_p = 0
    for name, param in dit.named_parameters():
        if not name.startswith("blocks.") or "adaln_proj" in name:
            continue
        if any(p in name for p in pats):
            param.requires_grad_(True)
            n_t += 1
            n_p += param.numel()
    if n_t == 0:
        raise RuntimeError(f"train_dit_patterns {pats} matched no DiT block tensors")
    return n_t, n_p


def _block_index_from_param_name(name: str) -> int | None:
    """Parse ``blocks.<i>.…`` with exact integer match (``blocks.1`` ≠ ``blocks.10``)."""
    if not name.startswith("blocks."):
        return None
    rest = name[len("blocks.") :]
    head = rest.split(".", 1)[0]
    if not head.isdigit():
        return None
    return int(head)


def _reopen_lora_first_n(dit: nn.Module, n_blocks: int) -> tuple[int, int]:
    """After a freeze-all, re-enable LoRA params on ``blocks[0..n_blocks)`` only."""
    n_active = max(0, int(n_blocks))
    n_t = n_p = 0
    for name, param in dit.named_parameters():
        if "lora_" not in name:
            continue
        idx = _block_index_from_param_name(name)
        if idx is None or idx >= n_active:
            continue
        param.requires_grad_(True)
        n_t += 1
        n_p += param.numel()
    return n_t, n_p


class _PipeView:
    """Minimal surface so ``export_full_dit`` and pack helpers see ``.dit``."""

    def __init__(self, device, torch_dtype):
        self.device = device
        self.torch_dtype = torch_dtype
        self.dit = None
        self.video_vae = None
        self.text_encoder = None
        self.processor = None
        self.tokenizer = None


class H3TrainingModule(nn.Module):
    """FL2VA first-frame I2V. Same contract as LingBotTrainingModule."""

    def __init__(self, cfg: dict, device: str):
        super().__init__()
        spec = cfg.get("backend_h3") or {}
        self.cfg = cfg
        self.spec = spec
        self.mock = bool(spec.get("mock") or os.environ.get("ECHO_H3_MOCK"))
        self.height = int(spec.get("height") or cfg.get("model", {}).get("height") or 480)
        self.width = int(spec.get("width") or cfg.get("model", {}).get("width") or 832)
        self.num_frames = align_frame_count(int(spec.get("num_frames") or cfg.get("model", {}).get("num_frames") or 22))
        self.use_gradient_checkpointing = bool(spec.get("gradient_checkpointing", True))
        self.audio_loss_weight = float(spec.get("audio_loss_weight", 0.0))
        self.zero3 = bool(spec.get("zero3", False))
        self.fsdp = bool(spec.get("fsdp"))
        self.collective_sample = bool(self.fsdp or spec.get("collective_sample"))
        self.cache_dir = spec.get("cache_dir")
        self._action_warned = False
        self.action_embedder = None
        self.action_embed = bool(spec.get("action_embed"))
        self.train_action_only = bool(spec.get("train_action_only"))
        # fl2va (keyframe pack) or ref2va (image-ref pack). Set firmly in _init_real.
        _var = str(spec.get("variant") or Path(spec.get("root") or "FL2VA").name).lower()
        self.h3_partition = "ref2va" if _var in {"ref2va", "r2v", "ref2v"} else "fl2va"
        # Frame-Ada with official adaln_proj frozen and one zero-init head per block.
        self.frame_ada_heads = bool(spec.get("frame_ada_heads"))
        recipe = cfg.get("recipe") or {}
        self.action_drop_prob = float(recipe.get("action_cond_drop_prob", 0.0))
        self.traj_dual_forward = bool(recipe.get("traj_dual_forward", False))
        self.cfg_distill = bool(recipe.get("cfg_distill", self.traj_dual_forward))
        self.cfg_distill_scale = float(recipe.get("cfg_distill_scale", 3.0))
        self.guidance_fit = bool(recipe.get("guidance_fit", False))
        self.guidance_fit_scale = float(recipe.get("guidance_fit_scale", 3.0))
        if self.cfg_distill and self.guidance_fit:
            raise ValueError("cfg_distill and guidance_fit are different losses; enable only one")
        self.uncond_loss_weight = float(recipe.get("uncond_loss_weight", 1.0 if self.cfg_distill else 0.0))
        self.motion_weight = float(recipe.get("motion_weight", 0.0))
        self.motion_ee_gate = bool(recipe.get("motion_ee_gate", False))
        self.traj_spatial_gate = bool(recipe.get("traj_spatial_gate", False))
        self.traj_gate_sigma = float(recipe.get("traj_gate_sigma", 4.0))
        self.traj_velocity = bool(recipe.get("traj_velocity", False))
        self.traj_residual_scale = float(recipe.get("traj_residual_scale", 1.0))
        # Cosmos/IRASim polish: strip frame-constant AdaLN shift (none|mean|first).
        self.frame_ada_center = str(recipe.get("frame_ada_center") or "none").lower()
        # Optional high-noise bias (AC3D-style): restrict training u / sigma.
        # Prefer recipe.noise_sigma_min/max; noise_u_min/max override if set.
        self.noise_u_low, self.noise_u_high = _noise_u_bounds(recipe)
        self.traj_inject = str(recipe.get("traj_inject") or "add").lower()
        if self.traj_inject not in ALL_INJECTS:
            raise ValueError(f"traj_inject must be one of {sorted(ALL_INJECTS)}, got {self.traj_inject}")
        self.eef_stats = None
        self.eef_ref_pool = None
        self.eef_xa_diff = "none"
        self.eef_xa_n_refs = 1
        self.head_calib = None
        self.eef_spatial_diff = "none"
        self.eef_spatial_alpha = 0.1
        self.eef_spatial_residual_scale = 1.0
        # traj_ctrl: first N blocks get zero-init XA. N<=0 means all DiT blocks
        # (FastVideo UCPE-style ``layers: all``).
        _n_tc = recipe.get("traj_ctrl_n_blocks")
        if _n_tc is None:
            self.traj_ctrl_n_blocks = 15
        else:
            _n_tc = int(_n_tc)
            self.traj_ctrl_n_blocks = 10**9 if _n_tc <= 0 else _n_tc
        # Pack mode: traj tokens are read by each block's own QKV (H3-World
        # single-egress), not a side adapter. Text CFG stays at 1.
        self.traj_ctrl_pack = bool(recipe.get("traj_ctrl_pack", False))
        self.traj_ctrl_dim = int(recipe.get("traj_ctrl_dim") or 512)
        self.traj_ctrl_act_dim = int(recipe.get("traj_ctrl_act_dim") or 512)
        self.traj_ctrl_heads = int(recipe.get("traj_ctrl_heads") or 8)
        self.traj_ctrl_n_tokens = int(recipe.get("traj_ctrl_n_tokens") or 8)
        if self.traj_inject in {EEF_XA_INJECT, TRAJ_CTRL_INJECT}:
            # cfg_distill drops traj on the uncond branch and fights action control.
            # guidance_fit is allowed: empty-text keeps the adapter, stopgrad attenuates
            # the domain-mean pull that blurs CFG-distilled sharpness.
            if self.cfg_distill and self.traj_inject == EEF_XA_INJECT:
                raise ValueError("eef_xa forbids cfg_distill (uncond drops traj); use guidance_fit instead")
            if self.cfg_distill and self.traj_inject == TRAJ_CTRL_INJECT:
                raise ValueError("traj_ctrl forbids cfg_distill; use guidance_fit or plain MSE")
        if self.traj_inject == EEF_XA_INJECT:
            stats = recipe.get("eef_stats")
            if not stats or not Path(stats).is_file():
                raise FileNotFoundError(f"eef_xa needs recipe.eef_stats (got {stats!r})")
            self.eef_stats = EefStats(stats)
            diff = str(recipe.get("eef_xa_diff") or "none").lower()
            if diff not in DIFF_MODES:
                raise ValueError(f"eef_xa_diff must be one of {DIFF_MODES}, got {diff!r}")
            self.eef_xa_diff = diff
            self.eef_xa_n_refs = max(int(recipe.get("eef_xa_n_refs") or 1), 1)
            if diff == "transplant":
                pool = recipe.get("eef_ref_pool")
                if not pool or not Path(pool).is_file():
                    raise FileNotFoundError(f"eef_xa_diff=transplant needs recipe.eef_ref_pool (got {pool!r})")
                self.eef_ref_pool = EefRefPool(pool)
        elif self.traj_inject == EEF_SPATIAL_INJECT:
            if self.cfg_distill:
                raise ValueError("eef_spatial forbids cfg_distill; use guidance_fit instead")
            calib = recipe.get("head_calib_index") or "data/robot10s_v2/head_calib/index.jsonl"
            if not Path(calib).is_file():
                raise FileNotFoundError(f"eef_spatial needs recipe.head_calib_index (got {calib!r})")
            clips = recipe.get("head_calib_clips")
            self.head_calib = HeadCalibIndex(calib, clips_dir=clips)
            diff = str(recipe.get("eef_spatial_diff") or "hold").lower()
            if diff not in ("none", "hold"):
                raise ValueError(f"eef_spatial_diff must be none|hold, got {diff!r}")
            self.eef_spatial_diff = diff
            self.eef_spatial_alpha = float(recipe.get("eef_spatial_alpha") or 0.1)
            # Teleop / Frame-Ada style gain on top of α·proj (default 1 = F7).
            self.eef_spatial_residual_scale = float(recipe.get("eef_spatial_residual_scale") or 1.0)
        self.ee_loss_weight = float(recipe.get("ee_loss_weight") or 0.0)
        self.loss_prediction = str(recipe.get("loss_prediction") or "velocity").lower()
        self.x0_sigma_min = float(recipe.get("x0_sigma_min") or 0.5)
        if self.loss_prediction not in {"velocity", "x0", "x0_hi"}:
            raise ValueError(
                f"recipe.loss_prediction must be velocity|x0|x0_hi, got {self.loss_prediction!r}"
            )
        if not (0.0 < self.x0_sigma_min <= 1.0):
            raise ValueError(f"x0_sigma_min must be in (0, 1], got {self.x0_sigma_min}")
        from echo_rw.h3_traj import TRAJ_TRANSLATION_SCALE

        self.traj_translation_scale = float(recipe.get("traj_translation_scale") or TRAJ_TRANSLATION_SCALE)
        self.require_traj = bool(recipe.get("require_traj", self.action_embed))
        self.last_losses: dict[str, float] = {}
        self.device = device
        self.torch_dtype = torch.bfloat16
        self.pipe = _PipeView("cpu" if self.zero3 else device, self.torch_dtype)
        if self.mock:
            self._init_mock()
            return
        index = spec.get("cache_index")
        cache_dir = spec.get("cache_dir")
        cache_ready = bool(index and Path(index).is_file()) or bool(
            cache_dir and (Path(cache_dir) / "index.jsonl").is_file()
        )
        if not spec.get("probe_heads_only") and not os.environ.get("ECHO_H3_ALLOW_33B") and not cache_ready:
            raise _missing(
                "offline cache missing; run scripts/prepare_h3_cache.py. "
                "Refusing to load 33B (set ECHO_H3_ALLOW_33B=1 only on a dedicated job)."
            )
        self._init_real(spec, device)

    def _init_mock(self) -> None:
        if self.action_embed and self.traj_inject in {
            EEF_XA_INJECT,
            EEF_SPATIAL_INJECT,
            TRAJ_CTRL_INJECT,
        }:
            raise NotImplementedError(
                f"{self.traj_inject} has no mock backend; use tests/test_h3_eef_xa.py "
                "or tests/test_h3_traj_ctrl.py"
            )
        self._mock_head = nn.Linear(32, 32, bias=False)
        self._set_dit(nn.Linear(4, 4, bias=False))
        self.dit.requires_grad_(True)
        if self.action_embed:
            mock_out = H3_TIME_EMBED_DIM if self.traj_inject == FRAME_ADA_INJECT else 32
            self._init_action_embedder(
                out_dim=mock_out * (2 if self.traj_inject == "film" else 1)
            )
            if self.cfg_distill:
                print(
                    f"[h3] combined cfg-distill: cond=LoRA+traj→warp(v_u,v*,s) "
                    f"uncond=LoRA no-traj→v*  s={self.cfg_distill_scale} "
                    f"λ={self.uncond_loss_weight} sample_cfg=1",
                    flush=True,
                )
            else:
                print("[h3] v* SFT: one forward, MSE(model_fn, -(x0-eps)), cfg=1", flush=True)

    def _init_real(self, spec: dict, device: str) -> None:
        if self.traj_inject == EEF_SPATIAL_INJECT and (spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM")):
            if not spec.get("init_from") or self.fsdp or self.zero3:
                raise RuntimeError("eef_spatial warm-start requires explicit backend_h3.init_from and non-sharded DiT")
        root = Path(spec.get("root") or os.environ.get("ECHO_H3_ROOT") or "./checkpoints/MiniMax-H3/FL2VA")
        diffsynth_root = spec.get("diffsynth_root") or os.environ.get("ECHO_DIFFSYNTH_ROOT") or "./third_party/DiffSynth-Studio"
        if not root.exists():
            raise _missing(f"H3 root not found: {root}")
        variant = str(spec.get("variant") or root.name or "FL2VA").strip()
        self.h3_partition = "ref2va" if variant.lower() in {"ref2va", "r2v", "ref2v"} else "fl2va"
        _ensure_diffsynth(diffsynth_root)
        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        if rank == 0:
            print(f"[h3] partition={self.h3_partition} root={root}", flush=True)
        # DDP: materialize on this rank's GPU and read shards there. Peak CPU is
        # one 5GB shard, so 8 ranks can overlap. The old file lock serialized
        # eight 62GB CPU copies and made launch take ~50 minutes.
        if not self.fsdp:
            on_gpu = str(device).startswith("cuda") and not self.zero3
            dit = self._load_dit(root, materialize_device=device if on_gpu else "cpu")
            self._finish_dit_init(dit, root, spec, device, move_to_device=not on_gpu)
            if on_gpu:
                self.pipe.device = device
            return

        # Experimental FSDP path: rank0 loads one copy, other ranks stay meta.
        if rank != 0:
            dit = self._load_dit_meta()
        else:
            with _dit_load_lock():
                dit = self._load_dit(root, materialize_device="cpu")
        self._finish_dit_init(dit, root, spec, device, move_to_device=False)
        # cpu_ram_efficient_loading broadcasts from rank0. Non-rank0 must not
        # hold a real embedder copy beside the meta DiT.
        if rank != 0 and self.action_embedder is not None:
            self.action_embedder = self.action_embedder.to(device="meta")
        self.pipe.device = device
        print(f"[h3] FSDP rank{rank} dit on {next(self.dit.parameters()).device}", flush=True)

    def _finish_dit_init(
        self,
        dit: nn.Module,
        root: Path,
        spec: dict,
        device: str,
        *,
        move_to_device: bool,
    ) -> None:
        self._set_dit(dit)
        if spec.get("load_vae"):
            self.pipe.video_vae = self._load_vae(root)
            if str(device).startswith("cuda"):
                self.pipe.video_vae.to(device)
                print(f"[h3] VisualVAE on {device}", flush=True)
        if spec.get("probe_heads_only"):
            _freeze_except_proj_out(dit)
        else:
            self._apply_lora(dit, spec)
        if self.action_embed and self.traj_inject == EEF_XA_INJECT:
            self._init_eef_xa(dit, spec)
        elif self.action_embed and self.traj_inject == EEF_SPATIAL_INJECT:
            self._init_eef_spatial(dit, spec)
        elif self.action_embed and self.traj_inject == TRAJ_CTRL_INJECT:
            self._init_traj_ctrl(dit, spec)
        elif self.action_embed:
            if self.traj_inject == FRAME_ADA_INJECT:
                te = getattr(dit, "time_embedder", None)
                hidden = int(
                    getattr(getattr(te, "proj_out", None), "out_features", 0)
                    or spec.get("action_out_dim")
                    or H3_TIME_EMBED_DIM
                )
            else:
                hidden = int(getattr(dit, "hidden_size", 0) or spec.get("action_out_dim") or 5376)
            if self.traj_inject == "film":
                hidden = hidden * 2
            use_heads = self.frame_ada_heads and self.traj_inject == FRAME_ADA_INJECT
            self._init_action_embedder(
                out_dim=hidden,
                n_heads=len(getattr(dit, "blocks", [])) if use_heads else 0,
            )
            if self.traj_inject == FRAME_ADA_INJECT:
                n_blocks = attach_frame_ada_blocks(dit)
                print(f"[h3] Frame-Ada: wrapped {n_blocks} DiT blocks → AdaLN t_emb", flush=True)
            else:
                attach_action_hook(dit)
            if self.train_action_only:
                if self.traj_inject == FRAME_ADA_INJECT:
                    if int(spec.get("lora_rank", 0) or 0) > 0:
                        raise RuntimeError(
                            "Frame-Ada inject training forbids LoRA; set lora_rank: 0"
                        )
                    if use_heads:
                        for p in dit.parameters():
                            p.requires_grad_(False)
                        for p in self.action_embedder.parameters():
                            p.requires_grad_(True)
                        n_train = sum(p.numel() for p in self.action_embedder.parameters())
                        print(
                            f"[h3] Frame-Ada heads: official adaln_proj frozen; "
                            f"train encoder with {self.action_embedder.n_heads} zero-init block heads "
                            f"+ embodiment embedding, params={n_train / 1e6:.1f}M (no LoRA)",
                            flush=True,
                        )
                        n_t, n_p = _unfreeze_dit_patterns(dit, spec.get("train_dit_patterns") or [])
                        if n_t:
                            print(
                                f"[h3] backbone full-rank: {n_t} tensors, {n_p / 1e9:.2f}B params "
                                f"match {list(spec.get('train_dit_patterns'))} (lr=train.lr)",
                                flush=True,
                            )
                    else:
                        n_adaln = _unfreeze_inject_modules(dit)
                        for p in self.action_embedder.parameters():
                            p.requires_grad_(True)
                        print(
                            f"[h3] Frame-Ada inject-only: frozen DiT body, "
                            f"train embedder + adaln_proj tensors={n_adaln} (no LoRA)",
                            flush=True,
                        )
                else:
                    for p in dit.parameters():
                        p.requires_grad_(False)
                    for p in self.action_embedder.parameters():
                        p.requires_grad_(True)
                    print("[h3] Action-SFT: frozen DiT, training trajectory embedder only", flush=True)
            else:
                for p in self.action_embedder.parameters():
                    p.requires_grad_(True)
                print("[h3] Joint: training DiT LoRA + trajectory embedder", flush=True)
            if self.cfg_distill:
                print(
                    f"[h3] combined cfg-distill: cond=LoRA+traj→warp(v_u,v*,s) "
                    f"uncond=LoRA no-traj→v*  s={self.cfg_distill_scale} "
                    f"λ={self.uncond_loss_weight} sample_cfg=1",
                    flush=True,
                )
            else:
                print("[h3] v* SFT: one forward, MSE(model_fn, -(x0-eps)), cfg=1", flush=True)
            noise_note = ""
            if self.noise_u_low > 0.0 or self.noise_u_high < 1.0:
                noise_note = f" noise_u=[{self.noise_u_low:.3f},{self.noise_u_high:.3f}]"
            print(
                f"[h3] traj require={self.require_traj} motion_weight={self.motion_weight} "
                f"motion_ee_gate={self.motion_ee_gate} spatial_gate={self.traj_spatial_gate} "
                f"sigma={self.traj_gate_sigma} velocity={self.traj_velocity} "
                f"residual_scale={self.traj_residual_scale} "
                f"frame_ada_center={self.frame_ada_center} "
                f"inject={self.traj_inject} "
                f"drop={self.action_drop_prob} "
                f"ee_loss={self.ee_loss_weight} "
                f"trans_scale={self.traj_translation_scale}{noise_note}",
                flush=True,
            )
            init_from = spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM")
            if init_from:
                from echo_rw.ckpt import load_action_embedder, load_inject_adaln, load_trainable_dit

                load_action_embedder(self.action_embedder, Path(init_from))
                if self.traj_inject == FRAME_ADA_INJECT:
                    load_inject_adaln(dit, Path(init_from))
                load_trainable_dit(dit, Path(init_from))
        if str(device).startswith("cuda") and move_to_device:
            print(f"[h3] moving dit cpu -> {device}", flush=True)
            self.dit.to(device)
            self.pipe.device = device
            import gc

            gc.collect()
        if self.action_embedder is not None and str(device).startswith("cuda"):
            self.action_embedder.to(device)

    def _init_eef_xa(self, dit: nn.Module, spec: dict) -> None:
        if int(spec.get("lora_rank", 0) or 0) > 0 or spec.get("train_dit_patterns"):
            raise RuntimeError("eef_xa keeps the DiT frozen; set lora_rank: 0 and no train_dit_patterns")
        if spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM"):
            raise RuntimeError("eef_xa trains from zero-init adapters; init_from is not supported")
        for p in dit.parameters():
            p.requires_grad_(False)
        n_blocks = attach_eef_xa_blocks(dit)
        self.action_embedder = EefXAModule(
            n_blocks=n_blocks,
            hidden=int(getattr(dit, "hidden_size", 5376)),
            act_dim=int(spec.get("eef_xa_act_dim", 512)),
            dim=int(spec.get("eef_xa_dim", 1024)),
            heads=int(spec.get("eef_xa_heads", 8)),
            n_embodiments=int(spec.get("n_embodiments", 32)),
        )
        for p in self.action_embedder.parameters():
            p.requires_grad_(True)
        gfit = f" guidance_fit={self.guidance_fit_scale}" if self.guidance_fit else ""
        print(
            f"[h3] {describe_eef_xa(self.action_embedder)}; DiT frozen; "
            f"stats={self.eef_stats.path} groups={len(self.eef_stats.groups)} "
            f"diff={self.eef_xa_diff} n_refs={self.eef_xa_n_refs} "
            f"require={self.require_traj} drop={self.action_drop_prob}{gfit}",
            flush=True,
        )

    def _init_eef_spatial(self, dit: nn.Module, spec: dict) -> None:
        # Full-rank pattern unfreeze rejected (OOM). Optional light LoRA: inject
        # via _apply_lora, freeze-all here, then re-open first N blocks.
        if spec.get("train_dit_patterns"):
            raise RuntimeError(
                "eef_spatial rejects train_dit_patterns; use lora_rank>0 for backbone capacity "
                "(LoRA is re-opened on the first eef_spatial_lora_n_blocks)"
            )
        for p in dit.parameters():
            p.requires_grad_(False)
        attach_spatial_embed(dit)
        hidden = int(getattr(dit, "hidden_size", 0) or spec.get("action_out_dim") or 5376)
        self.action_embedder = EefSpatialModule(
            hidden=hidden,
            alpha_init=float(self.eef_spatial_alpha),
            residual_scale=float(self.eef_spatial_residual_scale),
        )
        init_from = spec.get("init_from")
        if init_from:
            from safetensors.torch import load_file
            from echo_rw.ckpt import ACTION_EMBED_FILE

            weights = Path(init_from) / ACTION_EMBED_FILE
            self.action_embedder.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
            print(f"[h3] warm-start eef_spatial action embedder from {weights}", flush=True)
        for p in self.action_embedder.parameters():
            p.requires_grad_(True)
        lora_rank = int(spec.get("lora_rank", 0) or 0)
        n_lora_t = n_lora_p = 0
        n_dit = len(getattr(dit, "blocks", []) or [])
        n_raw = spec.get("eef_spatial_lora_n_blocks")
        if n_raw is None:
            n_raw = -1
        n_active = n_dit if int(n_raw) < 0 else min(int(n_raw), n_dit)
        if lora_rank > 0:
            n_lora_t, n_lora_p = _reopen_lora_first_n(dit, n_active)
            if n_lora_t == 0:
                raise RuntimeError(
                    f"eef_spatial lora_rank={lora_rank} but no lora_ params in blocks[0..{n_active}); "
                    "LoRA must be injected before eef_spatial wrap"
                )
        gfit = f" guidance_fit={self.guidance_fit_scale}" if self.guidance_fit else ""
        dit_note = (
            f"DiT LoRA first-{n_active}/{n_dit} tensors={n_lora_t} params={n_lora_p / 1e6:.1f}M (lr=train.lr)"
            if n_lora_t
            else f"DiT frozen ({n_dit} blocks)"
        )
        print(
            f"[h3] {describe_eef_spatial(self.action_embedder)}; {dit_note}; "
            f"calib={self.head_calib.index_path} videos={len(self.head_calib.by_video)} "
            f"diff={self.eef_spatial_diff} require={self.require_traj} "
            f"drop={self.action_drop_prob} loss={self.loss_prediction}{gfit}",
            flush=True,
        )

    def _init_traj_ctrl(self, dit: nn.Module, spec: dict) -> None:
        # Full-rank pattern unfreeze is still rejected (memory bomb on 8 GPU).
        # LoRA is allowed: injected earlier by _apply_lora, then re-opened on first N.
        if spec.get("train_dit_patterns"):
            raise RuntimeError(
                "traj_ctrl rejects train_dit_patterns; use lora_rank>0 for capacity "
                "(LoRA is re-opened on the first traj_ctrl_n_blocks)"
            )
        if spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM"):
            raise RuntimeError("traj_ctrl trains from zero-init adapters; init_from is not supported")
        for p in dit.parameters():
            p.requires_grad_(False)
        n_dit = attach_traj_ctrl_blocks(dit)
        n_active = min(int(self.traj_ctrl_n_blocks), int(n_dit))
        from echo_rw.h3_traj import TRAJ_FEAT_DIM, TRAJ_FEAT_DIM_VEL

        in_dim = TRAJ_FEAT_DIM_VEL if self.traj_velocity else TRAJ_FEAT_DIM
        self.action_embedder = TrajCtrlModule(
            n_active=n_active,
            hidden=int(getattr(dit, "hidden_size", 5376)),
            in_dim=in_dim,
            act_dim=int(spec.get("traj_ctrl_act_dim", self.traj_ctrl_act_dim)),
            dim=int(spec.get("traj_ctrl_dim", self.traj_ctrl_dim)),
            heads=int(spec.get("traj_ctrl_heads", self.traj_ctrl_heads)),
            n_tokens=int(spec.get("traj_ctrl_n_tokens", self.traj_ctrl_n_tokens)),
            n_embodiments=int(spec.get("n_embodiments", 32)),
            enc_hidden=int(spec.get("action_hidden", 512)),
            pack=bool(self.traj_ctrl_pack),
        )
        for p in self.action_embedder.parameters():
            p.requires_grad_(True)
        lora_rank = int(spec.get("lora_rank", 0) or 0)
        n_lora_t = n_lora_p = 0
        if lora_rank > 0:
            n_lora_t, n_lora_p = _reopen_lora_first_n(dit, n_active)
            if n_lora_t == 0:
                raise RuntimeError(
                    f"traj_ctrl lora_rank={lora_rank} but no lora_ params in blocks[0..{n_active}); "
                    "LoRA must be injected before traj_ctrl wrap"
                )
        gfit = f" guidance_fit={self.guidance_fit_scale}" if self.guidance_fit else ""
        noise_note = ""
        if self.noise_u_low > 0.0 or self.noise_u_high < 1.0:
            noise_note = f" noise_u=[{self.noise_u_low:.3f},{self.noise_u_high:.3f}]"
        dit_note = (
            f"DiT LoRA first-{n_active} tensors={n_lora_t} params={n_lora_p / 1e6:.1f}M (lr=train.lr)"
            if n_lora_t
            else f"DiT frozen ({n_dit} blocks, active={n_active})"
        )
        print(
            f"[h3] {describe_traj_ctrl(self.action_embedder)}; {dit_note}; "
            f"require={self.require_traj} drop={self.action_drop_prob}{gfit}{noise_note}",
            flush=True,
        )

    def _set_dit(self, dit: nn.Module) -> None:
        self.dit = dit
        self.pipe.dit = dit

    def _load_dit(self, root: Path, materialize_device: str = "cpu"):
        import time

        from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT
        from safetensors.torch import load_file

        init_from = self.spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM")
        t0 = time.time()
        if self.traj_inject == EEF_SPATIAL_INJECT and init_from:
            from echo_rw.ckpt import load_merged_dit, require_merged_h3_checkpoint

            path = require_merged_h3_checkpoint(Path(init_from))
            with torch.device("meta"):
                dit = MiniMaxH3DiT()
            load_merged_dit(dit, path, materialize_device, self.torch_dtype)
            print(f"[h3] warm-start merged DiT from {path} in {time.time() - t0:.1f}s", flush=True)
            return dit
        print(f"[h3] building DiT on {materialize_device}", flush=True)
        with torch.device(materialize_device):
            dit = MiniMaxH3DiT()
        dit.to(dtype=self.torch_dtype)
        load_dev = materialize_device if str(materialize_device) != "cpu" else "cpu"
        if init_from:
            from echo_rw.ckpt import find_dit_file

            path = find_dit_file(Path(init_from))
            if path is None:
                print(
                    f"[h3] init_from={init_from} has no DiT dump; "
                    "loading official FL2VA, embedder-only warm-start",
                    flush=True,
                )
            else:
                print(f"[h3] loading DiT from {path} -> {load_dev}", flush=True)
                blob = load_file(str(path), device=str(load_dev))
                result = dit.load_state_dict(blob, strict=False)
                del blob
                print(
                    f"[h3] dit loaded unexpected={len(result.unexpected_keys)} "
                    f"missing={len(result.missing_keys)} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
                _release_cuda_cache(load_dev)
                return dit
        shards = sorted((root / "transformer").glob("model*.safetensors"))
        if not shards:
            raise _missing(f"no transformer shards under {root}/transformer")
        print(f"[h3] loading DiT from {len(shards)} shards on {load_dev}", flush=True)
        unexpected = []
        for i, shard in enumerate(shards, 1):
            ts = time.time()
            piece = load_file(str(shard), device=str(load_dev))
            result = dit.load_state_dict(piece, strict=False)
            unexpected.extend(result.unexpected_keys)
            del piece
            print(
                f"[h3] shard {i}/{len(shards)} {shard.name} {time.time() - ts:.1f}s",
                flush=True,
            )
        print(f"[h3] dit loaded unexpected={len(unexpected)} elapsed={time.time() - t0:.1f}s", flush=True)
        _release_cuda_cache(load_dev)
        return dit

    def _load_dit_meta(self):
        from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT

        print("[h3] building meta DiT for FSDP non-rank0", flush=True)
        with torch.device("meta"):
            dit = MiniMaxH3DiT()
        return dit

    def _load_vae(self, root: Path):
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        vae = root / "video_vae" / "source" / "model.safetensors"
        if not vae.is_file():
            vae = root / "video_vae" / "model.safetensors"
        pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=self.torch_dtype,
            device="cpu",
            model_configs=[ModelConfig(path=str(vae))],
            processor_config=None,
        )
        return pipe.video_vae

    def _apply_lora(self, dit: nn.Module, spec: dict) -> None:
        rank = int(spec.get("lora_rank", 16))
        if rank <= 0:
            for p in dit.parameters():
                p.requires_grad_(False)
            return
        from peft import LoraConfig, inject_adapter_in_model

        targets = resolve_lora_targets(str(spec.get("lora_target_modules", DEFAULT_LORA_TARGETS)))
        # Default alpha=rank (scale=1). High rank with scale=1 can overwrite FL2VA;
        # follow-best sets lora_alpha=16 so r=128 keeps capacity but scale=0.125.
        alpha_raw = spec.get("lora_alpha", None)
        alpha = int(alpha_raw) if alpha_raw is not None else rank
        if alpha <= 0:
            alpha = rank
        cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets)
        dit = inject_adapter_in_model(cfg, dit)
        self._set_dit(dit)
        n = 0
        for name, param in dit.named_parameters():
            train = "lora_" in name
            param.requires_grad_(train)
            n += int(train)
        if n == 0:
            raise _missing(f"LoRA injected but no trainable params; targets={targets}")
        print(
            f"[h3] LoRA rank={rank} alpha={alpha} scale={alpha / max(rank, 1):.4f} "
            f"targets={targets} trainable_tensors={n}",
            flush=True,
        )

    def _init_action_embedder(self, out_dim: int, n_heads: int = 0) -> None:
        from echo_rw.h3_traj import traj_feature_dim

        init_from = self.spec.get("init_from") or os.environ.get("ECHO_H3_INIT_FROM")
        if init_from and self.traj_velocity:
            raise RuntimeError(
                "traj_velocity changes embedder in_dim; cannot warm-start the 26-d 1600 ckpt"
            )
        if init_from and self.traj_inject == "film":
            raise RuntimeError(
                "traj_inject=film changes embedder out_dim; cannot warm-start the 1600 ckpt"
            )
        if init_from and self.traj_inject == FRAME_ADA_INJECT:
            keep = "sft_h3_fl2va_agibot_8gpu_f243_action"
            if keep in str(init_from):
                raise RuntimeError(
                    "traj_inject=frame_ada uses AdaLN t_emb; cannot warm-start the video-token 1600 ckpt"
                )
        if init_from and self.traj_inject == "audio":
            keep = "sft_h3_fl2va_agibot_8gpu_f243_action"
            if keep in str(init_from):
                raise RuntimeError(
                    "traj_inject=audio writes official audio rows; cannot warm-start the video-token 1600 ckpt"
                )
        hidden = int(self.spec.get("action_hidden", 256))
        in_dim = traj_feature_dim(self.traj_velocity)
        if int(n_heads) > 0:
            self.action_embedder = FrameAdaActionEncoder(
                in_dim=in_dim,
                hidden=hidden,
                out_dim=int(out_dim),
                n_heads=int(n_heads),
                n_embodiments=int(self.spec.get("n_embodiments", 32)),
            )
        else:
            self.action_embedder = TrajectoryActionEmbedder(
                in_dim=in_dim,
                hidden=hidden,
                out_dim=int(out_dim),
            )
        print(
            f"[h3] trajectory action embedder in={in_dim} hidden={hidden} out={out_dim} "
            f"heads={int(n_heads)} drop={self.action_drop_prob} velocity={self.traj_velocity}",
            flush=True,
        )

    def trainable_parameters(self):
        params = []
        if self.mock:
            params.extend(self._mock_head.parameters())
        else:
            params.extend(p for p in self.dit.parameters() if p.requires_grad)
        if self.action_embedder is not None:
            params.extend(p for p in self.action_embedder.parameters() if p.requires_grad)
        return params

    def _image_ref_blocks(self, keyframe_cond_anchor, video_latents):
        """Map cached first-frame latent rows → Ref2VA single-image ``ref_blocks``."""
        if keyframe_cond_anchor is None:
            return None
        key = torch.as_tensor(keyframe_cond_anchor)
        if key.ndim == 3:
            key = key[0]
        # video_latents: [B,C,T,H,W] or [C,T,H,W]
        vl = torch.as_tensor(video_latents)
        if vl.ndim == 5:
            _, _, _, lh, lw = vl.shape
        else:
            _, _, lh, lw = vl.shape
        return [
            {
                "kind": "image",
                "latent_t": 1,
                "latent_h": int(lh),
                "latent_w": int(lw),
                "ref_audio_t": 0,
                "visual_rows": key,
            }
        ]

    def _pack(self, prompt_embeds, video_latents, audio_latents, text_token_tags, keyframe_cond_anchor):
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder

        builder = MiniMaxH3Unit_PackedSequenceBuilder()
        if getattr(self, "h3_partition", "fl2va") == "ref2va":
            refs = self._image_ref_blocks(keyframe_cond_anchor, video_latents)
            return builder.process(
                self.pipe,
                prompt_embeds,
                video_latents,
                audio_latents,
                text_token_tags=text_token_tags,
                keyframe_cond_anchor=None,
                keyframe_indices_validated=None,
                ref_blocks=refs,
            )["packed"]
        return builder.process(
            self.pipe,
            prompt_embeds,
            video_latents,
            audio_latents,
            text_token_tags=text_token_tags,
            keyframe_cond_anchor=keyframe_cond_anchor,
            keyframe_indices_validated=[0],
        )["packed"]

    def _model_fn(self, xt, audio_xt, packed, prompt_embeds, t_video, t_audio, keyframe_cond_anchor):
        from diffsynth.pipelines.minimax_h3_audio_video import model_fn_minimax_h3

        # pack uses index_copy_ into a buffer of xt.dtype (bf16). Cache / VAE
        # keyframes are stored float32; a dtype mismatch SIGKILLs the sample.
        prompt_embeds = torch.as_tensor(prompt_embeds).to(device=xt.device, dtype=xt.dtype)
        if keyframe_cond_anchor is not None:
            keyframe_cond_anchor = torch.as_tensor(keyframe_cond_anchor).to(device=xt.device, dtype=xt.dtype)
        audio_xt = torch.as_tensor(audio_xt).to(device=xt.device, dtype=xt.dtype)
        refs = None
        key_arg = keyframe_cond_anchor
        if getattr(self, "h3_partition", "fl2va") == "ref2va":
            refs = self._image_ref_blocks(keyframe_cond_anchor, xt)
            if refs is not None:
                refs[0]["visual_rows"] = refs[0]["visual_rows"].to(device=xt.device, dtype=xt.dtype)
            key_arg = None
        return model_fn_minimax_h3(
            self.pipe.dit,
            xt,
            audio_xt,
            packed,
            prompt_embeds,
            float(t_video),
            float(t_audio),
            self.pipe.device,
            keyframe_cond_anchor=key_arg,
            ref_blocks=refs,
            imgvid_cond_noise_aug=0.999,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=False,
        )

    def dit_velocity(self, xt, audio_xt, prompt_embeds, text_token_tags, keyframe_cond_anchor, t_video, t_audio):
        """Raw DiT velocity (undo DiffSynth ``model_fn`` negate)."""
        packed = self._pack(prompt_embeds, xt, audio_xt, text_token_tags, keyframe_cond_anchor)
        v_fn, _ = self._model_fn(xt, audio_xt, packed, prompt_embeds, t_video, t_audio, keyframe_cond_anchor)
        return -v_fn

    def _batch_latents(self, batch: dict):
        device = self.pipe.device
        dtype = self.torch_dtype
        x0 = batch["video_latents"]
        if not torch.is_tensor(x0):
            x0 = torch.as_tensor(x0)
        if x0.ndim == 4:
            x0 = x0.unsqueeze(0)
        x0 = x0.to(device=device, dtype=dtype)
        audio = batch.get("audio_latents")
        if audio is None:
            audio = placeholder_audio_latents(int(batch.get("num_frames") or self.num_frames), device=device, dtype=dtype)
        else:
            audio = torch.as_tensor(audio)
            if audio.ndim == 4:
                audio = audio[0]
            audio = audio.to(device=device, dtype=dtype)
        if audio.ndim != 3:
            raise ValueError(f"audio_latents must be [2,32,T], got {tuple(audio.shape)}")
        prompt = torch.as_tensor(batch["prompt_embeds"]).to(device=device, dtype=dtype)
        if prompt.ndim == 3:
            prompt = prompt[0]
        tags = torch.as_tensor(batch["text_token_tags"]).to(device=device)
        if tags.ndim == 2:
            tags = tags[0]
        task = str(batch.get("task") or "i2v")
        if task == "t2v":
            # Official T2VA pack: no cond rows. Cached PE text is still I2VA-shaped
            # (first frame may leak into prompt_embeds); pixel keyframe is dropped.
            key = None
        else:
            raw_key = batch.get("keyframe_cond_anchor")
            if raw_key is None:
                raise ValueError("i2v/action2v batch is missing keyframe_cond_anchor")
            key = torch.as_tensor(raw_key).to(device=device, dtype=dtype)
        if task == "action2v" and not self.action_embed and not self._action_warned:
            print("[h3] action2v without action_embed falls back to first-frame I2V", flush=True)
            self._action_warned = True
        return x0, audio, prompt, tags, key

    def forward(self, batch: dict[str, Any]):
        return self.train_step(batch)

    def _sync_device(self) -> None:
        if self.mock or getattr(self, "dit", None) is None:
            return
        try:
            self.pipe.dit = self.dit
            self.pipe.device = next(self.dit.parameters()).device
            if self.action_embedder is not None:
                self.action_embedder.to(self.pipe.device)
        except StopIteration:
            pass

    def _use_cfg_distill(self) -> bool:
        return self.action_embedder is not None and bool(self.cfg_distill)

    def _record_losses(self, *, cond: torch.Tensor, uncond: torch.Tensor | None = None) -> torch.Tensor:
        if uncond is None:
            total = cond
            extra = 0.0
        else:
            extra = float(uncond.detach())
            total = cond + float(self.uncond_loss_weight) * uncond
        self.last_losses = {
            "cond": float(cond.detach()),
            "uncond": extra,
            "scale": self.cfg_distill_scale if self.cfg_distill else 1.0,
            "lambda": float(self.uncond_loss_weight),
            "loss": float(total.detach()),
        }
        gate_m = getattr(self, "_last_ee_gate_mean", None)
        if gate_m is not None:
            self.last_losses["ee_gate_mean"] = float(gate_m)
        if getattr(self, "_last_x0_loss", None) is not None:
            self.last_losses["x0_loss"] = 1.0 if self._last_x0_loss else 0.0
        if getattr(self, "dit", None) is not None:
            if self.traj_inject == EEF_XA_INJECT:
                self.last_losses.update(pop_diag(self.dit))
            elif self.traj_inject == EEF_SPATIAL_INJECT:
                self.last_losses.update(pop_spatial_diag(self.dit))
            elif self.traj_inject == TRAJ_CTRL_INJECT:
                self.last_losses.update(pop_traj_ctrl_diag(self.dit))
            elif self.traj_inject == FRAME_ADA_INJECT:
                self.last_losses.update(pop_frame_ada_diag(self.dit))
        # Authoritative drop bit from the sampled/forced flag (payload can be
        # cleared by follow_log / checkpointing before metrics read it).
        if getattr(self, "_last_action_drop", None) is not None:
            self.last_losses["action_drop"] = 1.0 if self._last_action_drop else 0.0
        return total

    def _video_mse(self, pred: torch.Tensor, target: torch.Tensor, x0: torch.Tensor, batch: dict) -> torch.Tensor:
        gate = None
        need_gate = (self.motion_ee_gate and float(self.motion_weight) > 0) or float(self.ee_loss_weight) > 0
        if need_gate:
            # eef_spatial: heat from the same absolute maps as bind (sidecar or
            # on-the-fly). Sidecars alone only cover a subset of agibot.
            if self.traj_inject == EEF_SPATIAL_INJECT:
                from echo_rw.h3_eef_spatial import (
                    spatial_heat_gate_for_x0,
                    spatial_heat_gate_from_batch,
                )

                heat_maps = getattr(self, "_last_ee_heat_maps", None)
                if heat_maps is not None:
                    gate = spatial_heat_gate_for_x0(heat_maps, x0)
                else:
                    gate = spatial_heat_gate_from_batch(batch, x0)
            if gate is None:
                from echo_rw.h3_traj import ee_heat_from_batch

                frames = int(batch.get("num_frames") or self.num_frames)
                gate = ee_heat_from_batch(
                    batch,
                    x0,
                    frames,
                    height=self.height,
                    width=self.width,
                    sigma=self.traj_gate_sigma,
                )
            if gate is None and float(self.ee_loss_weight) > 0:
                if not getattr(self, "_warned_ee_gate", False):
                    print(
                        "[h3] WARN: ee_loss_weight>0 but EE heat gate missing; "
                        "ee reweight inactive (check eef_spatial_maps sidecars)",
                        flush=True,
                    )
                    self._warned_ee_gate = True
                if float(self.motion_weight) <= 0:
                    self._last_ee_gate_mean = None
                    return mse(pred, target)
        self._last_ee_gate_mean = float(gate.detach().float().mean()) if gate is not None else None
        return motion_weighted_mse(
            pred,
            target,
            x0,
            self.motion_weight,
            gate=gate,
            ee_weight=self.ee_loss_weight,
        )

    def _video_supervise(
        self,
        pred: torch.Tensor,
        vel_target: torch.Tensor,
        xt: torch.Tensor,
        x0: torch.Tensor,
        sigma: torch.Tensor,
        batch: dict,
    ) -> torch.Tensor:
        """Velocity MSE, or x0 MSE after inverting ``model_fn`` on the linear path."""
        sig = float(sigma.detach().float().reshape(-1)[0])
        as_x0 = use_x0_loss(self.loss_prediction, sig, self.x0_sigma_min)
        self._last_x0_loss = as_x0
        if not as_x0:
            return self._video_mse(pred, vel_target, x0, batch)
        return self._video_mse(video_x0_from_modelfn(xt, pred, sigma), x0, x0, batch)

    @contextmanager
    def _teacher_mode(self):
        """Frozen distilled I2V: LoRA off, no traj residual, no grad."""
        flipped = []
        dit = getattr(self, "dit", None)
        if dit is not None:
            for m in dit.modules():
                enable = getattr(m, "enable_adapters", None)
                if callable(enable):
                    try:
                        enable(False)
                        flipped.append(m)
                    except Exception:
                        pass
        try:
            with torch.no_grad():
                yield
        finally:
            for m in flipped:
                m.enable_adapters(True)

    def _dit_video(self, xt, at, packed, prompt, t_v, t_a, key, batch, *, drop: bool):
        self._bind_action(packed, batch, drop=drop)
        # Leave the Frame-Ada payload in place. Gradient checkpointing
        # recomputes the block during backward and must see the same t_emb
        # expansion. The next train_step clears it before binding again.
        return self._model_fn(xt, at, packed, prompt, t_v, t_a, key)

    def train_step(self, batch: dict[str, Any]):
        if self.mock:
            return self._mock_step(batch)
        clear_action_hook_state(getattr(self, "dit", None))
        self._last_action_drop = False
        self._last_ee_heat_maps = None
        self._sync_device()
        self.pipe.dit.train()
        x0, audio, prompt, tags, key = self._batch_latents(batch)
        u = sample_u(
            1,
            device=x0.device,
            dtype=torch.float32,
            low=self.noise_u_low,
            high=self.noise_u_high,
        )
        sigma_v = shift_sigma(u, VIDEO_SHIFT)
        sigma_a = shift_sigma(u, AUDIO_SHIFT)
        eps_v = torch.randn_like(x0)
        xt = noise_xt(x0, eps_v, sigma_v)
        t_v = time_for(sigma_v, "pos")
        t_a = time_for(sigma_a, "pos")
        target = -dit_target(x0, eps_v, "pos")
        # Pack still needs an audio slot (FL2VA joint transformer). Robot I2V
        # does not train audio: keep zeros like sample_video so random audio
        # noise cannot leak into shared LoRA via cross-attention.
        if self.audio_loss_weight <= 0.0:
            at = torch.zeros_like(audio)
            packed = self._pack(prompt, xt, at, tags, key)
            if self._use_cfg_distill():
                # Uncond: I2V prior, LoRA on, no traj. Cond: LoRA + action.
                # Warp uses stopgrad(v_u) so the prior term owns the uncond graph.
                v_u, _ = self._dit_video(xt, at, packed, prompt, t_v, t_a, key, batch, drop=True)
                v_c, _ = self._dit_video(xt, at, packed, prompt, t_v, t_a, key, batch, drop=False)
                v_cfg = cfg_warp(v_u.detach(), target, self.cfg_distill_scale)
                return self._record_losses(
                    cond=self._video_supervise(v_c, v_cfg, xt, x0, sigma_v, batch),
                    uncond=self._video_supervise(v_u, target, xt, x0, sigma_v, batch),
                )
            if self.guidance_fit:
                drop = self._should_drop_action()
                blank = torch.zeros_like(prompt)
                with torch.no_grad():
                    v_empty, _ = self._dit_video(xt, at, packed, blank, t_v, t_a, key, batch, drop=drop)
                v_c, _ = self._dit_video(xt, at, packed, prompt, t_v, t_a, key, batch, drop=drop)
                mixed = guidance_fit_pred(v_c, v_empty, self.guidance_fit_scale)
                return self._record_losses(cond=self._video_supervise(mixed, target, xt, x0, sigma_v, batch))
            v_fn, _ = self._dit_video(
                xt, at, packed, prompt, t_v, t_a, key, batch, drop=self._should_drop_action()
            )
            return self._record_losses(cond=self._video_supervise(v_fn, target, xt, x0, sigma_v, batch))
        eps_a = torch.randn_like(audio)
        at = noise_xt(audio, eps_a, sigma_a)
        packed = self._pack(prompt, xt, at, tags, key)
        v_fn, a_fn = self._dit_video(
            xt, at, packed, prompt, t_v, t_a, key, batch, drop=self._should_drop_action()
        )
        # model_fn returns -dit; match official scheduler target eps - x0
        video_loss = self._video_supervise(v_fn, target, xt, x0, sigma_v, batch)
        audio_loss = mse(a_fn, -dit_target(audio, eps_a, "pos"))
        return self._record_losses(cond=video_loss + self.audio_loss_weight * audio_loss)

    def _should_drop_action(self) -> bool:
        if self.action_embedder is None or self.action_drop_prob <= 0 or self.cfg_distill:
            self._last_action_drop = False
            return False
        drop = bool(torch.rand((), device="cpu").item() < self.action_drop_prob)
        self._last_action_drop = drop
        return drop

    def _batch_with_traj_variant(self, batch: dict[str, Any], variant: str) -> dict[str, Any]:
        """Swap traj / spatial-map fields for a CF variant; keeps latents / PE fixed."""
        from echo_rw.h3_traj import apply_traj_variant

        name = str(variant or "gt").lower()
        # eef_spatial binds precomputed maps (not traj_poses). CF must flip map_variant.
        if self.traj_inject == EEF_SPATIAL_INJECT:
            out = dict(batch)
            if name in {"null", "drop", "uncond", "cfg_uncond", "none"}:
                out["action_drop"] = True
                out["map_variant"] = "null"
            else:
                out.pop("action_drop", None)
                out["map_variant"] = "gt" if name in {"gt", ""} else name
            return out

        frames = int(batch.get("num_frames") or self.num_frames)
        if batch.get("traj_poses") is None:
            raise RuntimeError("cf_loss_gap needs traj_poses on the batch")
        if name == "swap":
            # Another clip's real trajectory (shared-context positive control).
            if batch.get("traj_poses_alt") is None:
                raise RuntimeError("cf variant 'swap' needs batch['traj_poses_alt']")
            out = dict(batch)
            out["traj_poses"] = batch["traj_poses_alt"]
            out["traj_gripper"] = batch.get("traj_gripper_alt")
            out.pop("action_drop", None)
            return out
        base = {
            "convention": "camera_ee",
            "traj_poses": batch["traj_poses"],
            "traj_gripper": batch.get("traj_gripper"),
        }
        alt = apply_traj_variant(base, frames, variant)
        out = dict(batch)
        out["traj_poses"] = alt["traj_poses"]
        out["traj_gripper"] = alt.get("traj_gripper")
        if alt.get("action_drop"):
            out["action_drop"] = True
        else:
            out.pop("action_drop", None)
        return out

    def to_dit_rms(self) -> float:
        """Inject strength proxy: traj_pack ``to_dit`` or Frame-Ada head weight RMS."""
        if self.traj_inject == TRAJ_CTRL_INJECT:
            return float(traj_to_dit_rms(self.action_embedder))
        if self.traj_inject == FRAME_ADA_INJECT:
            return float(frame_ada_head_rms(self.action_embedder))
        return 0.0

    @torch.no_grad()
    def micro_cf_gap(
        self,
        batch: dict[str, Any],
        *,
        sigma: float = 0.5,
        variants: tuple[str, ...] = ("gt", "reverse", "hold", "null"),
        seed: int = 0,
    ) -> dict[str, Any]:
        """Cheap online CF on the current train batch (1σ × 1ε).

        Returns ``skipped=True`` when the batch has no usable traj. Callers that
        run under distributed training should still allreduce a validity weight
        so ranks that skip do not desync.
        """
        if self.mock:
            return {"skipped": True, "reason": "mock", "mean_gap": {}}
        if self.action_embedder is None:
            return {"skipped": True, "reason": "no_embedder", "mean_gap": {}}
        if batch.get("action_drop"):
            return {"skipped": True, "reason": "action_drop", "mean_gap": {}}
        # eef_spatial binds precomputed maps / eef_v2; traj_poses optional.
        if self.traj_inject == EEF_SPATIAL_INJECT:
            if batch.get("cache") is None and batch.get("eef_v2") is None:
                return {"skipped": True, "reason": "no_maps", "mean_gap": {}}
        elif batch.get("traj_poses") is None or batch.get("traj_valid") is False:
            return {"skipped": True, "reason": "no_traj", "mean_gap": {}}
        vars_t = tuple(str(x) for x in variants)
        if "gt" not in vars_t:
            vars_t = ("gt",) + vars_t
        out = self.cf_loss_gap(
            batch,
            variants=vars_t,
            sigma_centers=(float(sigma),),
            n_eps=1,
            seed=int(seed),
            log_prefix="[follow_log]",
            quiet=True,
        )
        return {
            "skipped": False,
            "reason": "",
            "mean_gap": dict(out.get("mean_gap") or {}),
            "sigma": float(sigma),
        }

    @torch.no_grad()
    def cf_loss_gap(
        self,
        batch: dict[str, Any],
        *,
        variants: tuple[str, ...] = ("gt", "reverse", "identity", "null"),
        sigma_centers: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9),
        n_eps: int = 2,
        seed: int = 0,
        log_prefix: str | None = None,
        quiet: bool = False,
    ) -> dict[str, Any]:
        """Teacher-forced CF: fixed (x0, eps, sigma), compare L(variant) vs L(gt).

        Control signal exists only if ``L(cf) - L(gt) > 0`` (and preferably
        grows with training). Binned by sigma to see where traj matters.
        """
        import time as _time

        if self.mock:
            raise RuntimeError("cf_loss_gap needs a real DiT (not mock)")
        if self.action_embedder is None:
            raise RuntimeError("cf_loss_gap needs action_embedder")
        clear_action_hook_state(getattr(self, "dit", None))
        self._sync_device()
        was_training = bool(self.pipe.dit.training)
        self.pipe.dit.eval()
        pref = log_prefix or "[cf_loss]"
        t0 = _time.time()
        try:
            x0, audio, prompt, tags, key = self._batch_latents(batch)
            at = torch.zeros_like(audio)
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed))
            rows: list[dict[str, float | str]] = []
            sums: dict[str, dict[str, list[float]]] = {v: {} for v in variants}
            n_sig = len(sigma_centers)
            n_var = len(variants)
            n_e = int(n_eps)
            done_fwd = 0
            total_fwd = n_sig * n_e * n_var
            for si, sigma in enumerate(sigma_centers):
                sigma_t = torch.tensor([float(sigma)], device=x0.device, dtype=torch.float32)
                t_v = time_for(sigma_t, "pos")
                u_t = u_from_sigma(sigma_t, VIDEO_SHIFT)
                t_a = time_for(shift_sigma(u_t, AUDIO_SHIFT), "pos")
                for ei in range(n_e):
                    eps_v = torch.randn(x0.shape, dtype=x0.dtype, device="cpu", generator=g).to(x0.device)
                    xt = noise_xt(x0, eps_v, sigma_t)
                    target = -dit_target(x0, eps_v, "pos")
                    packed = self._pack(prompt, xt, at, tags, key)
                    losses: dict[str, float] = {}
                    for variant in variants:
                        b_v = self._batch_with_traj_variant(batch, variant)
                        clear_action_hook_state(getattr(self, "dit", None))
                        v_fn, _ = self._dit_video(
                            xt, at, packed, prompt, t_v, t_a, key, b_v, drop=False
                        )
                        losses[variant] = float(mse(v_fn, target).detach())
                        done_fwd += 1
                    gt = losses.get("gt")
                    if gt is None:
                        raise RuntimeError("cf_loss_gap variants must include 'gt'")
                    for variant, loss in losses.items():
                        gap = float(loss - gt)
                        ratio = float(loss / max(gt, 1e-12))
                        rows.append(
                            {
                                "sigma": float(sigma),
                                "eps": int(ei),
                                "variant": str(variant),
                                "loss": float(loss),
                                "gap": gap,
                                "ratio": ratio,
                            }
                        )
                        sums[variant].setdefault(f"{sigma:.2f}", []).append(gap)
                # Progress once per sigma so k=16 CF does not look dead for ~1h.
                if not quiet:
                    print(
                        f"{pref} sigma {si+1}/{n_sig} σ={float(sigma):.2f} "
                        f"fwd={done_fwd}/{total_fwd} elapsed={_time.time()-t0:.1f}s",
                        flush=True,
                    )
            by_sigma: dict[str, dict[str, float]] = {}
            for variant, bins in sums.items():
                if variant == "gt":
                    continue
                for sig, gaps in bins.items():
                    by_sigma.setdefault(sig, {})[variant] = float(sum(gaps) / max(len(gaps), 1))
            mean_gap = {
                v: float(
                    sum(r["gap"] for r in rows if r["variant"] == v)
                    / max(sum(1 for r in rows if r["variant"] == v), 1)
                )
                for v in variants
                if v != "gt"
            }
            return {
                "noise_u": [self.noise_u_low, self.noise_u_high],
                "sigma_centers": [float(x) for x in sigma_centers],
                "n_eps": int(n_eps),
                "mean_gap": mean_gap,
                "by_sigma": by_sigma,
                "rows": rows,
            }
        finally:
            self.pipe.dit.train(was_training)
            clear_action_hook_state(getattr(self, "dit", None))

    def _bind_action(self, packed: dict, batch: dict, *, drop: bool) -> None:
        if self.action_embedder is None:
            return
        if getattr(self.dit, "_echo_action_hooked", False) is False:
            raise RuntimeError("action_embedder is set but dit._embed hook was not attached")
        # eef_v2 rows without a usable EE pose (teleop, xmi) train as action-dropped I2V.
        # CF ``null`` / action-uncond payload sets action_drop on the batch.
        if batch.get("traj_valid") is False or batch.get("action_drop"):
            drop = True
        self._last_action_drop = bool(drop)
        if self.traj_inject == EEF_XA_INJECT:
            eef = batch.get("eef_v2")
            if eef is None and self.require_traj and not drop:
                raise RuntimeError(f"eef_xa requires eef_v2 on the batch ({batch.get('name')})")
            lt = int(packed["latent_t"])
            feat = None if drop else eef_xa_features(eef, lt, self.eef_stats)
            refs = None
            if feat is not None and self.eef_xa_diff != "none":
                refs = eef_xa_ref_feats(
                    eef,
                    lt,
                    self.eef_stats,
                    self.eef_xa_diff,
                    self.eef_ref_pool,
                    n_refs=self.eef_xa_n_refs,
                    exclude_video=batch.get("video") or batch.get("name"),
                )
            bind_eef_xa(
                self.dit,
                self.action_embedder,
                packed,
                feat,
                embodiment_id=batch.get("embodiment_id"),
                keep_graph=True,
                diag=True,
                ref_feats=refs,
            )
            return
        if self.traj_inject == EEF_SPATIAL_INJECT:
            eef = batch.get("eef_v2")
            video = batch.get("video") or batch.get("name")
            maps = None
            base_variant = str(batch.get("map_variant") or "gt").lower()

            def _resolve_maps(variant: str):
                m = load_precomputed_maps(batch.get("cache"))
                if m is not None and variant not in {"gt", ""}:
                    m = control_map_variant(m, variant)
                if m is None and eef is not None and self.head_calib is not None:
                    calib_rec = self.head_calib.get(video)
                    if calib_rec is not None and self.head_calib.is_good(video):
                        m = build_maps_for_batch(
                            eef,
                            calib_rec,
                            self.head_calib.clips_dir,
                            packed,
                            variant=variant if variant not in {"gt", ""} else "gt",
                            pixel_h=self.height,
                            pixel_w=self.width,
                        )
                return m

            if not drop:
                # Prefer precomputed CPU sidecars; else on-the-fly from eef_v2+calib.
                maps = _resolve_maps(base_variant)
                if maps is None and self.require_traj:
                    if eef is None:
                        raise RuntimeError(
                            f"eef_spatial needs maps or eef_v2 on the batch ({batch.get('name')})"
                        )
                    raise RuntimeError(
                        f"eef_spatial needs quality=good head_calib for {video!r}"
                    )
            # Absolute GT heat for EE loss (sidecar covers only part of agibot;
            # on-the-fly rebuild matches bind for galaxea/robocoin/teleop/…).
            heat_src = maps if (maps is not None and base_variant in {"gt", ""}) else None
            if heat_src is None:
                heat_src = _resolve_maps("gt")
            self._last_ee_heat_maps = heat_src
            ref_maps = None
            if maps is not None and self.eef_spatial_diff == "hold":
                held = control_map_variant(maps, "hold")
                ref_maps = None if held is None else [held]
            bind_spatial(
                self.dit,
                self.action_embedder,
                packed,
                maps,
                ref_maps=ref_maps,
                keep_graph=True,
                diag=True,
            )
            return
        if self.traj_inject == TRAJ_CTRL_INJECT:
            frames = int(batch.get("num_frames") or self.num_frames)
            feat = None
            if not drop:
                feat = features_from_batch(
                    batch,
                    frames,
                    synthetic_if_missing=self.mock,
                    require=bool(self.require_traj) and not self.mock,
                    velocity=self.traj_velocity,
                    scale=self.traj_translation_scale,
                )
            bind_traj_ctrl(
                self.dit,
                self.action_embedder,
                packed,
                feat,
                embodiment_id=batch.get("embodiment_id"),
                keep_graph=True,
                diag=True,
            )
            return
        frames = int(batch.get("num_frames") or self.num_frames)
        feat = features_from_batch(
            batch,
            frames,
            synthetic_if_missing=self.mock,
            require=bool(self.require_traj) and not self.mock,
            velocity=self.traj_velocity,
            scale=self.traj_translation_scale,
        )
        gate = None
        if self.traj_spatial_gate and not drop:
            gate = spatial_gate_from_batch(
                batch,
                packed,
                frames,
                height=self.height,
                width=self.width,
                sigma=self.traj_gate_sigma,
            )
        bind_action_rows(
            self.dit,
            self.action_embedder,
            packed,
            feat,
            drop=drop,
            gate=gate,
            scale=self.traj_residual_scale,
            mode=self.traj_inject,
            embodiment_id=batch.get("embodiment_id"),
            center=self.frame_ada_center if self.traj_inject == FRAME_ADA_INJECT else "none",
        )

    def _mock_traj_extra(self, batch: dict[str, Any]) -> torch.Tensor:
        frames = int(batch.get("num_frames") or self.num_frames)
        feat = features_from_batch(
            batch,
            frames,
            synthetic_if_missing=not self.require_traj,
            require=bool(self.require_traj),
            velocity=self.traj_velocity,
            scale=self.traj_translation_scale,
        )
        emb = self.action_embedder(feat)
        # Mock head is 32-d; Frame-Ada real out_dim is time_embed_dim.
        if emb.shape[-1] > 32:
            emb = emb[..., :32]
        return emb.mean(dim=0, keepdim=True)

    def _mock_step(self, batch: dict[str, Any]):
        x0 = batch.get("video_latents")
        if x0 is None:
            from echo_rw.h3_cache import make_synthetic_cache_item

            item = make_synthetic_cache_item(self.num_frames, self.height, self.width, with_traj=True)
            x0 = item["video_latents"]
            batch = {**item, **batch}
        x0 = torch.as_tensor(x0)
        if x0.ndim == 4:
            x0 = x0.unsqueeze(0)
        x0 = x0.to(dtype=torch.float32)
        eps = torch.randn_like(x0)
        u = sample_u(1, dtype=torch.float32, low=self.noise_u_low, high=self.noise_u_high)
        sigma = shift_sigma(u, VIDEO_SHIFT)
        xt = noise_xt(x0, eps, sigma)
        flat = xt.reshape(xt.shape[0], -1)
        tgt = dit_target(x0, eps, "pos").reshape(xt.shape[0], -1)
        dim = min(32, flat.shape[-1])
        head_in = flat[:, :32] if flat.shape[-1] >= 32 else nn.functional.pad(flat, (0, 32 - flat.shape[-1]))
        pred_u = self._mock_head(head_in)[:, :dim]
        prior = mse(pred_u, tgt[:, :dim])
        if self.action_embedder is None:
            return self._record_losses(cond=prior)
        extra = self._mock_traj_extra(batch).to(dtype=head_in.dtype)
        if self._should_drop_action():
            extra = extra * 0
        pred_c = self._mock_head(head_in + extra)[:, :dim]
        if self._use_cfg_distill():
            v_cfg = cfg_warp(pred_u.detach(), tgt[:, :dim], self.cfg_distill_scale)
            return self._record_losses(cond=mse(pred_c, v_cfg), uncond=prior)
        if self.guidance_fit:
            with torch.no_grad():
                pred_empty = self._mock_head(head_in + extra)[:, :dim]
            mixed = guidance_fit_pred(pred_c, pred_empty, self.guidance_fit_scale)
            return self._record_losses(cond=mse(mixed, tgt[:, :dim]))
        return self._record_losses(cond=mse(pred_c, tgt[:, :dim]))

    def sample_video(
        self,
        prompt: str,
        input_image=None,
        num_frames: int | None = None,
        steps: int = 50,
        seed: int = 1234,
        cfg_scale: float = 1.0,
        video: str | None = None,
        traj=None,
        start_frame=None,
        embodiment_id=None,
        video_decode_backend: str | None = None,
        pure_i2v: bool = False,
    ):
        frames = align_frame_count(int(num_frames or self.num_frames))
        if pure_i2v and (input_image is None or traj is not None or video is not None or embodiment_id is not None):
            raise ValueError("pure_i2v requires a first image and no video, trajectory or embodiment conditioning")
        # Distilled / no-action ckpts must stay at cfg=1. UniSim-style action CFG
        # (cond − uncond on dropped traj) is allowed when an action bind exists.
        action_cfg = bool(self.action_embedder is not None and float(cfg_scale) != 1.0)
        if float(cfg_scale) != 1.0 and not action_cfg and not pure_i2v:
            print(f"[h3] sample_cfg={cfg_scale} ignored; no action bind → sample at cfg=1", flush=True)
            cfg_scale = 1.0
        if self.cfg_distill and float(cfg_scale) != 1.0:
            print(f"[h3] sample_cfg={cfg_scale} ignored; distilled ckpt must sample at cfg=1", flush=True)
            cfg_scale = 1.0
        if self.action_embedder is not None and traj is None and not pure_i2v:
            raise RuntimeError(
                "sample_video(action_embed=True) needs traj= "
                "(sidecar path or camera-frame payload). Action is not optional at sample time."
            )
        if self.mock:
            from PIL import Image
            from echo_rw.h3_traj import parse_ood_traj, poses_to_features

            if self.action_embedder is not None and not pure_i2v:
                parsed = parse_ood_traj(traj, frames)
                feat = poses_to_features(
                    parsed["traj_poses"],
                    parsed["traj_gripper"],
                    num_frames=frames,
                    velocity=self.traj_velocity,
                    scale=self.traj_translation_scale,
                )
                _ = self.action_embedder(feat)
            return [Image.new("RGB", (self.width, self.height), (28, 28, 28)) for _ in range(frames)]
        from echo_rw.h3_taeh3 import resolve_video_decode_backend

        video_decode_backend = resolve_video_decode_backend(
            video_decode_backend if video_decode_backend is not None else getattr(self, "video_decode_backend", None)
        )
        return self._sample_real(
            prompt,
            input_image,
            frames,
            steps,
            seed,
            video=video,
            traj=traj,
            start_frame=start_frame,
            embodiment_id=embodiment_id,
            cfg_scale=float(cfg_scale),
            video_decode_backend=video_decode_backend,
            pure_i2v=pure_i2v,
        )

    def _ensure_vae(self) -> None:
        if self.pipe.video_vae is not None:
            return
        root = Path(self.spec.get("root") or os.environ.get("ECHO_H3_ROOT") or "./checkpoints/MiniMax-H3/FL2VA")
        print(f"[h3] lazy-loading VisualVAE from {root}", flush=True)
        self.pipe.video_vae = self._load_vae(root)
        device = self.pipe.device
        if str(device).startswith("cuda"):
            self.pipe.video_vae.to(device)

    @torch.no_grad()
    def _sample_real(
        self,
        prompt,
        input_image,
        num_frames,
        steps,
        seed,
        video=None,
        traj=None,
        start_frame=None,
        embodiment_id=None,
        cfg_scale: float = 1.0,
        *,
        video_decode_backend: str,
        pure_i2v: bool = False,
    ):
        from diffsynth.diffusion import FlowMatchScheduler
        from diffsynth.models.minimax_h3_dit import patchify_video
        from echo_rw.h3_flow import audio_latent_t, latent_hw, video_latent_t
        if input_image is not None or video_decode_backend == "h3-vae":
            self._ensure_vae()
        dit = self.pipe.dit
        dit.eval()
        try:
            device = self.pipe.device
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            lt = video_latent_t(num_frames)
            lh, lw = latent_hw(self.height, self.width)
            xt = torch.randn(1, 24, lt, lh, lw, generator=g, dtype=torch.float32).to(device=device, dtype=self.torch_dtype)
            ta = audio_latent_t(num_frames)
            at = torch.zeros(2, 32, ta, device=device, dtype=self.torch_dtype)
            import numpy as np
            from PIL import Image

            if input_image is None:
                # T+action2V: official T2VA pack (no cond rows). Text comes from
                # the PE cache when possible; do not invent a zero keyframe.
                embeds, tags, _ = self._encode_or_lookup_text(
                    prompt, [], video=video, start_frame=start_frame
                )
                key = None
            else:
                if not isinstance(input_image, Image.Image):
                    input_image = input_image.convert("RGB") if hasattr(input_image, "convert") else Image.fromarray(np.asarray(input_image))
                img = input_image.convert("RGB").resize((self.width, self.height), Image.LANCZOS)
                embeds, tags, _ = self._encode_or_lookup_text(
                    prompt, [img], video=video, start_frame=start_frame
                )
                # Always encode the provided first frame. Caption-only cache hits
                # share text across a task and must not reuse another episode's key.
                arr = torch.from_numpy(np.array(img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                z_key = self.pipe.video_vae.encode_video(
                    arr.to(device=device, dtype=torch.float32),
                    dtype=self.torch_dtype,
                    process_image=True,
                )
                key = patchify_video(z_key.to(device=device, dtype=self.torch_dtype))
                key = torch.as_tensor(key).to(device=device, dtype=self.torch_dtype)
            embeds = torch.as_tensor(embeds).to(device=device, dtype=self.torch_dtype)
            if embeds.ndim == 3:
                embeds = embeds[0]
            tags = torch.as_tensor(tags).to(device=device)
            if tags.ndim == 2:
                tags = tags[0]
            sched_v = FlowMatchScheduler("MiniMax-H3")
            sched_a = FlowMatchScheduler("MiniMax-H3")
            sched_v.set_timesteps(int(steps), shift=VIDEO_SHIFT)
            sched_a.set_timesteps(int(steps), shift=AUDIO_SHIFT)
            packed = self._pack(embeds, xt, at, tags, key)
            bind = uncond_text = None
            if pure_i2v:
                clear_action_hook_state(dit)
                if cfg_scale != 1.0:
                    empty_embeds, empty_tags, _ = self._encode_or_lookup_text("", [img])
                    empty_embeds = torch.as_tensor(empty_embeds, device=device, dtype=self.torch_dtype)
                    empty_tags = torch.as_tensor(empty_tags, device=device)
                    if empty_embeds.ndim == 3:
                        empty_embeds = empty_embeds[0]
                    if empty_tags.ndim == 2:
                        empty_tags = empty_tags[0]
                    uncond_text = self._pack(empty_embeds, xt, at, empty_tags, key), empty_embeds
            elif self.action_embedder is not None and self.traj_inject == EEF_XA_INJECT:
                if not (isinstance(traj, dict) and traj.get("convention") == "eef_v2"):
                    raise RuntimeError("eef_xa sampling needs traj={'convention': 'eef_v2', 'eef_v2': dict|None}")
                eef_s = traj.get("eef_v2")
                lt = int(packed["latent_t"])
                feat = eef_xa_features(eef_s, lt, self.eef_stats)
                refs = None
                if feat is not None and eef_s is not None and self.eef_xa_diff != "none":
                    import random

                    seed = int(traj.get("ref_seed") or 0)
                    refs = eef_xa_ref_feats(
                        eef_s,
                        lt,
                        self.eef_stats,
                        self.eef_xa_diff,
                        self.eef_ref_pool,
                        n_refs=self.eef_xa_n_refs,
                        exclude_video=traj.get("video"),
                        rng=random.Random(seed),
                    )

                def bind(drop: bool = False):
                    bind_eef_xa(
                        dit,
                        self.action_embedder,
                        packed,
                        None if drop else feat,
                        embodiment_id=embodiment_id,
                        ref_feats=None if drop else refs,
                    )

            elif self.action_embedder is not None and self.traj_inject == EEF_SPATIAL_INJECT:
                if not (isinstance(traj, dict) and traj.get("convention") == "eef_v2"):
                    raise RuntimeError(
                        "eef_spatial sampling needs traj={'convention': 'eef_v2', 'eef_v2': dict|None, 'video': ...}"
                    )
                eef_s = traj.get("eef_v2")
                video_s = traj.get("video") or video
                maps = None
                ref_maps = None
                # Probe / batch-eval: maps_path (synth) → ctrl_cache (cross-body) → scene cache.
                # Variants apply only when maps come from a sidecar (not a baked maps_path).
                from echo_rw.h3_eef_spatial import resolve_sample_maps

                maps = resolve_sample_maps(traj if isinstance(traj, dict) else None)
                base_variant = str(traj.get("map_variant") or "gt").lower()
                baked = bool(isinstance(traj, dict) and traj.get("maps_path"))
                if maps is not None and (not baked) and base_variant not in {"gt", ""}:
                    maps = control_map_variant(maps, base_variant)
                if maps is None and eef_s is not None and self.head_calib is not None:
                    calib_rec = self.head_calib.get(video_s)
                    if calib_rec is not None and self.head_calib.is_good(video_s):
                        maps = build_maps_for_batch(
                            eef_s,
                            calib_rec,
                            self.head_calib.clips_dir,
                            packed,
                            pixel_h=self.height,
                            pixel_w=self.width,
                        )
                if maps is not None and self.eef_spatial_diff == "hold":
                    held = control_map_variant(maps, "hold")
                    ref_maps = None if held is None else [held]

                def bind(drop: bool = False):
                    bind_spatial(
                        dit,
                        self.action_embedder,
                        packed,
                        None if drop else maps,
                        ref_maps=None if drop else ref_maps,
                    )

            elif self.action_embedder is not None and self.traj_inject == TRAJ_CTRL_INJECT:
                if traj is None:
                    raise RuntimeError(
                        "sample_video(traj_ctrl) needs traj= "
                        "(sidecar path or camera-frame payload)."
                    )
                from echo_rw.h3_traj import parse_ood_traj, poses_to_features

                force_drop = bool(isinstance(traj, dict) and traj.get("action_drop"))
                parsed = parse_ood_traj(traj, num_frames)
                feat = poses_to_features(
                    parsed["traj_poses"],
                    parsed["traj_gripper"],
                    num_frames=num_frames,
                    velocity=self.traj_velocity,
                    scale=self.traj_translation_scale,
                )

                def bind(drop: bool = False):
                    drop = bool(drop or force_drop)
                    bind_traj_ctrl(
                        dit,
                        self.action_embedder,
                        packed,
                        None if drop else feat,
                        embodiment_id=embodiment_id,
                    )

            elif self.action_embedder is not None:
                if traj is None:
                    raise RuntimeError(
                        "sample_video(action_embed=True) needs traj= "
                        "(sidecar path or camera-frame payload). Action is not optional at sample time."
                    )
                from echo_rw.h3_traj import parse_ood_traj, poses_to_features

                # CF variant ``null`` sets action_drop on the payload.
                force_drop = bool(isinstance(traj, dict) and traj.get("action_drop"))
                parsed = parse_ood_traj(traj, num_frames)
                feat = poses_to_features(
                    parsed["traj_poses"],
                    parsed["traj_gripper"],
                    num_frames=num_frames,
                    velocity=self.traj_velocity,
                    scale=self.traj_translation_scale,
                )
                sample_batch = {
                    "traj_poses": parsed["traj_poses"],
                    "traj_gripper": parsed["traj_gripper"],
                    "num_frames": num_frames,
                }

                def bind(drop: bool = False):
                    drop = bool(drop or force_drop)
                    gate = None
                    if self.traj_spatial_gate and not drop:
                        gate = spatial_gate_from_batch(
                            sample_batch,
                            packed,
                            num_frames,
                            height=self.height,
                            width=self.width,
                            sigma=self.traj_gate_sigma,
                        )
                    bind_action_rows(
                        dit,
                        self.action_embedder,
                        packed,
                        feat,
                        drop=drop,
                        gate=gate,
                        scale=self.traj_residual_scale,
                        mode=self.traj_inject,
                        embodiment_id=embodiment_id,
                        center=self.frame_ada_center if self.traj_inject == FRAME_ADA_INJECT else "none",
                    )

                if os.environ.get("ECHO_H3_ACTION_DIAG"):
                    bind(drop=True)
                bind()
            # Null / force-dropped probes stay at cfg=1 (no uncond branch to amplify).
            force_null = bool(isinstance(traj, dict) and traj.get("action_drop"))
            use_cfg = float(cfg_scale) if pure_i2v or (bind is not None and not force_null) else 1.0
            if bind is not None and float(use_cfg) != 1.0:
                print(f"[h3] action CFG sample_cfg={use_cfg} (UniSim-style drop-uncond)", flush=True)
            try:
                guidance = {"uncond_text": uncond_text} if uncond_text is not None else {}
                xt = self._denoise_packed(xt, at, packed, embeds, key, sched_v, sched_a,
                                          bind=bind, cfg_scale=use_cfg, **guidance)
            finally:
                clear_action_hook_state(dit)
            self.last_sample_latents = xt[0].detach().to("cpu", torch.float16)
            return self._decode_sample_latents(xt, num_frames, video_decode_backend)
        finally:
            dit.train()

    def _decode_sample_latents(self, latents, num_frames, backend: str):
        from echo_rw.h3_taeh3 import decode_ncthw_latents_taeh3

        started = time.perf_counter()
        if backend == "taeh3":
            frames = decode_ncthw_latents_taeh3(latents, device=self.pipe.device, dtype=self.torch_dtype)
            if frames.ndim != 5 or frames.shape[:3] != (1, 3, num_frames):
                raise ValueError(f"TAEH3 expected (1, 3, {num_frames}, H, W), got {tuple(frames.shape)}")
            if not torch.isfinite(frames).all():
                raise ValueError("TAEH3 decoded nonfinite pixels")
        elif backend == "h3-vae":
            frames = self.pipe.video_vae.decode_video(latents, dtype=self.torch_dtype)
        else:
            raise ValueError(f"Unknown H3 video decode backend {backend!r}")
        images = self._frames_to_pils(frames)
        if backend == "taeh3" and len(images) != num_frames:
            raise ValueError(f"TAEH3 expected {num_frames} PIL frames, got {len(images)}")
        self.last_sample_decode_backend = backend
        self.last_sample_decode_num_frames = len(images)
        self.last_sample_decode_elapsed_s = time.perf_counter() - started
        return images

    def _denoise_packed(self, xt, at, packed, embeds, key, sched_v, sched_a, bind=None, cfg_scale=1.0,
                        uncond_text=None):
        """Denoise with either dropped-action CFG or empty-text CFG, keeping the first image fixed."""
        n = len(sched_v.sigmas)
        log_every = int(os.environ.get("ECHO_H3_SAMPLE_LOG", "0") or 0)
        s = float(cfg_scale)
        # Opt-in inference only. Defaults and the original non-cache loop below
        # remain unchanged; each sample gets new, separate cond/uncond caches.
        self.last_dbcache_stats = None
        if uncond_text is None and os.environ.get("ECHO_H3_DBCACHE", "0").lower() in {"1", "true", "yes"}:
            from echo_rw.h3_dbcache import H3DBCache

            with H3DBCache(self.pipe.dit, packed, threshold=float(os.environ.get("ECHO_H3_DBCACHE_THRESHOLD", "0.05"))) as cache:
                for i in range(n):
                    t_v = float(1.0 - sched_v.sigmas[i])
                    t_a = float(1.0 - sched_a.sigmas[i])
                    outputs = cache.evaluate(
                        i, n, lambda: self._model_fn(xt, at, packed, embeds, t_v, t_a, key),
                        bind=bind, cfg=bind is not None and s != 1.0,
                    )
                    v_fn, a_fn = outputs[0]
                    if len(outputs) == 2:
                        v_u, a_u = outputs[1]
                        v_fn, a_fn = cfg_warp(v_u, v_fn, s), cfg_warp(a_u, a_fn, s)
                    sigma = sched_v.sigmas[i]
                    sigma_n = sched_v.sigmas[i + 1] if i + 1 < n else 0.0
                    sigma_a = sched_a.sigmas[i]
                    sigma_an = sched_a.sigmas[i + 1] if i + 1 < n else 0.0
                    xt = xt + v_fn * (float(sigma_n) - float(sigma))
                    at = at + a_fn * (float(sigma_an) - float(sigma_a))
                self.last_dbcache_stats = cache.stats()
            return xt
        for i in range(n):
            if log_every > 0 and (i == 0 or (i + 1) % log_every == 0 or i + 1 == n):
                print(f"[h3] denoise {i + 1}/{n}", flush=True)
            t_v = float(1.0 - sched_v.sigmas[i])
            t_a = float(1.0 - sched_a.sigmas[i])
            if uncond_text is not None and s != 1.0:
                packed_u, embeds_u = uncond_text
                v_c, a_c = self._model_fn(xt, at, packed, embeds, t_v, t_a, key)
                v_u, a_u = self._model_fn(xt, at, packed_u, embeds_u, t_v, t_a, key)
                v_fn = cfg_warp(v_u, v_c, s)
                a_fn = cfg_warp(a_u, a_c, s)
            elif bind is not None and s != 1.0:
                bind(drop=False)
                v_c, a_c = self._model_fn(xt, at, packed, embeds, t_v, t_a, key)
                bind(drop=True)
                v_u, a_u = self._model_fn(xt, at, packed, embeds, t_v, t_a, key)
                v_fn = cfg_warp(v_u, v_c, s)
                a_fn = cfg_warp(a_u, a_c, s)
            else:
                if bind is not None:
                    bind()
                v_fn, a_fn = self._model_fn(xt, at, packed, embeds, t_v, t_a, key)
            sigma = sched_v.sigmas[i]
            sigma_n = sched_v.sigmas[i + 1] if i + 1 < len(sched_v.sigmas) else torch.tensor(0.0)
            xt = xt + v_fn * (float(sigma_n) - float(sigma))
            sigma_a = sched_a.sigmas[i]
            sigma_an = sched_a.sigmas[i + 1] if i + 1 < len(sched_a.sigmas) else torch.tensor(0.0)
            at = at + a_fn * (float(sigma_an) - float(sigma_a))
        return xt

    def _encode_or_lookup_text(self, prompt: str, images, video: str | None = None, start_frame=None):
        if self.cache_dir:
            hit = self._lookup_prompt_cache(prompt, video=video, start_frame=start_frame)
            if hit is not None:
                return hit
        if self.pipe.text_encoder is None:
            raise _missing(
                "no cached prompt_embeds for this caption; run prepare_h3_cache.py --probes "
                "or set backend_h3.cache_dir"
            )
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PromptEmbedder

        out = MiniMaxH3Unit_PromptEmbedder().process(self.pipe, prompt=prompt, keyframe_prepared_images=images)
        return out["prompt_embeds"], out["text_token_tags"], None

    def _lookup_prompt_cache(self, prompt: str, video: str | None = None, start_frame=None):
        from echo_rw.h3_cache import find_prompt_cache_row, load_cache_item, read_index

        index = Path(self.spec.get("prompt_index") or Path(self.cache_dir) / "index.jsonl")
        if not index.is_file():
            return None
        hit = find_prompt_cache_row(read_index(index), prompt, video=video, start_frame=start_frame)
        if hit is None:
            return None
        pt = hit.get("cache") or hit.get("path")
        if not pt:
            return None
        path = Path(pt)
        if not path.is_file():
            path = Path(self.cache_dir) / path
        if not path.is_file():
            return None
        text_dir = self.spec.get("text_sidecar_dir")
        if text_dir:
            from echo_rw.h3_text_shot import load_text_sidecar, text_sidecar_path

            side = text_sidecar_path(text_dir, path)
            try:
                item = load_text_sidecar(side) if side.is_file() else load_cache_item(path)
            except Exception:
                item = load_cache_item(path)
        else:
            item = load_cache_item(path)
        device = self.pipe.device
        embeds = item["prompt_embeds"].to(device=device, dtype=self.torch_dtype)
        if embeds.ndim == 3:
            embeds = embeds[0]
        tags = item["text_token_tags"].to(device=device)
        if tags.ndim == 2:
            tags = tags[0]
        return embeds, tags, None

    def _frames_to_pils(self, frames: torch.Tensor):
        from PIL import Image

        x = frames.detach().float().cpu()
        if x.ndim == 5:
            x = x[0]
        if x.shape[0] in {1, 3}:
            x = x.permute(1, 0, 2, 3)
        x = x.clamp(0, 1)
        out = []
        for t in range(x.shape[0]):
            arr = (x[t].permute(1, 2, 0).numpy() * 255.0).astype("uint8")
            out.append(Image.fromarray(arr, mode="RGB"))
        return out
