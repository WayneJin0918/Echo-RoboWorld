"""Opt-in, action-preserving H3 LoRA distillation; never called by SFT.

One frozen merged robot DiT, teacher / student / fake roles. Entity_pair uses
decoded RGB trajectories, paired GT/hold targets and complete audio/video VJP
replay with raw deployment weights. CFG_residual instead matches same-map
student cond/gain0 differences to the teacher's CFG4 gain, with absolute/null
anchors and single-branch CFG1 deployment. The separate legacy
regression-only traj_consistency objective adds EMA buffers and zero-residual
endpoint-time conditioning, without a fake/DMD transition. Only trainable
adapters have optimizer state. Raw H3 velocity is
data-ward: x_next = x + (sigma - sigma_next) * v, x0_hat = x + sigma*v.
Dense_sparse_paired is a separate regression-only course: shared native8
state/noise/maps/time, dense CFG4 video velocity → Triton student velocity.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
from echo_rw.h3_posttrain_contracts import (ALIGNMENT_VERSION, REFERENCE_VERSION, CFG_RESIDUAL_PARAMETERIZATION,
    EXITSTEP_REGRESSION_ACCEPTANCE, is_exitstep_on_policy,
    RNG_CONTRACT, file_sha256, run_contract, validate_resume_checkpoint, adapter_header, resolved_episode_key)
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from echo_rw.h3_flow import AUDIO_SHIFT, VIDEO_SHIFT, audio_latent_t, shift_sigma, video_latent_t
from echo_rw.h3_sparse_paired import (OBJECTIVE as PAIRED_OBJECTIVE, MIN_STEPS as PAIRED_MIN_STEPS,
    MAX_STEPS as PAIRED_MAX_STEPS, validate_lineage_path, validate_init_checkpoint)
from echo_rw.h3_eef_spatial import (
    bind_spatial, build_maps_for_batch, control_map_variant, load_precomputed_maps,
    spatial_heat_gate_for_x0,
)

ROOT = Path(__file__).resolve().parents[2]
TEACHER = ROOT / "outputs/sft_h3_32gpu_v0_velocity/step_005061"
INDEX = ROOT / "cache/h3_robot10s_v2_f243_24fps/index_train_dmd_teacher191h.jsonl"
PROTECTED_TEACHERS = (TEACHER, ROOT / "outputs/sft_h3_64gpu_v3_follow_old_agibot_fb_ep3411_restart_20261031/step_005061")
TRAJCONS_EMA_DECAY = 0.999  # Part of the target definition, never a sweep axis.
TRAJCONS_LOSS = "fp32_span_normalized_displacement"
SMOKE_SELECTION_SEED = 20261029
SMOKE_SCAN_LIMIT = 256
SMOKE_SELECTION_PROTOCOL = "seeded_permutation_nonzero_control_prefix_v1"
SMOKE_LORA_B_INIT_SEED = 20261104
SMOKE_LORA_B_INIT_STD = 1e-3
CFG_RESIDUAL_WEIGHTS = dict(residual=1.0, absolute=0.25, null=0.25)


def cfg_residual_losses(sc, su, vc, vu, gate=None):
    """Same-map CFG gain, NOT a GT-minus-hold control-map contrast.

    Tuples contain video and optional audio. Each term is averaged over the
    available AV modalities, with the EEF heat gate applied to video only.
    Teacher differences and student gaps are formed in fp32, before Huber.
    """
    terms = {key: [] for key in CFG_RESIDUAL_WEIGHTS}
    residual_l1, student_l1, teacher_l1 = [], [], []
    for i, (c, u, tc, tu) in enumerate(zip(sc, su, vc, vu, strict=True)):
        if i and any(value is None for value in (c, u, tc, tu)):
            continue
        # Promote each student output ONCE: residual and anchor derivatives
        # must add in fp32 before crossing the shared bf16 output boundary.
        c, u = c.float(), u.float()
        tc, tu = tc.detach().float(), tu.detach().float()
        residual, gap = 4 * (tc - tu), c - u
        modality_gate = gate if i == 0 else None
        terms["residual"].append(normalized_huber(gap, residual, modality_gate))
        terms["absolute"].append(normalized_huber(c, tu + residual, modality_gate))
        terms["null"].append(normalized_huber(u, tu, modality_gate))
        residual_l1.append((gap.detach() - residual).abs().mean())
        student_l1.append(gap.detach().abs().mean())
        teacher_l1.append(residual.abs().mean())
    terms = {key: torch.stack(values).mean() for key, values in terms.items()}
    student_gap, teacher_gap = torch.stack(student_l1).mean(), torch.stack(teacher_l1).mean()
    metrics = dict(cfg_residual_l1=float(torch.stack(residual_l1).mean()),
        student_gap_l1=float(student_gap), teacher_gap_l1=float(teacher_gap),
        ratio=float(student_gap / teacher_gap.clamp_min(1e-8)),
        cfg_residual_loss=float(terms["residual"].detach()),
        cfg_residual_abs_loss=float(terms["absolute"].detach()),
        cfg_residual_null_loss=float(terms["null"].detach()),
        cfg_residual_modalities=len(residual_l1))
    return sum(CFG_RESIDUAL_WEIGHTS[key] * value for key, value in terms.items()), metrics


def normalized_huber(pred, target, gate=None, *, scale=None, floor=0.1):
    """Dimensionless regression; detached per-example scale, bounded influence.

    Unlike latent MSE, dL/dpred is bounded by W/(N*mean(W)*scale).
    Normalize BEFORE subtracting, and use a rescaled reduction so large finite
    latents cannot overflow a square or the normalizer's sum. Critics/scale
    never receive gradients. ``scale`` lets both sides of an action contrast
    use exactly the same normalizer.
    """
    if floor <= 0:
        raise ValueError("normalization floor must be positive")
    with torch.no_grad():
        target = target.detach().float()
        dims = tuple(range(1, target.ndim)) if target.ndim > 1 else (0,)
        if scale is None:
            magnitude = target.abs()
            peak = magnitude.amax(dim=dims, keepdim=True).clamp_min(floor)
            scale = peak * (magnitude / peak).mean(dim=dims, keepdim=True)
        scale = torch.as_tensor(scale, device=pred.device, dtype=torch.float32).detach().clamp_min(floor)
    error = pred.float() / scale - target / scale
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=1.0)
    if gate is not None:
        weight = 1 + 8 * gate.detach().float()
        loss = loss * (weight / weight.mean())
    return loss.mean()


def trajectory_displacement_loss(pred, target, state, span, gate=None):
    """Same cross-state consistency, in interval-response rather than latent units.

    The common state must not set the scale, and a short t->s must not hide a
    missing guided displacement behind a span-squared loss. This is NOT a
    same-state teacher velocity label: target still includes the guided t->t'
    transition and the detached EMA t'->s map. Each modality has its own span.
    """
    span = float(span)
    if not math.isfinite(span) or span <= 0:
        raise ValueError("trajectory loss requires a finite positive sigma span")
    origin = state.detach().float()
    response = (pred.float() - origin) / span
    target_response = (target.detach().float() - origin) / span
    loss = normalized_huber(response, target_response, gate)
    l1 = (response.detach() - target_response).abs().mean()
    return loss, l1


def validate_training_args(args):
    """Fail before CUDA/model loading; endpoint unrolls need a safe LR too."""
    if getattr(args, "enable_paired_regression", False) and args.regression_objective != PAIRED_OBJECTIVE:
        raise ValueError("paired regression opt-in cannot enable other courses or DMD")
    if args.student_attn == "vsa_triton":
        if args.vsa_tile_size != 64 or not math.isfinite(args.vsa_sparsity) or not 0 <= args.vsa_sparsity < 1:
            raise ValueError("student VSA requires tile64 / finite sparsity in [0,1)")
        if (args.regression_objective not in ("on_policy", PAIRED_OBJECTIVE) or args.teacher_cfg != 4
                or args.student_steps != 8 or args.mix_steps or args.resume):
            raise ValueError("student VSA currently supports fresh on_policy / native8 / CFG4 only")
        if os.environ.get("DISABLE_MMA_V3") != "1":
            raise ValueError("student VSA requires DISABLE_MMA_V3=1")
    elif args.vsa_sparsity != 0 or args.vsa_tile_size != 64:
        raise ValueError("VSA flags cannot be silently ignored by dense student")
    if args.regression_objective == PAIRED_OBJECTIVE:
        if (not args.enable_paired_regression or args.enable_dmd
                or args.stage != "regression" or args.student_attn != "vsa_triton"
                or args.fake_rank or args.fake_blocks or args.fake_warmup or args.fake_updates
                or args.fake_exit_banks != 1 or args.anchor_weight or args.action_delta_weight
                or args.teacher_substeps != 1 or args.regression_steps != args.steps
                or args.horizons != "22,56" or args.bounded_diag):
            raise ValueError("dense_sparse_paired requires regression-only / native8 CFG4 / no fake,DMD,anchor,substeps / 22,56")
        if not args.smoke and not PAIRED_MIN_STEPS <= args.steps <= PAIRED_MAX_STEPS:
            raise ValueError("paired formal arm steps must be 500..2000")
        if not args.smoke and (os.environ.get("DMD_PROBE", "1") != "1"
                or os.environ.get("DMD_PROBE_EVERY", "250") != "250"
                or os.environ.get("DMD_REGRESSION_GATE", "strict") != "observe"):
            raise ValueError("paired course requires probe=1 / every250 / observe (never DMD gate)")
        for name, value in (("CFG_DISTILL", "false"), ("TRAJ_INJECT", "eef_spatial"),
                            ("VIDEO_SHIFT", "12"), ("AUDIO_SHIFT", "3")):
            if os.environ.get(name, value) != value:
                raise ValueError(f"paired course fixes {name}={value}")
        validate_lineage_path(args, ROOT)
    elif getattr(args, "paired_init_from", None):
        raise ValueError("paired init is forbidden outside the dense_sparse_paired course")
    if args.teacher_cfg not in (1, 4):
        raise ValueError("teacher-cfg must be 1 or 4")
    if args.fake_exit_banks not in (1, 8):
        raise ValueError("fake-exit-banks must be 1 or 8")
    if args.fake_exit_banks == 8:
        if (args.student_steps != 8 or args.mix_steps or args.teacher_cfg != 4
                or args.dmd_readout != "x0" or args.stage == "regression"
                or args.fake_rank < 1 or args.fake_blocks < 1):
            raise ValueError("exit fake banks require shared native8 / CFG4 gain0 / x0 / trainable DMD")
        if not args.smoke and (os.environ.get("DMD_PROBE", "1") != "1"
                or os.environ.get("DMD_PROBE_EVERY", "250") != "250"
                or os.environ.get("DMD_REGRESSION_GATE", "strict") not in (
                    ("strict", "observe") if is_exitstep_on_policy(args) else ("strict",))):
            raise ValueError("exit fake banks require probe=1 / every=250 / strict or exitstep observe step-500 gate")
        if args.stage == "both" and args.steps <= args.regression_steps:
            raise ValueError("exit fake banks need steps > regression-steps to actually train fake")
    if os.environ.get("ECHO_H3_INIT_FROM"):
        raise ValueError("DMD forbids external/community initialization")
    if not 1 <= args.control_scan_max_candidates <= SMOKE_SCAN_LIMIT:
        raise ValueError("control scan limit must be within 1..256")
    if args.regression_objective == "endpoint" and args.regression_lr > 1e-5:
        raise ValueError("legacy endpoint regression requires regression-lr <= 1e-5")
    if args.action_delta_weight < 0 or not math.isfinite(args.action_delta_weight):
        raise ValueError("action-delta-weight must be finite and nonnegative")
    if args.action_delta_weight and args.regression_objective != "on_policy":
        raise ValueError("action contrast requires on_policy regression")
    if args.regression_objective == "cfg_residual":
        if args.teacher_cfg != 4 or args.action_delta_weight != 0:
            raise ValueError("cfg_residual requires teacher-cfg=4 and action-delta-weight=0")
        if args.stage != "regression" or args.mix_steps:
            raise ValueError("cfg_residual requires regression-only / single CFG1 deployment grid")
        if not getattr(args, "smoke", False) and (
                os.environ.get("DMD_PROBE", "1") != "1"
                or os.environ.get("DMD_PROBE_EVERY", "250") != "250"
                or os.environ.get("DMD_REGRESSION_GATE", "strict") != "strict"):
            raise ValueError("cfg_residual requires probe=1 / every=250 / strict step-500 D22 gate")
    if args.regression_objective == "meanflow" and args.teacher_substeps < 2:
        raise ValueError("meanflow requires teacher-substeps >= 2")
    if args.regression_objective == "entity_pair":
        smoke = getattr(args, "smoke", False)
        if (args.stage != "regression" or args.student_steps != 8 or args.mix_steps or args.resume
                or (not smoke and (args.steps != 3000 or args.regression_steps < 500))):
            raise ValueError("entity_pair requires fresh regression-only / 3000 steps / complete 8-step paths / step-500 gate")
        if (args.lora_rank != 16 or args.lora_blocks != 16
                or args.lora_targets != "to_qkv,to_out,linear_1,linear_2"):
            raise ValueError("entity_pair fixes r16 / first 16 blocks / existing LoRA targets")
        if (args.regression_lr > 1e-5 or args.fake_rank or args.fake_blocks
                or args.fake_warmup or args.anchor_weight or args.action_delta_weight):
            raise ValueError("entity_pair requires lr <= 1e-5, no fake/anchor/local action-delta")
        if Path(args.index).resolve() != INDEX.resolve() or (
                args.horizons != "22,56" and not (smoke and args.horizons in ("5", "22"))):
            raise ValueError("entity_pair requires teacher191h index and prefix horizons 22,56")
        if not smoke and (os.environ.get("DMD_PROBE", "1") != "1" or
                          os.environ.get("DMD_PROBE_EVERY", "250") != "250"):
            raise ValueError("entity_pair requires DMD_PROBE=1 / DMD_PROBE_EVERY=250")
        if not smoke:
            # main() still instantiates RGBGeometryReader with bootstrap scales.
            # Do not let a formal run bypass failed C2 merely by using the
            # existing launcher. A future certified-reader integration needs
            # its own review; no environment flag can bless this implementation.
            raise ValueError("entity_pair production blocked: C2 reader is uncalibrated; only bounded smoke is supported")
    if args.regression_objective == "traj_consistency":
        if (args.stage != "regression" or args.steps != 3000 or args.regression_steps < 500
                or args.student_steps != 8 or args.mix_steps or args.resume):
            raise ValueError("traj_consistency requires fresh regression-only / 3000 steps / 8 intervals / step-500 gate")
        if (args.lora_rank != 16 or args.lora_blocks != 16
                or args.lora_targets != "to_qkv,to_out,linear_1,linear_2"):
            raise ValueError("traj_consistency fixes r16 / first 16 blocks / existing LoRA targets")
        if args.trajcons_substeps < 2:
            raise ValueError("traj_consistency needs interior adjacent points: trajcons-substeps >= 2")
        if args.horizons != "22,56" or Path(args.index).resolve() != INDEX.resolve():
            raise ValueError("traj_consistency requires teacher191h index and horizons 22,56")
        if os.environ.get("DMD_PROBE", "1") != "1" or os.environ.get("DMD_PROBE_EVERY", "250") != "250":
            raise ValueError("traj_consistency requires DMD_PROBE=1 / DMD_PROBE_EVERY=250")
    bounded = getattr(args, "bounded_diag", False)
    if bounded:
        if (getattr(args, "smoke", False) or args.resume or args.stage != "regression"
                or not 3 <= args.steps <= 100 or args.regression_steps != args.steps):
            raise ValueError("bounded-diag requires fresh regression-only / steps=regression-steps within 3..100 / not smoke")
        if (args.teacher_cfg != 1 or args.regression_objective != "meanflow"
                or args.teacher_substeps < 2 or args.mix_steps or args.student_steps != 8
                or args.horizons != "22,56" or args.action_delta_weight or args.fake_rank
                or args.fake_blocks or args.fake_warmup or args.anchor_weight
                or args.regression_lr > 1e-5 or args.lr > 1e-5):
            raise ValueError("bounded-diag requires CFG1 meanflow>=2 / 8-step / 22,56 / lr<=1e-5 / no fake, anchor or adelta")
        for name in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "NNODES", "PET_NNODES", "NUM_MACHINES"):
            if os.environ.get(name, "1") != "1":
                raise ValueError("bounded-diag requires single machine and single GPU")
        for name in ("RANK", "LOCAL_RANK", "NODE_RANK", "PET_NODE_RANK", "MACHINE_RANK", "GROUP_RANK"):
            if os.environ.get(name, "0") != "0":
                raise ValueError("bounded-diag requires rank zero on one machine")
        if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "4":
            raise ValueError("bounded-diag requires explicit physical GPU 4")
        if os.environ.get("DMD_PROBE", "1") != "0":
            raise ValueError("bounded-diag requires DMD_PROBE=0; not a step500 quality gate")
        if not Path(args.out).resolve().parent == ROOT / "outputs" or not Path(args.out).name.startswith("diag_h3_dmd_cfg1_"):
            raise ValueError("bounded-diag output must be a fresh outputs/diag_h3_dmd_cfg1_* directory, never formal/local500/32")
    elif getattr(args, "smoke", False):
        if not 1 <= args.steps <= 2 or args.stage == "both" or args.resume:
            raise ValueError("explicit smoke requires one stage, at most two steps, no resume")
    else:
        if args.stage == "dmd" and not args.resume:
            raise ValueError("fresh DMD forbidden: mandatory step-500 regression gate has not passed")
        if args.steps < 500 or args.regression_steps < 500:
            raise ValueError("formal jobs require >=500 regression steps and step-500 gate; use explicit bounded smoke")
        if args.horizons != "22,56":
            raise ValueError("formal jobs require registered horizons 22,56")
        if os.environ.get("DMD_PROBE", "1") == "0":
            raise ValueError("mandatory step-500 regression gate cannot be disabled with DMD_PROBE=0")
    for name in ("lr", "regression_lr", "fake_lr"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    out = Path(args.out).resolve()
    if not out.is_relative_to(ROOT / "outputs") or any(
            out == t.parent or out.is_relative_to(t.parent.resolve()) for t in PROTECTED_TEACHERS):
        raise ValueError("output must be a new directory outside both protected teachers")


def euler_grid(steps: int, shift: float = VIDEO_SHIFT) -> torch.Tensor:
    if steps not in (4, 8):
        raise ValueError("student supports only 4 or 8 Euler steps")
    return shift_sigma(torch.linspace(1, 0, steps + 1), shift)


def crop_prefix(item: dict, maps: torch.Tensor, frames: int) -> tuple[dict, torch.Tensor]:
    """Slice time BEFORE bind; never resize a 10s trajectory to a short horizon.

    Prefix/full-clip selection preserves the cached first-frame image reference.
    Arbitrary rebased windows need a newly encoded reference, not present here.
    """
    source_frames = int(item["num_frames"])
    full_clip = frames == source_frames == 243
    if (frames < 5 or frames % 17 != 5 or frames > source_frames
            or (frames == 243 and not full_clip)):
        raise ValueError(f"invalid 17n+5 prefix or full 243-frame clip: {frames}")
    lt = video_latent_t(frames)
    src_lt = video_latent_t(source_frames)
    z = item["video_latents"]
    if z.shape[-3] != src_lt or maps.shape[0] != src_lt:
        raise ValueError("source map / video latent timeline mismatch")
    out = dict(item)
    out["video_latents"] = z[..., :lt, :, :].contiguous()
    out["audio_latents"] = item["audio_latents"][..., :audio_latent_t(frames)].contiguous()
    for k in ("traj_poses", "traj_gripper"):
        if k in out:
            out[k] = out[k][:frames].clone()
    if out.get("eef_v2"):
        out["eef_v2"] = {
            k: v[:frames].clone() if torch.is_tensor(v) and v.ndim and
            v.shape[0] == int(item["num_frames"]) else v
            for k, v in out["eef_v2"].items()
        }
    out["num_frames"] = frames
    out["action_drop"] = False
    # No downstream sidecar lookup may reintroduce the uncropped map.
    out.pop("cache", None)
    return out, maps[:lt].contiguous()


class RoleLinear(nn.Module):
    """Frozen linear plus zero-B LoRA banks; student_null has no adapter bank."""
    def __init__(self, base: nn.Linear, student_rank: int, fake_rank: int, fake_exit_banks=1):
        super().__init__()
        if fake_exit_banks not in (1, 8):
            raise ValueError("fake-exit-banks must be 1 or 8")
        self.fake_exit_banks = fake_exit_banks
        self.base = base.requires_grad_(False)
        self.role = "teacher"
        self.a = nn.ParameterDict()
        self.b = nn.ParameterDict()
        self.register_buffer("ema_a", None)
        self.register_buffer("ema_b", None)
        fake_roles = ["fake"] if fake_exit_banks == 1 else [f"fake_exit_{i}" for i in range(8)]
        for role, rank in [("student", student_rank)] + [(role, fake_rank) for role in fake_roles]:
            if rank:
                self.a[role] = nn.Parameter(torch.empty(rank, base.in_features,
                    device=base.weight.device, dtype=torch.float32))
                self.b[role] = nn.Parameter(torch.zeros(base.out_features, rank,
                    device=base.weight.device, dtype=torch.float32))
                nn.init.kaiming_uniform_(self.a[role], a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if self.role == "ema" and self.ema_a is not None:
            a, b = self.ema_a, self.ema_b
        elif self.role in self.a:
            a, b = self.a[self.role], self.b[self.role]
        else:
            return y
        # Master weights stay fp32. Multiply and add in fp32, then cast the sum
        # once at the frozen bf16 boundary. Casting A/B before the matmul drops
        # the CFG residual on the way back into the base activation.
        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            delta = F.linear(F.linear(x.float(), a), b)
        return (y.float() + delta).to(dtype=y.dtype)


class EndpointTimeEmbedder(nn.Module):
    """Zero-residual paired current/end-time conditioning of the packed DiT.

    The native time embedding is unchanged for teachers/legacy objectives.
    One shared fp32 projection adds the paired (sigma_v, sigma_a, s_v, s_a)
    context to the native time embeddings, without another DiT query. Native
    block checkpointing captures these embeddings as graph inputs.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.student = nn.Linear(4, base.proj_out.out_features, bias=False,
                                 device=base.proj_out.weight.device, dtype=torch.float32)
        nn.init.zeros_(self.student.weight)
        self.register_buffer("ema_weight", self.student.weight.detach().clone())
        self.context = None
        self.role = "teacher"

    def forward(self, t, *, dtype):
        embedded = self.base(t, dtype=dtype)
        if self.context is None or self.role == "teacher":
            return embedded
        weight = self.ema_weight if self.role == "ema" else self.student.weight
        with torch.autocast(device_type=weight.device.type, enabled=False):
            features = torch.tensor(self.context, device=weight.device, dtype=torch.float32)
            residual = F.linear(features, weight)
        return (embedded.float() + residual).to(embedded.dtype)


def role_checkpoint_forward(block, spatial_owner, *args, **kwargs):
    """Capture immutable bank identities in the checkpoint's replay closure.

    Never read ambient role at backward time. Restore roles/payload even when
    non-reentrant checkpoint replay raises its internal early-stop exception.
    """
    from torch.utils.checkpoint import checkpoint
    original = block._dmd_original_forward
    if not torch.is_grad_enabled():
        return original(*args, **kwargs)
    roles = tuple((layer, layer.role) for layer in block.modules() if isinstance(layer, RoleLinear))
    sparse_roles = tuple((adapter, adapter.role) for adapter in
                         getattr(spatial_owner, "_echo_vsa_adapters", ()))
    payload = getattr(spatial_owner, "_echo_spatial", None)

    def replay(*inputs, **kw):
        previous = tuple((layer, layer.role) for layer, _ in roles)
        previous_sparse = tuple((adapter, adapter.role) for adapter, _ in sparse_roles)
        previous_payload = getattr(spatial_owner, "_echo_spatial", None)
        try:
            for layer, role in roles:
                layer.role = role
            for adapter, role in sparse_roles:
                adapter.role = role
            spatial_owner._echo_spatial = payload
            return original(*inputs, **kw)
        finally:
            for layer, role in previous:
                layer.role = role
            for adapter, role in previous_sparse:
                adapter.role = role
            spatial_owner._echo_spatial = previous_payload

    return checkpoint(replay, *args, use_reentrant=False, **kwargs)


def inject_roles(dit, rank: int, fake_rank: int, blocks: int, targets: str, *, fake_blocks=None,
                 fake_exit_banks=1, role_checkpointing=False):
    from echo_rw.backends.h3_train import resolve_lora_targets
    layers = []
    fake_blocks = blocks if fake_blocks is None else fake_blocks
    if not 0 <= fake_blocks <= blocks <= len(dit.blocks):
        raise ValueError("require 0 <= fake blocks <= student blocks <= DiT blocks")
    target_set = set(resolve_lora_targets(targets))
    for i, block in enumerate(dit.blocks):
        if i >= blocks:
            break
        for name, child in list(block.named_modules()):
            if isinstance(child, nn.Linear) and any(name == t or name.endswith("."+t) for t in target_set):
                parent_name, _, attr = name.rpartition(".")
                parent = block.get_submodule(parent_name) if parent_name else block
                layer = RoleLinear(child, rank, fake_rank if i < fake_blocks else 0, fake_exit_banks)
                setattr(parent, attr, layer)
                layers.append(layer)
    if not layers:
        raise ValueError("no LoRA target modules found")
    if fake_rank or role_checkpointing:
        # Replace native block checkpointing, keeping module/key layout intact.
        # Native wrappers capture only the module, not its selected LoRA role.
        for block in dit.blocks:
            block._dmd_original_forward = block.forward
            block.forward = lambda *a, _block=block, **kw: role_checkpoint_forward(_block, dit, *a, **kw)
        dit._dmd_role_checkpointing = True
    return layers


def score_from_velocity(x, v, sigma: float):
    # z=(1-sigma)y+sigma*eps; score=-E[eps|z]/sigma.
    return -(x.float() - (1 - sigma) * (x.float() + sigma * v.float())) / sigma**2


def dmd_surrogate(y, real_v, fake_v, noisy, sigma: float, gate=None):
    """Stopgrad score difference gives the (weighted) reverse-KL gradient.

    Do NOT backpropagate through critics; loss value is a gradient surrogate,
    not a numerical KL estimate. Normalize as DMD by teacher denoising error.
    """
    with torch.no_grad():
        real_x0 = noisy.float() + sigma * real_v.float()
        norm = (y.detach().float() - real_x0).abs().mean().clamp_min(0.01)
        # Multiply canonical (1-sigma)*(s_fake-s_real) by sigma^2/(1-sigma)^2:
        # normalized x0 difference, avoiding endpoint singularities.
        g = (sigma * (fake_v.float() - real_v.float()) / norm).clamp(-10, 10)
    error = (y.float() - (y.float() - g).detach()).square()
    if gate is not None:
        weight = 1 + 8 * gate.float()
        return 0.5 * (error * weight).mean() / weight.mean()
    return 0.5 * error.mean()


def freeze_spatial_embedder(backend):
    """Freeze loaded weights, not native per-sample alignment updates."""
    backend._dmd_alignment_stats = {
        name: getattr(backend.action_embedder, name).detach().clone()
        for name in ("c_mean", "c_var", "c_count")
    }
    backend.action_embedder.requires_grad_(False).train()


def configure_student_attention(dit, args):
    """Shared formal/smoke connection; flags are consumed, never decorative."""
    if args.student_attn == "dense":
        return ()
    from echo_rw.h3_vsa_adapter import attach_student_vsa
    from echo_rw.h3_vsa_triton_student import load_official_triton
    # Fail before training if the local pinned source is missing/modified.
    load_official_triton(str(Path(args.vsa_fastvideo_root).resolve()))
    return attach_student_vsa(dit, sparsity=args.vsa_sparsity,
                              tile_size=args.vsa_tile_size, fastvideo_root=args.vsa_fastvideo_root)


def make_backend(device: str, teacher: Path):
    """Strict streamed load of ONLY the merged robot teacher; no base downloads."""
    import yaml
    from safetensors import safe_open
    from safetensors.torch import load_file
    from echo_rw.backends.h3_train import H3TrainingModule, _PipeView, _ensure_diffsynth
    from echo_rw.h3_eef_spatial import EefSpatialModule, HeadCalibIndex, attach_spatial_embed

    cfg = yaml.safe_load((teacher.parent / "train.yaml").read_text())
    if cfg["recipe"]["traj_inject"] != "eef_spatial" or cfg["recipe"].get("cfg_distill"):
        raise ValueError("requires eef_spatial teacher with cfg_distill disabled")
    if cfg["recipe"]["loss_prediction"] != "velocity":
        raise ValueError("requires velocity teacher")
    _ensure_diffsynth(cfg["backend_h3"]["diffsynth_root"])
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT

    # Reuse only packing/model_fn helpers, bypass SFT initialization and loss.
    module = H3TrainingModule.__new__(H3TrainingModule)
    nn.Module.__init__(module)
    module.cfg, module.spec = cfg, cfg["backend_h3"]
    module.torch_dtype = torch.bfloat16
    module.pipe = _PipeView(device, torch.bfloat16)
    module.h3_partition = "ref2va"
    module.height, module.width = module.spec["height"], module.spec["width"]
    module.use_gradient_checkpointing = True
    module.num_frames = 22
    with torch.device("meta"):
        dit = MiniMaxH3DiT()
    expected = set(dit.state_dict())
    start = time.monotonic()
    path = teacher / "diffusion_pytorch_model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        if set(reader.keys()) != expected:
            raise ValueError("merged teacher state keys differ from installed dense H3")
        for n, k in enumerate(reader.keys()):
            tensor = reader.get_tensor(k).to(device=device)
            dit.load_state_dict({k: tensor}, strict=False, assign=True)
            if n % 100 == 0:
                print(f"[dmd] load tensor {n}/{len(expected)} elapsed={time.monotonic()-start:.1f}s", flush=True)
    if any(p.is_meta for p in dit.parameters()) or any(b.is_meta for b in dit.buffers()):
        raise RuntimeError("unmaterialized teacher tensor")
    dit.requires_grad_(False).eval()
    module._set_dit(dit)
    attach_spatial_embed(dit)
    module.action_embedder = EefSpatialModule(dit.hidden_size,
        residual_scale=float(cfg["recipe"]["eef_spatial_residual_scale"])).to(device, torch.bfloat16)
    module.action_embedder.load_state_dict(load_file(str(teacher / "action_embedder.safetensors")), strict=True)
    # Fresh v2 post-training deliberately resets inherited legacy buffers; never
    # claim bitwise equivalence to the old SFT baseline or resume old buffers.
    module.action_embedder.enable_fp32_alignment(reset=True)
    # Native sampling updates alignment on conditional forwards. Keep a private
    # load-time snapshot so those updates cannot drift across samples/steps.
    freeze_spatial_embedder(module)
    module.head_calib = HeadCalibIndex(cfg["recipe"]["head_calib_index"],
        clips_dir=cfg["recipe"].get("head_calib_clips"))
    print(f"[dmd] teacher loaded {time.monotonic()-start:.1f}s; spatial frozen, residual=12", flush=True)
    return module


class FollowDistiller:
    def __init__(self, backend, layers, teacher_cfg=4):
        if teacher_cfg not in (1, 4):
            raise ValueError("teacher-cfg must be 1 or 4")
        self.backend, self.layers = backend, layers
        self.teacher_cfg = teacher_cfg
        self._regression_ctx = None
        self.regression_objective = None
        self._cfg_residual_training = False
        self.traj_consistency = False
        self.entity_pair = False
        self.sparse_paired = False
        self.endpoint_time = None
        counts = {layer.fake_exit_banks for layer in layers}
        if len(counts) > 1:
            raise ValueError("inconsistent fake bank layouts")
        self.fake_exit_banks = next(iter(counts), 1)

    def fake_role(self, exit_index):
        if type(exit_index) is not int or not 0 <= exit_index < 8:
            raise ValueError("fake requires generator exit index 0..7, not renoise sigma")
        return "fake" if self.fake_exit_banks == 1 else f"fake_exit_{exit_index}"

    def entity_pair_backward(self, noise, audio, batch, maps, *, reader=None, decode=None, progress=None):
        from echo_rw.h3_entity_pair import backward_entity_pair
        if self.traj_consistency:
            raise ValueError("entity_pair has no EMA/endpoint-time bootstrap")
        self.entity_pair = True
        return backward_entity_pair(self, noise, audio, batch, maps, reader=reader, decode=decode, progress=progress)

    @torch.no_grad()
    def enable_traj_consistency(self):
        if self.traj_consistency:
            raise RuntimeError("trajectory consistency already initialized")
        self.endpoint_time = EndpointTimeEmbedder(self.backend.dit.time_embedder)
        self.backend.dit.time_embedder = self.endpoint_time
        for layer in self.layers:
            layer.ema_a = layer.a["student"].detach().clone()
            layer.ema_b = layer.b["student"].detach().clone()
        self.traj_consistency = True

    @torch.no_grad()
    def update_ema(self):
        if not self.traj_consistency:
            return
        for layer in self.layers:
            layer.ema_a.lerp_(layer.a["student"].detach(), 1 - TRAJCONS_EMA_DECAY)
            layer.ema_b.lerp_(layer.b["student"].detach(), 1 - TRAJCONS_EMA_DECAY)
        self.endpoint_time.ema_weight.lerp_(self.endpoint_time.student.weight.detach(),
                                           1 - TRAJCONS_EMA_DECAY)

    def select(self, role: str):
        if role == "fake" and self.fake_exit_banks == 8:
            raise ValueError("exit-indexed fake requires explicit generator exit index")
        for layer in self.layers:
            layer.role = role
        for adapter in getattr(getattr(self.backend, "dit", None), "_echo_vsa_adapters", ()):
            adapter.role = role
        if self.endpoint_time is not None:
            self.endpoint_time.role = role

    def parameters(self, role):
        params = [p for layer in self.layers for bank in (layer.a, layer.b)
                  for k, p in bank.items() if k == role or (role == "fake" and k.startswith("fake_exit_"))]
        if role == "student" and self.endpoint_time is not None:
            params += list(self.endpoint_time.student.parameters())
        return params

    def adapter_state(self, role):
        return {f"layers.{i}.{name}.{key}": param.detach().cpu().contiguous()
                for i, layer in enumerate(self.layers) for name, bank in (("a", layer.a), ("b", layer.b))
                for key, param in bank.items()
                if key == role or (role == "fake" and key.startswith("fake_exit_"))}

    @torch.no_grad()
    def load_adapter_state(self, role, state):
        expected = self.adapter_state(role)
        if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected):
            raise ValueError("resume adapter bank keys/count/shapes mismatch")
        for i, layer in enumerate(self.layers):
            for name, bank in (("a", layer.a), ("b", layer.b)):
                for key, param in bank.items():
                    if key == role or (role == "fake" and key.startswith("fake_exit_")):
                        param.copy_(state[f"layers.{i}.{name}.{key}"])

    def fake_optimizers(self, lr):
        roles = ["fake"] if self.fake_exit_banks == 1 else [self.fake_role(i) for i in range(8)]
        return {role: torch.optim.AdamW(self.parameters(role), lr=lr,
                    betas=(0.9, 0.999), weight_decay=0.01)
                for role in roles if self.parameters(role)}

    @torch.no_grad()
    def reset_alignment_stats(self):
        """Begin a sample, not a forward: preserve updates within its rollout."""
        m = getattr(self, "backend", None)
        snapshot = getattr(m, "_dmd_alignment_stats", None)
        if snapshot is not None:
            for name, value in snapshot.items():
                getattr(m.action_embedder, name).copy_(value)
            m.action_embedder.train()

    def alignment_state(self):
        m = getattr(self, "backend", None)
        if m is None or not hasattr(m, "_dmd_alignment_stats"):
            return {}
        return {n: getattr(m.action_embedder, n).detach().clone()
                for n in m._dmd_alignment_stats}

    @torch.no_grad()
    def restore_alignment_state(self, state):
        for name, value in state.items():
            getattr(self.backend.action_embedder, name).copy_(value)

    def alignment_query(self, state, query, *args, **kwargs):
        """Real/fake/anchor queries begin from ONE explicitly paired snapshot.

        Leave the query's resulting state in place until its immediate backward;
        the next role restores the snapshot again. No new audio fake objective.
        """
        self.restore_alignment_state(state)
        return query(*args, **kwargs)

    def forward(self, role, x, audio, batch, maps, sigma, sigma_a, *, null=False,
                end_sigma=None, end_sigma_a=None):
        if null and role != "teacher" and not (
                role == "student" and self.regression_objective == "cfg_residual"
                and self._cfg_residual_training):
            raise ValueError("action-null allowed only on frozen teacher or a cfg_residual training query")
        if (end_sigma is None) != (end_sigma_a is None):
            raise ValueError("endpoint conditioning requires paired video/audio times")
        if maps.shape[0] != x.shape[-3]:
            raise ValueError("never temporally resize maps at forward")
        # Parameterize the CFG student as T(z,m,g) + g*LoRA(z,m,g).
        # At gain0 the entire student adapter is off, not merely detached:
        # su == vu on the paired state/maps/alignment for EVERY trial. With a
        # shared adapter on both branches, Jc-Ju suppresses residual gradients
        # while the absolute/null anchors drive common-mode motion. Enlarging
        # that motion through bf16 boundaries need not improve the CFG gap.
        # This private base-only role changes neither teacher nor CFG1 deploy,
        # and checkpoint closures capture it like every other bank identity.
        self.select("student_null" if role == "student" and null else role)
        m = self.backend
        # Frozen parameters do not imply frozen running statistics. gain0
        # still bypasses align in the existing spatial hook.
        m.action_embedder.train()
        prompt = batch["prompt_embeds"].to(x.device, x.dtype)
        tags = batch["text_token_tags"].to(x.device)
        key = batch["keyframe_cond_anchor"].to(x.device, x.dtype)
        packed = m._pack(prompt, x, audio, tags, key)
        if tuple(maps.shape[:3]) != (packed["latent_t"], packed["latent_h_patched"], packed["latent_w_patched"]):
            raise ValueError("map shape mismatch (spatial and time)")
        # Null changes ONLY gain, never the sliced maps or their hold reference.
        # Student gain0 is scoped to cfg_residual training, never deployment.
        bind_spatial(m.dit, m.action_embedder, packed, maps,
            ref_maps=[control_map_variant(maps, "hold")], keep_graph=True)
        if null:
            m.dit._echo_spatial["gain0"] = True
        previous_context = self.endpoint_time.context if self.endpoint_time is not None else None
        if self.endpoint_time is not None:
            self.endpoint_time.context = None if end_sigma is None else (
                float(sigma), float(sigma_a), float(end_sigma), float(end_sigma_a))
        use_gc = m.use_gradient_checkpointing
        m.use_gradient_checkpointing = torch.is_grad_enabled() and not getattr(m.dit, "_dmd_role_checkpointing", False)
        try:
            v_fn, a_fn = m._model_fn(x, audio, packed, prompt, 1-float(sigma), 1-float(sigma_a), key)
        finally:
            m.use_gradient_checkpointing = use_gc
            if self.endpoint_time is not None:
                self.endpoint_time.context = previous_context
        return -v_fn, -a_fn

    def interval_map(self, role, x, audio, batch, maps, sigma, sigma_a, end_sigma, end_sigma_a):
        """F(Z;t,s), hard identity at t=s; response is NOT a velocity label."""
        if role not in ("student", "ema") or not self.traj_consistency:
            raise ValueError("interval map requires a trajectory student/EMA")
        dv, da = float(sigma) - float(end_sigma), float(sigma_a) - float(end_sigma_a)
        if dv < 0 or da < 0:
            raise ValueError("interval end must be data-ward of current time")
        if dv == 0 and da == 0:
            return x, audio  # Exact even if a hypothetical response is nonfinite.
        # Solver state can be fp32 without making the frozen dense DiT fp32.
        # Preserve sub-bf16-ULP teacher increments in the map's origin; cast
        # only the query, not the accumulated cross-state displacement.
        query_dtype = getattr(self.backend, "torch_dtype", x.dtype)
        v, av = self.forward(role, x.to(query_dtype), audio.to(query_dtype), batch, maps, sigma, sigma_a,
                             end_sigma=end_sigma, end_sigma_a=end_sigma_a)
        return x.float() + dv * v.float(), audio.float() + da * av.float()

    @torch.no_grad()
    def trajectory_prefix(self, noise, audio, batch, maps, index):
        """Actual eight-query DEPLOYED EMA prefix; both modalities stopgrad."""
        if not 0 <= index < 8:
            raise ValueError("trajectory prefix index out of range")
        self.reset_alignment_stats()
        gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
        x, at = noise.detach(), torch.zeros_like(audio)
        for i in range(index):
            x, at = self.interval_map("ema", x, at, batch, maps, gv[i], ga[i], gv[i+1], ga[i+1])
            x, at = x.to(noise.dtype), at.to(audio.dtype)
        return x.detach(), at.detach()

    def traj_consistency_backward(self, noise, audio, batch, maps, index, fine_index, gate, substeps=4):
        """Adjacent guided states -> shared boundary; exactly ONE student graph.

        Teacher solver and EMA target run before the graph. Restore H_t for
        the student query and H_t' for EMA. Backward completes before any
        role/payload changes; never unroll the deployment Jacobian.
        """
        if substeps < 2 or not 0 <= fine_index < substeps:
            raise ValueError("invalid trajectory adjacent fine-grid index")
        x, at = self.trajectory_prefix(noise, audio, batch, maps, index)
        prefix_state = self.alignment_state()
        x, at = x.float(), at.float()
        u = torch.linspace(1-index/8, 1-(index+1)/8, substeps+1)
        gv, ga = shift_sigma(u, VIDEO_SHIFT), shift_sigma(u, AUDIO_SHIFT)
        sv, sa = gv[-1], ga[-1]
        try:
            with torch.no_grad():
                self.restore_alignment_state(prefix_state)
                # Advance only on this teacher branch, preserving native align.
                for j in range(fine_index):
                    v, av = self.teacher_outputs(x.to(noise.dtype), at.to(audio.dtype),
                                                batch, maps, gv[j], ga[j])
                    x = x + float(gv[j]-gv[j+1])*v.float()
                    at = at + float(ga[j]-ga[j+1])*av.float()
                state_t = self.alignment_state()
                v, av = self.teacher_outputs(x.to(noise.dtype), at.to(audio.dtype),
                                            batch, maps, gv[fine_index], ga[fine_index])
                xp = x + float(gv[fine_index]-gv[fine_index+1])*v.float()
                ap = at + float(ga[fine_index]-ga[fine_index+1])*av.float()
                state_tp = self.alignment_state()
                self.restore_alignment_state(state_tp)
                target, target_a = self.interval_map("ema", xp, ap, batch, maps,
                    gv[fine_index+1], ga[fine_index+1], sv, sa)
                target, target_a = target.detach(), target_a.detach()
            self.restore_alignment_state(state_t)
            pred, pred_a = self.interval_map("student", x.detach(), at.detach(), batch, maps,
                gv[fine_index], ga[fine_index], sv, sa)
            span_v = float(gv[fine_index] - sv)
            span_a = float(ga[fine_index] - sa)
            vl, gap_v = trajectory_displacement_loss(pred, target, x, span_v, gate)
            al, gap_a = trajectory_displacement_loss(pred_a, target_a, at, span_a)
            loss = 0.5 * (vl + al)
            metrics = dict(regression_index=index, trajcons_fine_index=fine_index,
                trajcons_substeps=substeps, trajcons_video_loss=float(vl.detach()),
                trajcons_audio_loss=float(al.detach()), ema_decay=TRAJCONS_EMA_DECAY,
                trajcons_loss=TRAJCONS_LOSS, trajcons_video_span=span_v, trajcons_audio_span=span_a,
                trajcons_solver_dtype="float32", trajcons_query_dtype=str(noise.dtype),
                trajcons_teacher_rounding_response_l1=float(
                    (xp - xp.to(noise.dtype).float()).abs().mean() / span_v),
                trajcons_video_response_l1=float(gap_v), trajcons_audio_response_l1=float(gap_a),
                trajcons_endpoint_video_loss=float(normalized_huber(pred.detach(), target, gate)),
                trajcons_endpoint_audio_loss=float(normalized_huber(pred_a.detach(), target_a)),
                prefix_role="ema", target_role="ema", boundary_identity=fine_index == substeps-1,
                alignment_prefix_count=float(prefix_state["c_count"]) if prefix_state else None,
                alignment_t_count=float(state_t["c_count"]) if state_t else None,
                alignment_tp_count=float(state_tp["c_count"]) if state_tp else None)
            self._regression_ctx = None  # No local CFG-gap acceptance/rescue.
            reported = loss.detach()
            loss.backward()
            return reported, metrics
        finally:
            self.restore_alignment_state(prefix_state)

    @torch.no_grad()
    def teacher_outputs(self, x, audio, batch, maps, sigma, sigma_a):
        vc, ac = self.forward("teacher", x, audio, batch, maps, sigma, sigma_a)
        if self.teacher_cfg == 1:
            return vc, ac
        vu, au = self.forward("teacher", x, audio, batch, maps, sigma, sigma_a, null=True)
        return vu + 4 * (vc - vu), au + 4 * (ac - au)

    @torch.no_grad()
    def teacher(self, x, audio, batch, maps, sigma, sigma_a):
        return self.teacher_outputs(x, audio, batch, maps, sigma, sigma_a)[0]

    @torch.no_grad()
    def regression_audio(self, x0, noise, audio, batch, maps, steps, index):
        """Teacher audio prefix at teacher_cfg on the sampler's shift-3 Euler grid.

        Video remains flow-matching interpolation at every grid point; only
        audio is recurrent. The returned state is shared by target and student.
        """
        if not 0 <= index < steps:
            raise ValueError("regression audio index out of range")
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        at = torch.zeros_like(audio)
        for i in range(index):
            xt = (1-float(gv[i]))*x0 + float(gv[i])*noise
            _, av = self.teacher_outputs(xt, at, batch, maps, gv[i], ga[i])
            at = at + float(ga[i]-ga[i+1])*av
        return at.detach()

    @torch.no_grad()
    def regression_target(self, x, audio, batch, maps, steps, index, substeps=1):
        """PDD-inspired interval mean, without PDD heads / external weights.

        substeps=1 is the equivalent instantaneous guided velocity target;
        >1 integrates the teacher's own guided local Euler trajectory.
        """
        u = torch.linspace(1-index/steps, 1-(index+1)/steps, substeps+1)
        gv, ga = shift_sigma(u, 12), shift_sigma(u, 3)
        if substeps == 1:
            # Exact velocity target (also the real-GPU smoke path), avoid bf16
            # rounding of (Euler endpoint - start) / short interval.
            return self.teacher_outputs(x, audio, batch, maps, gv[0], ga[0])[0]
        # Fresh v2: preserve small teacher increments in fp32 carry. Query the
        # same frozen teacher in its native dtype; no JVP/new MeanFlow objective.
        current, at = x.float().clone(), audio.float().clone()
        for i in range(substeps):
            v, av = self.teacher_outputs(current.to(x.dtype), at.to(audio.dtype), batch, maps, gv[i], ga[i])
            current = current + float(gv[i]-gv[i+1])*v.float()
            at = at + float(ga[i]-ga[i+1])*av.float()
        return (current.float()-x.float()) / float(gv[0]-gv[-1])

    def regression_endpoints(self, noise, audio, batch, maps, steps):
        """Match student CFG-1 / configured teacher Euler endpoints from identical inputs.

        Keep the student's video graph across ALL steps, but truncate audio
        at every step as in generate(). Teacher substeps are not used here.
        """
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        self.reset_alignment_stats()
        with torch.no_grad():
            target, at = noise.detach().clone(), torch.zeros_like(audio)
            for i in range(steps):
                v, av = self.teacher_outputs(target, at, batch, maps, gv[i], ga[i])
                target = target + float(gv[i]-gv[i+1])*v
                at = (at + float(ga[i]-ga[i+1])*av).detach()
            target = target.detach()

        self.reset_alignment_stats()
        pred, at = noise.clone(), torch.zeros_like(audio)
        for i in range(steps):
            v, av = self.forward("student", pred, at, batch, maps, gv[i], ga[i])
            pred = pred + float(gv[i]-gv[i+1])*v
            at = (at + float(ga[i]-ga[i+1])*av).detach()
        return pred, target

    @torch.no_grad()
    def student_prefix(self, noise, audio, batch, maps, steps, index):
        """Actual CFG-1 video AND audio state, not forward-noised cache latents."""
        if not 0 <= index < steps:
            raise ValueError("on-policy regression index out of range")
        self.reset_alignment_stats()
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        x, at = noise.detach(), torch.zeros_like(audio)
        for i in range(index):
            v, av = self.forward("student", x, at, batch, maps, gv[i], ga[i])
            x = x + float(gv[i]-gv[i+1])*v
            at = at + float(ga[i]-ga[i+1])*av
        return x.detach(), at.detach()

    def on_policy_backward(self, noise, audio, batch, maps, steps, index, gate,
                           action_delta_weight=0.0):
        """One-step local guided update on the student's own Euler prefix.

        No eight-step video Jacobian. Each graph is backwarded immediately,
        before changing spatial payload/role; at most ONE DiT forward graph
        is live. Counterfactual GT/hold use identical x/audio and alignment
        statistics, and BOTH student branches keep eef_spatial (no null/drop).
        Paired loss is differentiated in two sequential partials: its numeric
        value is reported once, not doubled. Optimizer/sync happens in main.
        """
        x, at = self.student_prefix(noise, audio, batch, maps, steps, index)
        state = self.alignment_state()
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        s, sa = gv[index], ga[index]
        hold = control_map_variant(maps, "hold") if action_delta_weight else None
        with torch.no_grad():
            self.restore_alignment_state(state)
            target = self.teacher(x, at, batch, maps, s, sa)
            if action_delta_weight:
                self.restore_alignment_state(state)
                hold_target = self.teacher(x, at, batch, hold, s, sa)
                self.restore_alignment_state(state)
                hold_pred, _ = self.forward("student", x, at, batch, hold, s, sa)
                delta_target = target.float() - hold_target.float()
        self.restore_alignment_state(state)
        pred, _ = self.forward("student", x, at, batch, maps, s, sa)
        loss = normalized_huber(pred, target, gate)
        metrics = dict(regression_index=index, regression_abs_loss=float(loss.detach()),
                       teacher_gap_l1=float((pred.detach().float()-target.float()).abs().mean()))
        if action_delta_weight:
            gt_pred = pred.detach().float()
            contrast = normalized_huber(pred.float()-hold_pred.float(), delta_target, gate)
            loss = loss + action_delta_weight * contrast
            metrics.update(action_delta_loss=float(contrast.detach()),
                teacher_action_l1=float(delta_target.abs().mean()),
                student_action_l1=float((gt_pred-hold_pred.float()).abs().mean()))
        self._regression_ctx = None if action_delta_weight else dict(
            x=x.detach(), at=at.detach(), target=target.detach(), baseline=pred.detach(),
            sigma=float(s), sigma_a=float(sa), gate=None if gate is None else gate.detach(),
            state=state, batch=batch, maps=maps)
        reported = loss.detach()
        loss.backward()
        del loss, pred
        if action_delta_weight:
            # Same scalar objective, derivative wrt the hold branch only.
            self.restore_alignment_state(state)
            hp, _ = self.forward("student", x, at, batch, hold, s, sa)
            partial = action_delta_weight * normalized_huber(gt_pred-hp.float(), delta_target, gate)
            partial.backward()
            # Include a nonfinite hold partial in the all-rank loss check.
            reported = torch.where(torch.isfinite(partial.detach()), reported, partial.detach())
        return reported, metrics

    def dense_sparse_paired_backward(self, noise, audio, batch, maps, steps, index, gate):
        """Same native8 query, NOT separate dense/sparse rollouts or exitstep DMD.

        One detached sparse CFG1 prefix supplies BOTH dense teacher CFG4 and
        sparse student with identical AV state, maps, time and alignment state.
        CFG4 = vu + 4*(vc-vu), with gain0 changing only gain, not maps.
        Audio is paired prefix context; the normalized Huber supervises video
        velocity. Teacher has no solver substeps, graph or trainable adapters.
        """
        if self.teacher_cfg != 4 or steps != 8 or self.regression_objective != PAIRED_OBJECTIVE:
            raise ValueError("dense↔sparse pairing requires native8 / dense CFG4 regression course")
        loss, metrics = self.on_policy_backward(noise, audio, batch, maps, steps, index, gate, 0.0)
        metrics.update(pairing="identical_batch_noise_maps_state_time_alignment",
            target="dense_CFG4_video_velocity", prediction="vsa_triton_student_video_velocity",
            deployment_nfe=8, teacher_substeps=1, video_sigma=float(euler_grid(8)[index]),
            audio_sigma=float(euler_grid(8, AUDIO_SHIFT)[index]), dmd=False, fake_training=False)
        # Ordinary student-only AdamW; no exitstep acceptance/rescue curriculum.
        self._regression_ctx = None
        return loss, metrics

    @contextmanager
    def cfg_residual_training(self):
        """A narrow gain0 permission, including no-grad acceptance replays."""
        if (self.regression_objective != "cfg_residual" or self.teacher_cfg != 4
                or self.traj_consistency or self.entity_pair or self._cfg_residual_training):
            raise ValueError("student gain0 requires an exclusive cfg_residual / CFG4 training scope")
        self._cfg_residual_training = True
        try:
            yield
        finally:
            self._cfg_residual_training = False

    def _query_context(self):
        # Checkpoint recomputation can read mutable spatial payloads. Capture
        # the POST-forward alignment state, not the paired pre-query snapshot.
        return (self.alignment_state(), getattr(getattr(self.backend, "dit", None), "_echo_spatial", None),
                tuple((layer, layer.role) for layer in self.layers))

    def _restore_query_context(self, context):
        state, payload, roles = context
        self.restore_alignment_state(state)
        if self.backend is not None:
            self.backend.dit._echo_spatial = payload
        for layer, role in roles:
            layer.role = role

    def cfg_residual_backward(self, noise, audio, batch, maps, steps, index, gate):
        """CFG1 stopgrad prefix; same-state/same-map cond minus gain0 -> 4(vc-vu).

        Exactly two student queries at the chosen bin. The gain-gated LoRA
        parameterization makes the null query base-only (su=vu); its anchor is
        retained in the objective but has no trainable dependency.
        Output-leaf VJPs backward each trainable graph in its own captured
        bank/spatial/alignment context (skip the frozen null graph).
        No held-map forward, extra student replay, or eight-step Jacobian.
        """
        self._regression_ctx = None
        with self.cfg_residual_training():
            x, at = self.student_prefix(noise, audio, batch, maps, steps, index)
            state = self.alignment_state()
            gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
            s, sa = float(gv[index]), float(ga[index])
            with torch.no_grad():
                vc = self.alignment_query(state, self.forward, "teacher", x, at, batch, maps, s, sa)
                vu = self.alignment_query(state, self.forward, "teacher", x, at, batch, maps, s, sa, null=True)
            sc = self.alignment_query(state, self.forward, "student", x, at, batch, maps, s, sa)
            cond_context = self._query_context()
            su = self.alignment_query(state, self.forward, "student", x, at, batch, maps, s, sa, null=True)
            null_context = self._query_context()
            # fp32 output leaves also retain the derivative when audio exists
            # but a particular toy/frozen output has no trainable dependency.
            leaves_c = tuple(None if v is None else v.detach().float().requires_grad_() for v in sc)
            leaves_u = tuple(None if v is None else v.detach().float().requires_grad_() for v in su)
            loss, metrics = cfg_residual_losses(leaves_c, leaves_u, vc, vu, gate)
            leaves = [v for outputs in (leaves_c, leaves_u) for v in outputs if v is not None]
            grads = iter(torch.autograd.grad(loss, leaves, allow_unused=True))
            branch_grads = [tuple(None if v is None else next(grads) for v in outputs)
                            for outputs in (leaves_c, leaves_u)]
            for outputs, derivatives, context in ((su, branch_grads[1], null_context),
                                                   (sc, branch_grads[0], cond_context)):
                self._restore_query_context(context)
                active = [(v, dv.to(v.dtype)) for v, dv in zip(outputs, derivatives, strict=True)
                          if v is not None and v.requires_grad and dv is not None]
                if active:
                    torch.autograd.backward([v for v, _ in active], [dv for _, dv in active])
            self._regression_ctx = dict(x=x, at=at, batch=batch, maps=maps, state=state,
                sigma=s, sigma_a=sa, gate=None if gate is None else gate.detach(),
                vc=tuple(None if v is None else v.detach() for v in vc),
                vu=tuple(None if v is None else v.detach() for v in vu),
                baseline_gap=tuple(None if c is None or u is None else c.detach().float()-u.detach().float()
                                   for c, u in zip(sc, su, strict=True)))
            metrics.update(regression_index=index, action_variant="same_maps_cond_gain0",
                regression_acceptance="cfg_residual_huber_and_l1", cfg_residual_weights=CFG_RESIDUAL_WEIGHTS,
                cfg_residual_parameterization=CFG_RESIDUAL_PARAMETERIZATION)
            return loss.detach(), metrics

    @torch.no_grad()
    def cfg_residual_gap(self):
        """Accept against residual Huber AND residual L1, not old absolute gap.

        Visibility/budget likewise measure the change in the supervised gap.
        Teacher components, state, maps and alignment are fixed for all trials.
        """
        ctx = self._regression_ctx
        with self.cfg_residual_training():
            sc = self.alignment_query(ctx["state"], self.forward, "student", ctx["x"], ctx["at"],
                ctx["batch"], ctx["maps"], ctx["sigma"], ctx["sigma_a"])
            su = self.alignment_query(ctx["state"], self.forward, "student", ctx["x"], ctx["at"],
                ctx["batch"], ctx["maps"], ctx["sigma"], ctx["sigma_a"], null=True)
            hubers, l1s, deltas = [], [], []
            for i, (c, u, tc, tu, baseline) in enumerate(zip(sc, su, ctx["vc"], ctx["vu"], ctx["baseline_gap"], strict=True)):
                if i and any(v is None for v in (c, u, tc, tu)):
                    continue
                gap, residual = c.float()-u.float(), 4*(tc.float()-tu.float())
                hubers.append(normalized_huber(gap, residual, ctx["gate"] if i == 0 else None))
                l1s.append((gap-residual).abs().mean())
                deltas.append((gap-baseline).abs().mean())
            return tuple(torch.stack(values).mean() for values in (hubers, l1s, deltas))

    def meanflow_backward(self, noise, audio, batch, maps, steps, index, gate, substeps):
        """Match configured teacher mean velocity across one coarse Euler bin.

        Eight-step sampling holds the student velocity constant on that bin, so
        the quantity it applies is the average velocity, not the left-endpoint
        instantaneous field used by on-policy regression. The frozen teacher is
        integrated with ``substeps`` no-grad Euler steps; that displacement over
        Δσ is MeanFlow's u for this guided field. Flash attention is not
        differentiated with a JVP. The student graph is one forward at the bin
        start, on the same detached CFG-1 prefix as on-policy regression.
        """
        if substeps < 2:
            raise ValueError("meanflow requires at least two teacher substeps")
        x, at = self.student_prefix(noise, audio, batch, maps, steps, index)
        state = self.alignment_state()
        self.restore_alignment_state(state)
        target = self.regression_target(x, at, batch, maps, steps, index, substeps)
        self.restore_alignment_state(state)
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        pred, _ = self.forward("student", x, at, batch, maps, gv[index], ga[index])
        loss = normalized_huber(pred, target, gate)
        metrics = dict(regression_index=index, teacher_substeps=substeps,
                       regression_abs_loss=float(loss.detach()),
                       teacher_gap_l1=float((pred.detach().float()-target.float()).abs().mean()))
        self._regression_ctx = dict(
            x=x.detach(), at=at.detach(), target=target.detach(), baseline=pred.detach(),
            sigma=float(gv[index]), sigma_a=float(ga[index]),
            gate=None if gate is None else gate.detach(),
            state=state, batch=batch, maps=maps)
        reported = loss.detach()
        loss.backward()
        return reported, metrics

    def regression_gap(self):
        """Student velocity against the stashed regression target. No graph."""
        ctx = self._regression_ctx
        self.restore_alignment_state(ctx["state"])
        with torch.no_grad():
            pred, _ = self.forward("student", ctx["x"], ctx["at"], ctx["batch"], ctx["maps"],
                                   ctx["sigma"], ctx["sigma_a"])
        huber = normalized_huber(pred, ctx["target"], ctx["gate"])
        l1 = (pred.float() - ctx["target"].float()).abs().mean()
        delta = (pred.float() - ctx["baseline"].float()).abs().mean()
        return huber, l1, delta

    def generate(self, x, audio, batch, maps, steps, grad_last=False):
        if getattr(self, "_cfg_residual_training", False):
            raise ValueError("generate cannot enter a student gain0 training scope")
        if getattr(self, "entity_pair", False):
            from echo_rw.h3_entity_pair import rollout
            if grad_last:
                raise ValueError("entity_pair uses full eight-interval VJP, never grad_last")
            return rollout(self, "student", x, audio, batch, maps, steps)[0]
        if getattr(self, "traj_consistency", False):
            if steps != 8 or grad_last:
                raise ValueError("trajectory deployment is eight EMA queries, no DMD graph")
            self.reset_alignment_stats()
            gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
            xd, ad = x.dtype, audio.dtype
            with torch.no_grad():
                for i in range(8):
                    x, audio = self.interval_map("ema", x, audio, batch, maps,
                                                gv[i], ga[i], gv[i+1], ga[i+1])
                    x, audio = x.to(xd), audio.to(ad)
            return x, audio
        self.reset_alignment_stats()
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        # Backward simulation: actual student Euler states; retain only final
        # step graph (truncated gradient) to bound activation memory.
        for i in range(steps):
            with torch.set_grad_enabled(grad_last and i == steps-1):
                v, av = self.forward("student", x, audio, batch, maps, gv[i], ga[i])
                x = x + float(gv[i]-gv[i+1]) * v
                audio = (audio + float(ga[i]-ga[i+1]) * av).detach()
        return x, audio

    def training_sample(self, x, audio, batch, maps, steps, index, build_graph=False):
        """DMD2 / VDN stepwise backward simulation, uniformly chosen grid step.

        Roll out the actual student prefix, then predict x0 at that grid point.
        Only that ONE step has a graph. At the last grid point this is exactly
        the final Euler output; the other points train the earlier steps too.
        """
        if not 0 <= index < steps:
            raise ValueError("training rollout index out of range")
        # The label rollout and later gradient rollout are the same sample,
        # separated by fake/teacher/anchor queries that mutate align buffers.
        # Begin both from the loaded per-sample state, as generate() already does.
        self.reset_alignment_stats()
        gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
        for i in range(index):
            with torch.no_grad():
                v, av = self.forward("student", x, audio, batch, maps, gv[i], ga[i])
                x = x + float(gv[i]-gv[i+1])*v
                audio = audio + float(ga[i]-ga[i+1])*av
        with torch.set_grad_enabled(build_graph):
            v, av = self.forward("student", x, audio, batch, maps, gv[index], ga[index])
            return x + float(gv[index])*v, (audio + float(ga[index])*av).detach()


def _mean_scalar(value, world):
    # all_reduce is in-place; detach/float may still alias a caller's fp32 loss.
    value = value.detach().float().reshape(()).clone()
    if world > 1:
        dist.all_reduce(value)
        value = value / world
    return value


def _sync_grads(params, world):
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(p.grad)
            p.grad.div_(world)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    finite = torch.isfinite(grad_norm).int()
    if world > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError("nonfinite gradients")
    return float(grad_norm)


@torch.no_grad()
def accept_regression_step(params, optimizer, evaluate, world, alphas=None, *, max_trials=48,
                           row_rms=False):
    """Find a real-forward descent step in the LoRA gradient's row subspaces.

    ``evaluate`` replays the same input/target/alignment and returns Huber, L1,
    and mean absolute output change from the cached pre-update prediction.
    Two unchanged-weight replays measure output and loss noise before searching.
    The initial ray is ``saved - alpha * warmup_lr * current_synced_gradient``;
    corrections mask its rows. Adam's sign preconditioner/decay do not define it.

    First bracket the full gradient's visibility boundary. If its first visible
    quantum is harmful, do NOT keep magnifying that ray: use finite differences
    of the real bf16 losses to split/filter LoRA matrix rows instead. Every
    subspace trial starts at the same saved parameters, retaining the gradient's
    magnitudes/signs within that subspace (never an Adam/sign displacement).
    Useful subspaces get their own visibility bracket and the SAME dual-loss,
    noise and 25%-of-L1 checks. This bounded correction is not a guarantee that
    every quantized model has a descent step. Vector/scalar diagnostic parameters
    have no LoRA row decomposition and retain the original ray search.
    ``alphas`` is an explicit diagnostic override, in these same gradient units.
    Adam moments advance once on acceptance only. Rejection/exception restores
    parameters and optimizer state, including already-populated moment tensors.
    On rejection the reported after/delta/alpha describe the best *trial*, not
    the restored model; committed_output_delta is then zero.

    ``row_rms`` is an exitstep-only fallback proposal: divide each matrix row's
    synced gradient by its RMS (floor at 1e-3 of the matrix RMS). This positive
    diagonal preconditioner preserves the descent sign, but changes which rows
    cross bf16 boundaries first. It does NOT change the objective, deployment
    dtype, acceptance checks or the gradients used to advance Adam moments.
    """
    if max_trials < 1:
        raise ValueError("max_trials must be positive")
    if alphas is not None:
        alphas = tuple(float(a) for a in alphas)
        if not alphas or any(not math.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("diagnostic alphas must be finite and positive")
    grad_norm = _sync_grads(params, world)
    h0, r0, d0 = evaluate()
    h1, r1, d1 = evaluate()
    # Reduce absolute LOCAL differences, not differences of global means (which
    # could cancel). delta already compares identical weights with the cached
    # grad-enabled baseline, also covering grad/no-grad kernel discrepancies.
    hnoise = float(_mean_scalar((h1 - h0).abs(), world))
    rnoise = float(_mean_scalar((r1 - r0).abs(), world))
    dnoise = float(_mean_scalar(torch.maximum(d0, d1), world))
    huber0, l10 = float(_mean_scalar(h0, world)), float(_mean_scalar(r0, world))
    if not all(math.isfinite(v) for v in (huber0, l10, hnoise, rnoise, dnoise)):
        raise FloatingPointError("nonfinite unchanged-weight regression baseline")
    budget = 0.25 * l10
    lrs = {id(p): float(group["lr"]) for group in optimizer.param_groups for p in group["params"]}
    saved = [p.detach().clone() for p in params]
    directions = [-lrs[id(p)] * p.grad.detach().clone() for p in params]
    if row_rms:
        for p, direction in zip(params, directions):
            if p.ndim == 2:
                grad = p.grad.detach()
                floor = grad.square().mean().sqrt().mul(1e-3).clamp_min(1e-20)
                rms = grad.square().mean(dim=1, keepdim=True).sqrt().clamp_min(floor)
                direction.div_(rms)
    # Contiguous global row ranges avoid allocating one mask/list entry per
    # weight/row. Only nonzero matrix gradients participate; zero-B A gradients
    # must not consume the correction budget. Synced gradients make the ranges
    # identical on all ranks; probe decisions below use globally reduced losses.
    row_ranges, live_rows, nrows = {}, {}, 0
    for i, p in enumerate(params):
        if p.ndim == 2:
            live = p.grad.ne(0).any(dim=1).cpu()
            if bool(live.any()):
                row_ranges[i] = (nrows, nrows + p.shape[0])
                live_rows[i] = live
                nrows += p.shape[0]
    # state_dict is shallow: without deepcopy populated Adam moments alias the
    # optimizer's live buffers and cannot be rolled back after an exception.
    state_before = copy.deepcopy(optimizer.state_dict())
    trials = []
    visibility_lo, visibility_hi = 0.0, None
    committed = False

    def apply(alpha, span=None):
        for i, (p, s, direction) in enumerate(zip(params, saved, directions)):
            if span is None:
                p.copy_(s + alpha * direction)
            else:
                p.copy_(s)
                if i in row_ranges:
                    begin, end = row_ranges[i]
                    lo, hi = max(span[0], begin), min(span[1], end)
                    if lo < hi:
                        p[lo-begin:hi-begin].add_(direction[lo-begin:hi-begin], alpha=alpha)

    def trial(alpha, span=None):
        apply(alpha, span)
        h, r, d = (float(_mean_scalar(v, world)) for v in evaluate())
        finite = all(math.isfinite(v) for v in (h, r, d))
        visible = finite and d > dnoise
        descends = finite and huber0 - h > hnoise and l10 - r > rnoise
        within = finite and d <= budget
        reason = ("nonfinite" if not finite else "invisible" if not visible else
                  "over_budget" if not within else "no_decrease" if not descends else "accepted")
        name = "gradient" if span is None else "bf16_row_subspace"
        row = dict(alpha=float(alpha), direction=("row_rms_" + name) if row_rms else name,
                   row_span=None if span is None else list(span), huber=h, l1=r, output_delta=d,
                   visible=visible, decreases=descends, within_budget=within,
                   reason=reason, ok=visible and descends and within, finite=finite)
        trials.append(row)
        return row

    def quality(row):
        # Preserve a visible failure instead of choosing an unchanged baseline
        # with lower loss and concealing the quantized bad jump again.
        return (not row["ok"], not (row["visible"] and row["within_budget"]),
                not row["visible"], not row["finite"],
                row["huber"] if row["finite"] else math.inf,
                row["l1"] if row["finite"] else math.inf)

    def correct_rows(alpha):
        # Probe BOTH halves before following the more promising finite
        # difference. Best-first refinement avoids an exponential breadth-first
        # sweep across production's many LoRA rows. Priority is the worse of
        # the relative Huber/L1 changes: it only orders probes, NEVER accepts a
        # one-loss improvement. All comparisons use the original baseline.
        middle = nrows // 2
        queue = [(((0, middle), (middle, nrows)), alpha, 0.0, 0.0)]
        while queue and len(trials) < max_trials:
            job = min(range(len(queue)), key=lambda i: queue[i][3])
            spans, scale, invisible_start, _ = queue.pop(job)
            for lo, hi in spans:
                if len(trials) >= max_trials:
                    break
                # An exactly zero row subset cannot cross ANY boundary. Do not
                # let repeated invisible expansion of it starve useful siblings.
                active = False
                for i, (begin, end) in row_ranges.items():
                    start, stop = max(lo, begin), min(hi, end)
                    if start < stop and bool(live_rows[i][start-begin:stop-begin].any()):
                        active = True
                        break
                if not active:
                    continue
                row = trial(scale, (lo, hi))
                if row["ok"]:
                    return
                if row["finite"] and not row["visible"]:
                    queue.append((((lo, hi),), scale * 4.0, scale, 0.0))
                    continue
                # Coarse expansion may skip a narrow acceptable quantum.
                # Refine a known invisible bracket, or a leaf's over-budget
                # first trial, before discarding that direction.
                visible_hi, invisible_lo = scale, invisible_start
                boundary = row
                if invisible_lo or (hi-lo == 1 and not row["within_budget"]):
                    for _ in range(8):
                        if len(trials) >= max_trials:
                            break
                        midpoint = (invisible_lo + visible_hi) / 2
                        row = trial(midpoint, (lo, hi))
                        if row["ok"]:
                            return
                        if row["visible"] or not row["finite"]:
                            visible_hi, boundary = midpoint, row
                        else:
                            invisible_lo = midpoint
                if hi - lo > 1:
                    middle = (lo + hi) // 2
                    priority = max((boundary["huber"]-huber0) / max(huber0, 1e-12),
                                   (boundary["l1"]-l10) / max(l10, 1e-12)) if boundary["finite"] else math.inf
                    queue.append((((lo, middle), (middle, hi)), visible_hi, 0.0, priority))

    try:
        if alphas is not None:
            for alpha in alphas[:max_trials]:
                trial(alpha)
        else:
            alpha = 1.0
            # Unlike the old [-12, 2] sign-step grid, expansion is driven by
            # actual bf16 visibility, independent of the warmup's small seed LR.
            while len(trials) < max_trials:
                row = trial(alpha)
                if row["visible"] or not row["finite"]:
                    visibility_hi = alpha
                    break
                visibility_lo = alpha
                alpha *= 4.0
            if visibility_hi is not None:
                # First bracket the smallest visible scale to this finite
                # resolution; do not skip directly to a coarse, harmful jump.
                for _ in range(8):
                    if len(trials) >= max_trials:
                        break
                    alpha = (visibility_lo + visibility_hi) / 2
                    row = trial(alpha)
                    if row["visible"] or not row["finite"]:
                        visibility_hi = alpha
                    else:
                        visibility_lo = alpha
                row = next(r for r in reversed(trials) if r["alpha"] == visibility_hi)
                lo, hi = visibility_lo, visibility_hi
                correction = nrows > 1 and not row["ok"]
                if correction:
                    correct_rows(visibility_hi)
                elif row["finite"] and row["within_budget"]:
                    lo, hi = visibility_hi, None
                    alpha = lo * 4.0
                    while len(trials) < max_trials:
                        row = trial(alpha)
                        if not row["finite"] or not row["within_budget"]:
                            hi = alpha
                            break
                        lo = alpha
                        alpha *= 4.0
                if not correction and hi is not None:
                    # Keep every sampled decreasing scale, even when losses
                    # are nonmonotonic; budget bisection never assumes descent.
                    for _ in range(12):
                        if len(trials) >= max_trials:
                            break
                        alpha = (lo + hi) / 2
                        row = trial(alpha)
                        if row["finite"] and row["within_budget"]:
                            lo = alpha
                        else:
                            hi = alpha
        best = min(trials, key=quality)
        if best["ok"]:
            # Recheck the chosen weights, without another gradient or moment
            # update. Never commit a stale/lucky measurement from the search.
            best = trial(best["alpha"], best["row_span"])
        if best["ok"]:
            apply(0.0)
            optimizer.step()  # This gradient's moment/step update, exactly once.
            apply(best["alpha"], best["row_span"])  # Discard Adam's parameter displacement.
            committed = True
        return dict(accepted=int(committed), alpha=best["alpha"],
                    huber_before=huber0, l1_before=l10,
                    huber_after=best["huber"], l1_after=best["l1"],
                    output_delta=best["output_delta"],
                    committed_output_delta=best["output_delta"] if committed else 0.0,
                    reason=best["reason"], visible=best["visible"],
                    direction=best["direction"], row_span=best["row_span"],
                    correction_trials=sum(t["row_span"] is not None for t in trials),
                    decreases=best["decreases"], within_budget=best["within_budget"],
                    output_noise=dnoise, huber_noise=hnoise, l1_noise=rnoise,
                    output_budget=budget, visibility_alpha_lo=visibility_lo,
                    visibility_alpha_hi=visibility_hi,
                    grad_norm=grad_norm, trials=len(trials), trial_metrics=trials)
    finally:
        if not committed:
            apply(0.0)
            optimizer.load_state_dict(state_before)
        optimizer.zero_grad(set_to_none=True)


def accept_exitstep_regression_step(params, optimizer, evaluate, world):
    """Try a different quantized descent ray only after the legacy ray fails.

    Rejected steps roll back completely, so repeatedly testing the same raw
    gradient family can strand a zero-B student forever. Row normalization
    addresses the visibility imbalance; 96 fallback probes allow refinement
    across production's ~million rows instead of the old tiny CPU examples.
    Every proposal is certified by the SAME real CFG1 forward / fixed CFG4
    label and dual-loss/noise/budget checks. No fake bank is trained here.
    """
    # Keep LOCAL gradients: each acceptor performs exactly one all-rank sync.
    # Saving the already-reduced gradient then reducing it again would obscure
    # this contract, especially when replicas have different local samples.
    local_grads = [None if p.grad is None else p.grad.detach().clone() for p in params]
    first = accept_regression_step(params, optimizer, evaluate, world)
    if first["accepted"]:
        first.update(fallback_used=False, acceptance_protocol=EXITSTEP_REGRESSION_ACCEPTANCE)
        return first
    for p, grad in zip(params, local_grads):
        p.grad = grad
    second = accept_regression_step(params, optimizer, evaluate, world, row_rms=True, max_trials=96)
    second.update(fallback_used=True, acceptance_protocol=EXITSTEP_REGRESSION_ACCEPTANCE,
                  trials=first["trials"] + second["trials"],
                  correction_trials=first["correction_trials"] + second["correction_trials"],
                  trial_metrics=first["trial_metrics"] + second["trial_metrics"])
    return second


def sync_step(loss, params, optimizer, world, *, already_backward=False):
    finite = torch.isfinite(loss.detach()).int()
    if world > 1:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError("nonfinite loss on at least one rank")
    if not already_backward:
        loss.backward()
    grad_norm = _sync_grads(params, world)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return grad_norm


def load_example(dataset, idx, backend):
    # Every requested idx must resolve to its own cache/video, including scans.
    batch = dataset._load_row(idx)
    from pathlib import Path
    requested = dataset.rows[idx]
    if (Path(batch["cache"]).resolve() != Path(requested["cache"]).resolve()
            or Path(batch["video"]).resolve() != Path(requested["video"]).resolve()):
        raise ValueError("DMD resolved cache/video identity mismatch")
    if batch.get("traj_valid") is False:
        raise ValueError("DMD requires valid spatial action; refusing silent drop")
    maps = load_precomputed_maps(batch["cache"])
    if maps is None:
        eef = batch.get("eef_v2")
        video = batch.get("video") or batch.get("name")
        rec = backend.head_calib.get(video)
        z = batch["video_latents"]
        packed = {"latent_t": z.shape[-3], "latent_h_patched": z.shape[-2]//2,
                  "latent_w_patched": z.shape[-1]//2}
        if not backend.head_calib.is_good(video):
            raise ValueError(f"no good calibration: {video}")
        # Render FULL original timeline, then prefix slice; matches full-cache
        # latent timestamps and avoids remapping 243 eef rows to 7/17 latents.
        maps = build_maps_for_batch(eef, rec, backend.head_calib.clips_dir, packed,
            pixel_h=backend.height, pixel_w=backend.width)
    if maps is None:
        raise ValueError("missing spatial map and calibrated eef")
    return batch, maps


class ControlPrefixError(ValueError):
    """Explicitly inadmissible control prefix, not a cache identity/load error."""


def validate_control_prefix(maps, *, require_action_difference=False):
    if not maps.numel() or not bool(torch.isfinite(maps).all()):
        raise ControlPrefixError("nonfinite_prefix")
    if not bool(maps.abs().any()):
        raise ControlPrefixError("zero_prefix")
    delta = maps - control_map_variant(maps, "hold")
    if require_action_difference:
        if not bool(torch.isfinite(delta).all()):
            raise ControlPrefixError("nonfinite_gt_hold_difference")
        if not bool(delta.abs().any()):
            raise ControlPrefixError("zero_gt_hold_difference")
    return dict(maps_finite=True, maps_nonzero_numel=int(maps.count_nonzero()),
                gt_hold_difference_finite=bool(torch.isfinite(delta).all()),
                gt_hold_difference_nonzero_numel=int(delta.count_nonzero()),
                gt_hold_difference_max_abs=float(delta.abs().max()))


def select_control_example(dataset, backend, order, start_position, frames, *,
                           require_action_difference=False, seed=SMOKE_SELECTION_SEED,
                           max_candidates=SMOKE_SCAN_LIMIT, record=None):
    """First admissible prefix in a fixed permutation; never neighbouring-row fallback.

    Only documented prefix-contract rejections may advance this explicit scan.
    Identity, unreadable cache, missing calibration and crop errors remain fatal.
    Selection does not query the teacher or look at loss/quality scores.
    """
    if not len(order) or not 1 <= max_candidates <= SMOKE_SCAN_LIMIT:
        raise ValueError("control scan requires nonempty order and limit within 1..256")
    candidates = []
    for offset in range(min(max_candidates, len(order))):
        position = (start_position + offset) % len(order)
        idx = int(order[position])
        try:
            raw, full_maps = load_example(dataset, idx, backend)
            batch, maps = crop_prefix(raw, full_maps, frames)
        except Exception as exc:
            exc.control_scan_context = f"fatal candidate_index={idx} permutation_position={position}"
            raise
        event = dict(candidate_index=idx, permutation_position=position, frames=frames,
                     cache=str(Path(raw["cache"]).resolve()), video=str(Path(raw["video"]).resolve()))
        try:
            control = validate_control_prefix(maps, require_action_difference=require_action_difference)
        except ControlPrefixError as exc:
            allowed = {"zero_prefix", "nonfinite_prefix"}
            if require_action_difference:
                allowed.update(("zero_gt_hold_difference", "nonfinite_gt_hold_difference"))
            if str(exc) not in allowed:
                raise
            event.update(accepted=False, reason=str(exc))
            candidates.append(event)
            if record is not None:
                record(event)
            continue
        event.update(accepted=True, reason="accepted", control_prefix=control)
        candidates.append(event)
        if record is not None:
            record(event)
        selection = dict(protocol=SMOKE_SELECTION_PROTOCOL, seed=seed, index_size=len(order),
                         start_position=start_position % len(order), max_candidates=max_candidates,
                         initial_index=int(order[start_position % len(order)]), final_index=idx,
                         checked_count=len(candidates), rejected_count=len(candidates)-1,
                         rejection_reasons=[c["reason"] for c in candidates if not c["accepted"]],
                         require_action_difference=require_action_difference, candidates=candidates)
        return raw, batch, maps, idx, selection
    raise RuntimeError(f"control scan exhausted: initial_index={int(order[start_position % len(order)])} "
                       f"rejected_count={len(candidates)} max_candidates={max_candidates}; "
                       f"rejected={json.dumps(candidates)}; no forward")


def select_smoke_example(dataset, backend, order, start_position, frames, **kwargs):
    return select_control_example(dataset, backend, order, start_position, frames,
                                  require_action_difference=True, **kwargs)


def load_step_example(dataset, backend, order, start_position, frames, *, rank, world,
                      smoke=False, seed=SMOKE_SELECTION_SEED,
                      max_candidates=SMOKE_SCAN_LIMIT, record=None):
    """Scan locally, then synchronize only fatal load errors before any forward."""
    result, load_error = None, None
    try:
        selector = select_smoke_example if smoke else select_control_example
        result = selector(dataset, backend, order, start_position, frames, seed=seed,
                          max_candidates=max_candidates, record=record)
    except Exception as exc:
        initial_index = int(order[start_position % len(order)]) if len(order) else None
        load_error = (f"rank{rank} initial_row{initial_index}: {type(exc).__name__}: {exc}; "
                      f"context={getattr(exc, 'control_scan_context', '')}")
    load_errors = [None] * world if world > 1 else [load_error]
    if world > 1:
        dist.all_gather_object(load_errors, load_error)
    if any(load_errors):
        raise RuntimeError(f"strict DMD cache load failed; only explicit control-prefix scan allowed: {load_errors}")
    return result


def save_state(out, step, runner, optimizers, args, *, contract=None, step500_gate=None):
    from safetensors.torch import save_file
    folder = out / f"step_{step:06d}"
    folder.mkdir(exist_ok=False)
    for role in ("student", "fake"):
        state = runner.adapter_state(role)
        if state:
            filename = "student_raw_lora.safetensors" if runner.traj_consistency and role == "student" else f"{role}_lora.safetensors"
            save_file(state, str(folder / filename))
    if runner.traj_consistency:
        # Canonical student files ARE the preselected deployment EMA, not raw.
        ema = {f"layers.{i}.{bank}.student": getattr(layer, f"ema_{bank}").detach().cpu().contiguous()
               for i, layer in enumerate(runner.layers) for bank in ("a", "b")}
        save_file(ema, str(folder / "student_lora.safetensors"))
        save_file({"weight": runner.endpoint_time.ema_weight.detach().cpu().contiguous()},
                  str(folder / "student_endpoint_time.safetensors"))
        save_file({"weight": runner.endpoint_time.student.weight.detach().cpu().contiguous()},
                  str(folder / "student_raw_endpoint_time.safetensors"))
    torch.save({"optimizers": [o.state_dict() for o in optimizers], "step": step,
                "fake_optimizer_roles": list(getattr(runner, "fake_optimizer_roles", []))}, folder / "optimizer.pt")
    artifacts = {p.name: file_sha256(p) for p in folder.iterdir()
                 if p.suffix in (".pt", ".safetensors")}
    adapter_layout = {role: adapter_header(folder / f"{role}_lora.safetensors")
                      for role in ("student", "fake") if (folder / f"{role}_lora.safetensors").is_file()}
    gate = copy.deepcopy(step500_gate)
    if step == 500 and gate and gate.get("passed"):
        gate["student_sha256"] = artifacts["student_lora.safetensors"]
    (folder / "manifest.json").write_text(json.dumps({**vars(args), "step": step,
        "run_contract": contract, "step500_gate": gate, "artifact_sha256": artifacts,
        "adapter_layout": adapter_layout,
        "reference_timeline": "src_idx", "reference_version": REFERENCE_VERSION,
        "alignment_version": ALIGNMENT_VERSION, "rng_contract": RNG_CONTRACT,
        "teacher": str(TEACHER), "sample_cfg": 1, "video_shift": 12,
        "audio_shift": 3, "spatial": "frozen_teacher_shared_hold_diff",
        "layer_paths": [n for n, l in runner.backend.dit.named_modules() if isinstance(l, RoleLinear)],
        **(dict(sample_weights="raw", deployment_mapping="native_eight_step_euler",
                production_approved=False, dmd_allowed=False)
           if getattr(runner, "sparse_paired", False) else {}),
        **(dict(sample_weights="ema", ema_decay=TRAJCONS_EMA_DECAY,
                deployment_mapping="endpoint_conditioned_interval", prefix_weights="ema",
                trajcons_loss=TRAJCONS_LOSS)
           if runner.traj_consistency else {}),
        **(dict(sample_weights="raw", deployment_mapping="native_eight_step_euler",
                entity_reader="rgb_geometry_v1_uncalibrated", entity_reader_calibrated=False,
                entity_gradient="eight_interval_video_audio_vjp_replay")
           if getattr(runner, "entity_pair", False) else {})}, indent=2))


def load_student(checkpoint: str | Path, device="cuda:0") -> FollowDistiller:
    """Load our student ONLY (no fake optimizer/critic); sample with generate().

    Input reference / text / sliced maps are supplied by caller. Returns latents;
    this helper neither starts an evaluation nor loads VAE or text encoders.
    """
    from safetensors.torch import load_file
    path = Path(checkpoint).resolve()
    if not path.is_relative_to(ROOT / "outputs"):
        raise ValueError("student checkpoint must be in this repo's outputs")
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("alignment_version") != ALIGNMENT_VERSION:
        raise ValueError("legacy student alignment buffers require a separate explicit legacy evaluator")
    if manifest["teacher"] != str(TEACHER) or manifest["sample_cfg"] != 1:
        raise ValueError("not an action-following student from the specified teacher")
    backend = make_backend(device, TEACHER)
    layers = inject_roles(backend.dit, manifest["lora_rank"], 0,
                          manifest["lora_blocks"], manifest["lora_targets"])
    paths = [n for n, l in backend.dit.named_modules() if isinstance(l, RoleLinear)]
    if paths != manifest["layer_paths"]:
        raise ValueError("student adapter layout mismatch")
    runner = FollowDistiller(backend, layers)
    runner.run_contract = manifest.get("run_contract")
    if manifest.get("student_attn") == "vsa_triton":
        configure_student_attention(backend.dit, argparse.Namespace(
            student_attn="vsa_triton", vsa_sparsity=manifest["vsa_sparsity"],
            vsa_tile_size=manifest["vsa_tile_size"], vsa_fastvideo_root=manifest["vsa_fastvideo_root"]))
    if manifest.get("regression_objective") == "entity_pair":
        if (manifest.get("sample_weights") != "raw" or manifest.get("student_steps") != 8
                or manifest.get("video_shift") != 12 or manifest.get("audio_shift") != 3):
            raise ValueError("entity deployment requires raw native eight-step weights")
        runner.entity_pair = True
    if manifest.get("regression_objective") == "traj_consistency":
        if (manifest.get("sample_weights") != "ema" or manifest.get("ema_decay") != TRAJCONS_EMA_DECAY
                or manifest.get("student_steps") != 8 or manifest.get("video_shift") != 12
                or manifest.get("audio_shift") != 3):
            raise ValueError("trajectory deployment requires the fixed eight-interval EMA manifest")
        runner.enable_traj_consistency()
        endpoint = load_file(str(path / "student_endpoint_time.safetensors"))
        if set(endpoint) != {"weight"}:
            raise ValueError("unexpected endpoint time conditioning keys")
        with torch.no_grad():
            runner.endpoint_time.student.weight.copy_(endpoint["weight"])
            runner.endpoint_time.ema_weight.copy_(endpoint["weight"])
    state = load_file(str(path / "student_lora.safetensors"))
    with torch.no_grad():
        for i, layer in enumerate(layers):
            for bank_name, bank in (("a", layer.a), ("b", layer.b)):
                bank["student"].copy_(state.pop(f"layers.{i}.{bank_name}.student"))
                if runner.traj_consistency:
                    getattr(layer, f"ema_{bank_name}").copy_(bank["student"])
    if state:
        raise ValueError("unexpected student adapter keys")
    backend.dit.requires_grad_(False).eval()
    runner.select("ema" if runner.traj_consistency else "student")
    return runner


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enable-dmd", action="store_true", help="explicit opt-in; off by default")
    p.add_argument("--enable-paired-regression", action="store_true",
                   help="separate opt-in for dense↔sparse regression only; never enables DMD")
    p.add_argument("--stage", choices=("regression", "dmd", "both"), default="both")
    p.add_argument("--steps", type=int, default=3000, help="generator optimizer steps, including warm start")
    p.add_argument("--regression-steps", type=int, default=500)
    p.add_argument("--regression-objective", choices=("endpoint", "on_policy", PAIRED_OBJECTIVE, "cfg_residual", "meanflow", "traj_consistency", "entity_pair"), default="endpoint")
    p.add_argument("--trajcons-substeps", type=int, default=4,
                   help="adjacent guided solver intervals per deployment bin (not meanflow targets)")
    p.add_argument("--action-delta-weight", type=float, default=0.0,
                   help="paired same-state GT-hold supervision, not a velocity anchor sweep")
    p.add_argument("--dmd-readout", choices=("x0", "endpoint"), default="x0",
                   help="endpoint uses actual 8-step sample, last-step truncated gradient")
    p.add_argument("--teacher-substeps", type=int, default=4,
                   help="legacy compatibility parameter; unused by endpoint regression")
    p.add_argument("--teacher-cfg", type=int, choices=(1, 4), default=4,
                   help="frozen teacher guidance; CFG1 uses only the conditional forward")
    p.add_argument("--student-steps", type=int, choices=(8,), default=8)
    p.add_argument("--student-attn", choices=("dense", "vsa_triton"), default="dense")
    p.add_argument("--vsa-tile-size", type=int, default=64)
    p.add_argument("--vsa-sparsity", type=float, default=0.0)
    p.add_argument("--vsa-fastvideo-root", default=str(ROOT.parent / "FastVideo-vsa-h200"))
    p.add_argument("--mix-steps", action="store_true", help="legacy flag; new 4-step/mixed-grid runs are disabled")
    p.add_argument("--horizons", default="22,56")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--fake-rank", type=int, default=8)
    p.add_argument("--fake-exit-banks", type=int, choices=(1, 8), default=1,
                   help="1 shared fake (control); 8 banks routed by generator exit index, never renoise sigma")
    p.add_argument("--lora-blocks", type=int, default=16)
    p.add_argument("--fake-blocks", type=int, help="fake coverage; defaults to student coverage")
    p.add_argument("--lora-targets", default="to_qkv,to_out,linear_1,linear_2")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--regression-lr", type=float,
                   help="student regression learning rate; defaults to --lr")
    p.add_argument("--fake-lr", type=float, default=1e-4)
    p.add_argument("--fake-updates", type=int, default=5)
    p.add_argument("--fake-warmup", type=int, default=10, help="extra fake-only updates at DMD transition")
    p.add_argument("--anchor-weight", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--index", default=str(INDEX))
    p.add_argument("--out", default=str(ROOT / "outputs/sft_h3_32gpu_dmd_follow"))
    p.add_argument("--resume", help="our adapter-only checkpoint folder; never a base Turbo/PDD adapter")
    p.add_argument("--paired-init-from", help="internal same-parent previous sparse arm FINAL student adapter; not resume")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bounded-diag", action="store_true",
                   help="explicit single-GPU CFG1 meanflow diagnostic, 3..100 steps; never a quality gate")
    p.add_argument("--control-scan-max-candidates", type=int, default=SMOKE_SCAN_LIMIT)
    args = p.parse_args(argv)
    if args.regression_lr is None:
        args.regression_lr = args.lr
    if args.fake_blocks is None:
        args.fake_blocks = args.lora_blocks
    return args


def student_learning_rate(args, stage, step):
    """Global-step warmup is shared across stages, never restarted at DMD."""
    base_lr = args.regression_lr if stage == "regression" else args.lr
    return base_lr * min(1.0, step / max(1, args.warmup))


@torch.no_grad()
def initialize_smoke_lora_b(args, layers):
    """Break the CFG1 identity ONLY for smoke, before optimizer snapshots.

    A private CPU RNG makes the perturbation reproducible on CPU/CUDA without
    advancing adapter/data/noise RNG streams. Teacher, A and fake stay intact.
    This creates an engineering-test residual, not a quality-training recipe.
    """
    if not args.smoke or args.teacher_cfg != 1:
        return None
    generator = torch.Generator(device="cpu").manual_seed(SMOKE_LORA_B_INIT_SEED)
    count, numel, nonzero, maximum = 0, 0, 0, 0.0
    for layer in layers:
        if "student" not in layer.b:
            continue
        b = layer.b["student"]
        perturbation = torch.randn(b.shape, generator=generator, dtype=torch.float32,
                                   device="cpu") * SMOKE_LORA_B_INIT_STD
        b.copy_(perturbation.to(device=b.device, dtype=b.dtype))
        count += 1
        numel += b.numel()
        nonzero += int(torch.count_nonzero(perturbation))
        maximum = max(maximum, float(perturbation.abs().max()))
    if not count or not nonzero:
        raise ValueError("CFG1 smoke requires nonempty student LoRA B initialization")
    return dict(protocol="smoke_cfg1_student_b_normal_v1", seed=SMOKE_LORA_B_INIT_SEED,
                std=SMOKE_LORA_B_INIT_STD, rng="private_cpu_generator_float32",
                role="student", bank="b", layer_count=count, numel=numel,
                nonzero_numel=nonzero, max_abs=maximum)


@torch.no_grad()
def smoke_parameter_update(params, before, *, lr=0.0, weight_decay=0.0):
    """Measure actual stored adapter changes, not gradients or optimizer calls.

    Smoke-only observation; it neither changes weights nor promises that the
    resulting model's outputs/quality improved. No teacher tensors are sampled.
    """
    if not params or len(params) != len(before):
        raise ValueError("smoke update requires matching nonempty parameter snapshots")
    changed, maximum, finite = 0, 0.0, True
    non_decay_changed, non_decay_maximum = 0, 0.0
    for param, previous in zip(params, before, strict=True):
        if param.shape != previous.shape:
            raise ValueError("smoke parameter snapshot shape mismatch")
        delta = param.detach().float() - previous.float()
        finite = finite and bool(torch.isfinite(delta).all()) and bool(torch.isfinite(param).all())
        changed += int(torch.count_nonzero(delta))
        maximum = max(maximum, float(delta.abs().max()))
        # Same stored-dtype multiplication as AdamW's decoupled weight decay.
        # Moving random A by decay with B still zero is NOT a learning update.
        decayed = previous.clone().mul_(1 - lr * weight_decay)
        non_decay_delta = param.detach().float() - decayed.float()
        non_decay_changed += int(torch.count_nonzero(non_decay_delta))
        non_decay_maximum = max(non_decay_maximum, float(non_decay_delta.abs().max()))
    return dict(parameter_update_visible=finite and changed > 0 and maximum > 0
                and non_decay_changed > 0 and non_decay_maximum > 0,
                parameter_changed_numel=changed, parameter_delta_max_abs=maximum,
                parameter_non_decay_changed_numel=non_decay_changed,
                parameter_non_decay_delta_max_abs=non_decay_maximum,
                parameters_finite=finite)


def main():
    args = parse_args()
    if not args.enable_dmd and not args.enable_paired_regression:
        raise SystemExit("post-training disabled; pass the explicit --enable-dmd or --enable-paired-regression opt-in")
    if args.mix_steps:
        raise SystemExit("4-step ablation cancelled; new runs require 8-step Euler / CFG 1 / shift 12")
    validate_training_args(args)
    from echo_rw.h3_dmd_probes import probe_settings, run_dmd_probe_safely, should_probe
    probe_enabled, probe_every = probe_settings()
    regression_probe_steps = args.regression_steps if args.stage != "dmd" else 0
    if args.smoke:
        smoke_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if smoke_devices not in ("4", "4,5,7") or args.stage == "both" or args.steps > 2:
            raise SystemExit("smoke strictly requires GPU 4 or 4,5,7 / one stage / at most two steps")
        if int(os.environ.get("WORLD_SIZE", "1")) != len(smoke_devices.split(",")):
            raise SystemExit("smoke rank count must match the allowed visible GPUs")
    horizons = [int(n) for n in args.horizons.split(",")]
    if any(n not in (22, 56) and not (args.smoke and n == 5) for n in horizons):
        raise SystemExit("horizons must be 22/56 (5 allowed only for OOM smoke retry)")
    if args.lora_rank < 1 or args.lora_blocks < 1 or args.steps < 1 or args.fake_updates < 0 or (args.stage != "regression" and args.fake_updates < 1) or args.teacher_substeps < 1 or args.fake_warmup < 0:
        raise SystemExit("invalid training hyperparameters")
    if args.stage != "regression" and args.fake_rank < 1:
        raise SystemExit("DMD requires a trainable fake LoRA")
    out = Path(args.out).resolve()
    if not out.is_relative_to(ROOT / "outputs") or out in (TEACHER, TEACHER.parent) or any(
            p.startswith(("sft_h3_32gpu_v0", "sft_h3_32gpu_v3")) for p in out.parts):
        raise SystemExit("output must be a new in-repo outputs directory")
    if out.exists() and any(out.glob("step_*")) and not args.resume:
        raise SystemExit("existing steps: use explicit --resume or a new output; never wipe")
    if not args.resume and any((out / name).exists() for name in ("run.json", "metrics.jsonl", "probes")):
        raise SystemExit("existing experiment evidence: fresh runs require a new output; never overwrite")
    from echo_rw.h3_dmd_probes import PROBE_INDEX
    world = int(os.environ.get("WORLD_SIZE", "1"))
    contract = run_contract(args, PROBE_INDEX, world)
    contract["teacher"] = str(TEACHER)
    paired_init = (validate_init_checkpoint(args, contract, ROOT, TEACHER)
                   if args.regression_objective == PAIRED_OBJECTIVE else None)
    resume_manifest = None
    step500_gate = None
    if args.resume:
        resume = Path(args.resume).resolve()
        if not resume.is_relative_to(ROOT / "outputs"):
            raise ValueError("resume only accepts our in-repo adapter checkpoint")
        resume_manifest = validate_resume_checkpoint(resume, contract, TEACHER)
        step500_gate = resume_manifest["step500_gate"]
        if resume_manifest["step"] >= args.steps:
            raise ValueError("resume requires remaining optimizer steps")
    torch.set_num_threads(4)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local)
    # Identical adapter initialization, distinct data/noise after initialization.
    # Init NCCL only AFTER the long PFS teacher load: an early process-group
    # leaves the c10d TCP store idle for minutes and can drop with
    # "store->get got 0 bytes" on the first post-load barrier (seen on 8-GPU
    # local500). Rendezvous still happens before any training collective.
    torch.manual_seed(20261029)
    backend = make_backend(f"cuda:{local}", TEACHER)
    layers = inject_roles(backend.dit, args.lora_rank,
        0 if args.stage == "regression" else args.fake_rank, args.lora_blocks, args.lora_targets,
        fake_blocks=args.fake_blocks, fake_exit_banks=args.fake_exit_banks,
        role_checkpointing=args.student_attn == "vsa_triton")
    sparse_adapters = configure_student_attention(backend.dit, args)
    if sparse_adapters:
        print(f"[dmd] student_attn=vsa_triton main_blocks={len(sparse_adapters)} "
              f"tile=64 sparsity={args.vsa_sparsity}; teacher/fake=dense", flush=True)
    smoke_lora_b_init = initialize_smoke_lora_b(args, layers)
    if smoke_lora_b_init is not None:
        print("[dmd] smoke_lora_b_init " + json.dumps(smoke_lora_b_init), flush=True)
    ladder_evidence = (not args.smoke and args.teacher_cfg == 1
                       and args.regression_objective == "meanflow" and args.stage == "regression")
    student_lora_init = None
    if ladder_evidence and not args.resume:
        student_b = [layer.b["student"] for layer in layers if "student" in layer.b]
        student_lora_init = dict(protocol="cfg1_meanflow_zero_b_v1", role="student", bank="b",
            seed=20261029, nonzero_numel=sum(int(p.count_nonzero()) for p in student_b))
        if student_lora_init["nonzero_numel"] != 0:
            raise ValueError("fresh CFG1 meanflow requires zero student LoRA B")
        print("[dmd] student_lora_init " + json.dumps(student_lora_init), flush=True)
    runner = FollowDistiller(backend, layers)
    runner.teacher_cfg = args.teacher_cfg
    runner.regression_objective = args.regression_objective
    runner.run_contract = contract
    runner.sparse_paired = args.regression_objective == PAIRED_OBJECTIVE
    runner.exitstep_on_policy = is_exitstep_on_policy(args)
    runner.entity_pair = args.regression_objective == "entity_pair"
    if args.regression_objective == "traj_consistency":
        runner.enable_traj_consistency()
    if paired_init is not None:
        from safetensors.torch import load_file
        paths = [n for n, l in backend.dit.named_modules() if isinstance(l, RoleLinear)]
        if paths != paired_init["manifest"]["layer_paths"]:
            raise ValueError("paired init adapter layer layout mismatch")
        runner.load_adapter_state("student", load_file(str(Path(paired_init["path"]) / "student_lora.safetensors")))
        print("[paired-reg] internal student-only initialization " + json.dumps(
            {k: v for k, v in paired_init.items() if k != "manifest"}), flush=True)
    sp, fp = runner.parameters("student"), runner.parameters("fake")
    so = torch.optim.AdamW(sp, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    fake_opts = runner.fake_optimizers(args.fake_lr)
    runner.fake_optimizer_roles = list(fake_opts)
    opts = [so] + list(fake_opts.values())
    start_step = 0
    if args.resume:
        from safetensors.torch import load_file
        resume = Path(args.resume).resolve()
        if not resume.is_relative_to(ROOT / "outputs") or not (resume / "manifest.json").is_file():
            raise ValueError("resume only accepts our in-repo adapter checkpoint")
        manifest = resume_manifest
        paths = [n for n, l in backend.dit.named_modules() if isinstance(l, RoleLinear)]
        if paths != manifest["layer_paths"]:
            raise ValueError("resume adapter layout mismatch")
        for role in ("student", "fake"):
            path = resume / f"{role}_lora.safetensors"
            if not runner.parameters(role):
                continue
            state = load_file(str(path))
            runner.load_adapter_state(role, state)
        state = torch.load(resume / "optimizer.pt", map_location=f"cuda:{local}", weights_only=True)
        if state["step"] != manifest["step"]:
            raise ValueError("resume optimizer/manifest step mismatch")
        if state.get("fake_optimizer_roles", ["fake"] if fp else []) != runner.fake_optimizer_roles:
            raise ValueError("resume fake optimizer bank order mismatch")
        for o, saved in zip(opts, state["optimizers"], strict=True):
            o.load_state_dict(saved)
        start_step = state["step"]
    torch.manual_seed(20261029 + rank + start_step * world)
    from echo_rw.h3_cache import H3CacheDataset
    ds = H3CacheDataset(args.index, text_dir=backend.spec.get("text_sidecar_dir"))
    if not args.smoke or runner.entity_pair:
        from echo_rw.h3_entity_pair import exclude_probe_episodes
        from echo_rw.h3_dmd_probes import load_dmd_probe_rows
        excluded = exclude_probe_episodes(ds, load_dmd_probe_rows())
        print(f"[dmd] excluded_probe_episode_chunks={excluded}; heldout policy v2", flush=True)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({**vars(args), "run_contract": contract,
            **({"paired_initialization": {k: v for k, v in paired_init.items() if k != "manifest"}}
               if paired_init is not None else {}),
            **({"cfg_residual_contract": dict(teacher_residual="4*(vc-vu)",
                student_residual="sc-su", maps="identical", state="stopgrad_student_cfg1_prefix",
                weights=CFG_RESIDUAL_WEIGHTS, av_reduction="available_modality_mean",
                student_null="training_and_acceptance_only", sample_cfg=1,
                parameterization=CFG_RESIDUAL_PARAMETERIZATION, student_null_adapter="off_base_only",
                acceptance="residual_huber_and_l1", gate="strict_D22_ge_0.5_at_step500")}
               if args.regression_objective == "cfg_residual" else {}),
            **({"student_lora_init": student_lora_init} if student_lora_init is not None else {}),
            **({"execution_environment": {key: os.environ.get(key) for key in
                ("CUDA_VISIBLE_DEVICES", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "DMD_PROBE", "DMD_PROBE_EVERY")}}
               if ladder_evidence else {}),
            **({"smoke_lora_b_init": smoke_lora_b_init} if smoke_lora_b_init is not None else {}),
            "reference_timeline": "src_idx", "reference_version": REFERENCE_VERSION,
            "alignment_version": ALIGNMENT_VERSION, "rng_contract": RNG_CONTRACT,
            "legacy_AV_limitations": "video-only fake/surrogate; endpoint audio detach unchanged",
            **({"smoke_selection_contract": dict(protocol=SMOKE_SELECTION_PROTOCOL,
                seed=SMOKE_SELECTION_SEED, max_candidates=args.control_scan_max_candidates,
                start_rule="global_step_offset_plus_rank", records=len(ds))} if args.smoke else {}),
            "control_selection_contract": dict(protocol=SMOKE_SELECTION_PROTOCOL,
                seed=SMOKE_SELECTION_SEED, max_candidates=args.control_scan_max_candidates,
                require_action_difference=args.smoke, start_rule="global_step_offset_plus_rank",
                records=len(ds))}, indent=2))
        print(f"[dmd] world={world} records={len(ds)} teacher_cfg={runner.teacher_cfg} sample_cfg=1 student_params={sum(p.numel() for p in sp)} fake_params={sum(p.numel() for p in fp)}", flush=True)
        print(f"[dmd-probe] enabled={probe_enabled} every={probe_every} final={args.steps} groups=4 horizons=243 full_clip_243 steps=8 cfg=1", flush=True)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2), device_id=torch.device(f"cuda:{local}"))
        # Rank0 has created out/; pin the CUDA device so barrier does not warn
        # about an unknown device mapping and re-open a stale store path.
        dist.barrier(device_ids=[local])
    if runner.sparse_paired and not args.smoke:
        # Measure each arm AFTER its init and BEFORE optimizer step 1.
        run_dmd_probe_safely(runner, out, 0, rank, world, regression_steps=args.steps)
        if world > 1:
            dist.barrier(device_ids=[local])
    t0 = time.monotonic()
    accepted_updates = 0
    for step in range(start_step+1, args.steps+1):
        stage = "regression" if args.stage == "regression" or (args.stage == "both" and step <= args.regression_steps) else "dmd"
        if stage == "dmd":
            runner.reset_alignment_stats()
        # Shared permutations give distinct rank starting positions; each rank
        # scans locally (accepted positions may overlap). No index rewrite.
        epoch, offset = divmod((step-1)*world, len(ds))
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(20261029+epoch))
        idx = int(order[(offset + rank) % len(ds)])
        frames = horizons[(step-1) % len(horizons)]
        def record_candidate(event):
            event = dict(step=step, rank=rank, **event)
            label = "smoke_candidate" if args.smoke else "control_candidate"
            print(f"[dmd] {label} " + json.dumps(event), flush=True)
            with (out / f"selection.rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(event)+"\n")
        raw, batch, maps, idx, selection = load_step_example(ds, backend, order,
            offset + rank, frames, rank=rank, world=world, smoke=args.smoke,
            seed=SMOKE_SELECTION_SEED+epoch, max_candidates=args.control_scan_max_candidates,
            record=record_candidate)
        control_prefix = selection["candidates"][-1]["control_prefix"]
        x0 = batch["video_latents"].unsqueeze(0).to(f"cuda:{local}", torch.bfloat16)
        noise = torch.randn_like(x0)
        audio = torch.zeros(2, 32, audio_latent_t(frames), device=x0.device, dtype=x0.dtype)
        k = args.student_steps
        gate = spatial_heat_gate_for_x0(maps, x0)
        so.param_groups[0]["lr"] = student_learning_rate(args, stage, step)
        metrics = {"step": step, "rank": rank, "stage": stage, "frames": frames, "student_steps": k,
            "requested_index": idx, "requested_cache": ds.rows[idx]["cache"],
            "resolved_cache": str(Path(raw["cache"]).resolve()), "resolved_video": str(Path(raw["video"]).resolve()),
            "resolved_episode": resolved_episode_key(raw["video"])}
        metrics.update(control_selection=selection, initial_index=selection["initial_index"],
                       final_index=selection["final_index"], rejected_count=selection["rejected_count"],
                       rejection_reasons=selection["rejection_reasons"], control_prefix=control_prefix)
        if args.smoke:
            metrics.update(smoke_selection=selection, rejected_count=selection["rejected_count"],
                           initial_requested_index=selection["initial_index"], control_prefix=control_prefix)
            if smoke_lora_b_init is not None:
                metrics["smoke_lora_b_init"] = smoke_lora_b_init
        already_backward = False
        if stage == "regression":
            if args.regression_objective == "entity_pair":
                loss, details = runner.entity_pair_backward(noise, audio, batch, maps)
                metrics.update(details, action_variant="gt_and_hold")
                already_backward = True
            elif args.regression_objective == "traj_consistency":
                generator = torch.Generator().manual_seed(20261103+step)
                ri = int(torch.randint(8, (), generator=generator))
                fi = int(torch.randint(args.trajcons_substeps, (), generator=generator))
                held = bool(torch.randint(2, (), generator=generator))
                # GT/hold are legal conditional samples, with independent real
                # prefixes; never construct a same-state action-delta target.
                tc_maps = control_map_variant(maps, "hold") if held else maps
                loss, details = runner.traj_consistency_backward(noise, audio, batch, tc_maps,
                    ri, fi, gate, args.trajcons_substeps)
                metrics.update(details, action_variant="hold" if held else "gt")
                already_backward = True
            elif args.regression_objective == "cfg_residual":
                ri = int(torch.randint(k, (), generator=torch.Generator().manual_seed(20261029+step)))
                loss, details = runner.cfg_residual_backward(noise, audio, batch, maps, k, ri, gate)
                metrics.update(details)
                already_backward = True
            elif args.regression_objective == "dense_sparse_paired":
                ri = int(torch.randint(k, (), generator=torch.Generator().manual_seed(20261029+step)))
                loss, details = runner.dense_sparse_paired_backward(noise, audio, batch, maps, k, ri, gate)
                metrics.update(details)
                already_backward = True
            elif args.regression_objective == "on_policy":
                ri = int(torch.randint(k, (), generator=torch.Generator().manual_seed(20261029+step)))
                loss, details = runner.on_policy_backward(noise, audio, batch, maps, k, ri, gate,
                                                         args.action_delta_weight)
                metrics.update(details)
                already_backward = True
            elif args.regression_objective == "meanflow":
                ri = int(torch.randint(k, (), generator=torch.Generator().manual_seed(20261029+step)))
                loss, details = runner.meanflow_backward(noise, audio, batch, maps, k, ri, gate,
                                                        args.teacher_substeps)
                metrics.update(details)
                already_backward = True
            else:
                pred, target = runner.regression_endpoints(noise, audio, batch, maps, k)
                loss = normalized_huber(pred, target, gate)
        else:
            gv, ga = euler_grid(k), euler_grid(k, AUDIO_SHIFT)
            j = int(torch.randint(k, ()).item())
            sigma, sigma_a = float(gv[j]), float(ga[j])
            xt = (1-sigma)*x0 + sigma*noise
            # Legacy x0 readouts use a shared uniform grid index. The true
            # endpoint path backprops ONLY the last update, as generate does.
            ri = k-1 if args.dmd_readout == "endpoint" else int(torch.randint(
                k, (), generator=torch.Generator().manual_seed(20261029+step)))
            # All ranks draw the same CPU-seeded ri. Noise/data remain rank-local;
            # the ordered all-reduces and bank optimizer are identical globally.
            fake_role = runner.fake_role(ri)
            active_fp, active_fo = runner.parameters(fake_role), fake_opts[fake_role]
            metrics["rollout_index"] = ri
            metrics["dmd_readout"] = args.dmd_readout
            metrics.update(fake_exit_index=ri, fake_bank=fake_role, fake_exit_banks=args.fake_exit_banks)
            with torch.no_grad():
                if args.dmd_readout == "endpoint":
                    y, ya = runner.generate(noise, audio, batch, maps, k)
                else:
                    y, ya = runner.training_sample(noise, audio, batch, maps, k, ri)
            first_dmd = args.regression_steps+1 if args.stage == "both" else 1
            paired_alignment = runner.alignment_state()
            num_fake = args.fake_updates + (args.fake_warmup if step == first_dmd else 0)
            for _ in range(num_fake):
                u = float(torch.empty(()).uniform_(0.02, 0.98))
                s, sa = float(shift_sigma(torch.tensor(u), 12)), float(shift_sigma(torch.tensor(u), 3))
                eps = torch.randn_like(y)
                z = (1-s)*y + s*eps
                za = (1-sa)*ya + sa*torch.randn_like(ya)
                pred, _ = runner.alignment_query(paired_alignment, runner.forward, fake_role, z, za, batch, maps, s, sa)
                fl = F.mse_loss(pred.float(), (y-eps).float())
                sync_step(fl, active_fp, active_fo, world)
            with torch.no_grad():
                real = runner.alignment_query(paired_alignment, runner.teacher, z, za, batch, maps, s, sa)
                fake, _ = runner.alignment_query(paired_alignment, runner.forward, fake_role, z, za, batch, maps, s, sa)
                anchor_audio = runner.alignment_query(paired_alignment, runner.regression_audio,
                    x0, noise, audio, batch, maps, k, j) if args.anchor_weight else None
                anchor = runner.alignment_query(paired_alignment, runner.teacher, xt, anchor_audio, batch, maps, sigma, sigma_a) if args.anchor_weight else None
            # Backward anchor BEFORE generating final graph, preventing mutable
            # spatial payload from contaminating activation-checkpoint replay.
            if anchor is not None:
                ap, _ = runner.alignment_query(paired_alignment, runner.forward, "student", xt, anchor_audio, batch, maps, sigma, sigma_a)
                al = args.anchor_weight * F.mse_loss(ap.float(), anchor.float())
                if not torch.isfinite(al):
                    raise FloatingPointError("nonfinite regression anchor")
                al.backward()
                metrics["anchor_loss"] = float(al.detach())
            if args.dmd_readout == "endpoint":
                yg, _ = runner.generate(noise, audio, batch, maps, k, grad_last=True)
            else:
                yg, _ = runner.training_sample(noise, audio, batch, maps, k, ri, build_graph=True)
            loss = dmd_surrogate(yg, real, fake, z, s, gate)
            metrics["fake_loss"] = float(fl.detach())
            metrics["fake_bank_optimizer_steps"] = {role: int(next(iter(opt.state.values()))["step"])
                if opt.state else 0 for role, opt in fake_opts.items()}
        smoke_before = [p.detach().clone() for p in sp] if args.smoke or ladder_evidence else None
        controlled = stage == "regression" and args.regression_objective in ("on_policy", "meanflow", "cfg_residual") and runner._regression_ctx
        if controlled:
            evaluate = runner.cfg_residual_gap if args.regression_objective == "cfg_residual" else runner.regression_gap
            acceptor = accept_exitstep_regression_step if is_exitstep_on_policy(args) else accept_regression_step
            decision = acceptor(sp, so, evaluate, world)
            accepted_updates += decision["accepted"]
            grad_norm = decision["grad_norm"]
            metrics.update(update_accepted=decision["accepted"], update_alpha=decision["alpha"],
                           huber_before=decision["huber_before"], huber_after=decision["huber_after"],
                           l1_before=decision["l1_before"], l1_after=decision["l1_after"],
                           output_delta=decision["output_delta"], update_trials=decision["trials"],
                           committed_output_delta=decision["committed_output_delta"],
                           update_reason=decision["reason"], update_visible=decision["visible"],
                           update_direction=decision["direction"], update_row_span=decision["row_span"],
                           update_correction_trials=decision["correction_trials"],
                           update_decreases=decision["decreases"],
                           update_within_budget=decision["within_budget"],
                           output_noise=decision["output_noise"], huber_noise=decision["huber_noise"],
                           l1_noise=decision["l1_noise"], output_budget=decision["output_budget"],
                           visibility_alpha_lo=decision["visibility_alpha_lo"],
                           visibility_alpha_hi=decision["visibility_alpha_hi"],
                           update_trial_metrics=decision["trial_metrics"],
                           accepted_total=accepted_updates,
                           mean_abs_B=sum(float(layer.b["student"].abs().mean()) for layer in layers if "student" in layer.b)
                           / sum("student" in layer.b for layer in layers))
            if is_exitstep_on_policy(args):
                metrics.update(regression_acceptance=decision["acceptance_protocol"],
                               update_fallback_used=decision["fallback_used"])
            if args.regression_objective == "cfg_residual":
                metrics.update(cfg_residual_huber_before=decision["huber_before"],
                    cfg_residual_huber_after=decision["huber_after"],
                    cfg_residual_l1_before=decision["l1_before"], cfg_residual_l1_after=decision["l1_after"])
        else:
            grad_norm = sync_step(loss, sp, so, world, already_backward=already_backward)
        if smoke_before is not None:
            metrics.update(smoke_parameter_update(sp, smoke_before,
                lr=so.param_groups[0]["lr"], weight_decay=so.param_groups[0]["weight_decay"]))
            del smoke_before
            student_b = [layer.b["student"] for layer in layers if "student" in layer.b]
            metrics.update(student_lora_B_nonzero_numel=sum(int(p.count_nonzero()) for p in student_b),
                           student_lora_B_max_abs=max(float(p.detach().abs().max()) for p in student_b),
                           parameter_update_protocol="gradient_non_decay_lora_v2")
            metrics["parameter_update_visible"] = (metrics["parameter_update_visible"]
                and math.isfinite(grad_norm) and grad_norm > 0 and metrics["student_lora_B_nonzero_numel"] > 0)
        runner.update_ema()  # Exactly once after a synchronized optimizer step.
        value = _mean_scalar(loss, world)
        torch.cuda.synchronize()
        metrics.update(loss=float(value), finite_loss=True, grad_norm=grad_norm,
            elapsed_s=time.monotonic()-t0, peak_gb=torch.cuda.max_memory_allocated()/1024**3)
        if rank == 0:
            print("[dmd] optimizer_step " + json.dumps(metrics), flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics)+"\n")
        else:
            # Preserve each rank's actual identity, not only rank0's sample.
            with (out / f"metrics.rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(metrics)+"\n")
        if args.smoke and not metrics["parameter_update_visible"]:
            raise RuntimeError("smoke requires a finite, visible non-decay student LoRA update with nonzero gradient")
        if (stage == "regression" and args.regression_objective in ("on_policy", "meanflow", "cfg_residual")
                and args.action_delta_weight == 0 and step == 20 and accepted_updates == 0):
            gap_name = "CFG residual" if args.regression_objective == "cfg_residual" else "CFG gap"
            raise RuntimeError(
                f"regression early stop step=20: no update was visible and reduced the {gap_name}; refusing to continue")
        if world > 1:
            dist.barrier(device_ids=[local])
        if should_probe(step, args.steps, probe_every, probe_enabled,
                        regression_steps=regression_probe_steps):
            # Sample errors are recorded per wave; fatal setup/zero-score/
            # collective/manifest errors propagate and terminate this run.
            try:
                run_dmd_probe_safely(runner, out, step, rank, world,
                                     regression_steps=regression_probe_steps)
            except Exception:
                # Preserve failed step500 weights, but never mark them resumable.
                if step == 500 and rank == 0:
                    save_state(out, step, runner, opts, args, contract=contract,
                               step500_gate=dict(step=500, passed=False))
                raise
            if step == 500:
                gate_path = out / "probes/step_000500/manifest.json"
                # banks1 + observe must stay observational even when action_delta
                # disables the exitstep_on_policy acceptor (adelta clears _regression_ctx).
                observe = os.environ.get("DMD_REGRESSION_GATE", "strict") == "observe" and (
                    runner.exitstep_on_policy or runner.sparse_paired
                    or (args.fake_exit_banks == 1 and args.stage == "both"))
                # Legacy exitstep observation can continue its both stage;
                # paired regression has no DMD transition at all. Neither is
                # passed strict-quality/resume/production approval evidence.
                step500_gate = dict(step=500, passed=not observe, manifest=str(gate_path),
                    manifest_sha256=file_sha256(gate_path), reference_version=REFERENCE_VERSION,
                    run_contract=contract, **(dict(mode="observe", observed=True) if observe else {}))
            if world > 1:
                dist.barrier(device_ids=[local])
        if rank == 0 and ((args.save_every and step % args.save_every == 0) or step == args.steps or step == 500):
            save_state(out, step, runner, opts, args, contract=contract, step500_gate=step500_gate)
            if step == 500 and step500_gate:
                step500_gate["student_sha256"] = file_sha256(out / "step_000500/student_lora.safetensors")
        if world > 1:
            dist.barrier(device_ids=[local])
    backend.dit._echo_spatial = None
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
