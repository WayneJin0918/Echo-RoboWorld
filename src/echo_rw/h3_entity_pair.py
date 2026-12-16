"""Decoded-RGB entity pair supervision and exact discrete audio/video VJP.

The bootstrap reader is deliberately NOT a calibrated semantic detector. It is
replaceable, frozen, and receives only RGB plus identities from the first RGB
frame. No EEF, action maps, prompt or hidden control tokens enter this module's
reader. C2 calibration remains required before recommending a cluster run.
"""
from __future__ import annotations

import inspect
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from echo_rw.h3_posttrain_contracts import validate_rgb01


READER_NAME = "rgb_geometry_v1_uncalibrated"
# Fixed dimensionless bootstrap scales, NOT fitted to the current pair/student.
# Replace these together with an independently calibrated reader, never online.
ENTITY_SCALES = dict(position=.05, displacement=.02, relative=.05, appearance=.1)
AUDIO_SCALE = .1


def rgb_frames(video, frames=None):
    """Canonical decoded [1,3,T,H,W] -> [T,3,H,W], never PIL/detach.

    Production RGB readers enforce native [0,1]; generic VJP toy decoders
    only use the layout/finite contract here.
    """
    if video.ndim == 5 and video.shape[0] == 1:
        video = video[0]
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError("entity reader requires decoded RGB [1,3,T,H,W]")
    if frames is not None and video.shape[1] != frames:
        raise ValueError(f"entity decode horizon mismatch: {video.shape[1]} != {frames}")
    if not torch.isfinite(video).all():
        raise FloatingPointError("nonfinite decoded entity video")
    return video.permute(1, 0, 2, 3).float()


class EntityReader(nn.Module):
    """Replaceable video-only reader; fixed identity/support shared by all roles.

    Return equally weighted semantic blocks [time, entity, features]. A reader
    replacement must supply independently calibrated, frozen block scales.
    """
    name = "abstract"
    scales = ENTITY_SCALES
    calibrated = False


class RGBGeometryReader(EntityReader):
    """Soft color/edge template keypoints + moment boxes + RGB appearance.

    Bootstrap object: salient chromatic blob in the central workspace; gripper
    candidates: dark/edge-rich blobs in lower left/right workspace. These are
    RGB heuristics, not verified object/gripper identities. Soft matching is
    differentiable; first-frame anchors/prototypes and all support are frozen.
    No student-dependent occlusion masks or selective frame rejection.
    """
    name = READER_NAME

    def __init__(self, first_rgb, *, size=64):
        super().__init__()
        if first_rgb.ndim != 4 or tuple(first_rgb.shape[:2]) != (1, 3):
            raise ValueError("entity identity bootstrap requires only the first RGB frame [1,3,H,W]")
        validate_rgb01(first_rgb)
        self.size = size
        with torch.no_grad():
            image = F.interpolate(first_rgb.detach().float(), (size, size), mode="bilinear",
                                  align_corners=False)
            yy, xx = torch.meshgrid(torch.linspace(0, 1, size, device=image.device),
                                    torch.linspace(0, 1, size, device=image.device), indexing="ij")
            grid = torch.stack((xx, yy), -1)
            luminance = image.mean(1)[0]
            edge = self.edges(image)[0, 0]
            saturation = image.amax(1)[0] - image.amin(1)[0]
            saliency = F.avg_pool2d((saturation + .1*edge)[None, None], 7, 1, 3)[0, 0]
            workspace = (yy > .15) & (yy < .85) & (xx > .15) & (xx < .85)
            scores = [saliency.masked_fill(~workspace, -1)]
            for left in (True, False):
                sector = (yy > .4) & (yy < .95) & (xx > .05) & (xx < .95)
                sector &= (xx < .45) if left else (xx > .55)
                scores.append((edge*(1-luminance)).masked_fill(~sector, -1))
            centers = torch.stack([grid.reshape(-1, 2)[s.argmax()] for s in scores])
            distance = (grid[None] - centers[:, None, None]).square().sum(-1)
            weights = torch.exp(-distance / (.04**2*2))
            weights = weights / weights.sum((-1, -2), keepdim=True)
            prototypes = torch.einsum("ehw,chw->ec", weights, image[0])
        self.register_buffer("grid", grid)
        self.register_buffer("centers", centers)
        self.register_buffer("prototypes", prototypes)
        self.requires_grad_(False).eval()

    @staticmethod
    def edges(image):
        gray = image.mean(1, keepdim=True)
        dx = F.pad(gray[..., 1:] - gray[..., :-1], (0, 1, 0, 0))
        dy = F.pad(gray[..., 1:, :] - gray[..., :-1, :], (0, 0, 0, 1))
        return (dx.square() + dy.square() + 1e-8).sqrt()

    def forward(self, video):
        validate_rgb01(video)
        image = F.interpolate(rgb_frames(video), (self.size, self.size), mode="bilinear",
                              align_corners=False)
        colors = image.permute(0, 2, 3, 1)
        error = (colors[:, None] - self.prototypes[None, :, None, None]).square().mean(-1)
        prior = (self.grid[None] - self.centers[:, None, None]).square().sum(-1)
        logits = -error / .015 - prior[None] / (2*.30**2)
        weight = logits.flatten(-2).softmax(-1).reshape_as(logits)
        center = torch.einsum("tehw,hwd->ted", weight, self.grid)
        variance = torch.einsum("tehw,tehwd->ted", weight,
                               (self.grid[None, None] - center[:, :, None, None]).square())
        # Uniform box has variance width^2/12. Divide both axes by diagonal.
        box_size = (12*variance + 1e-8).sqrt()
        geometry = torch.cat((center, box_size), -1) / 2**.5
        motion = torch.cat((torch.zeros_like(geometry[:1, :, :2]),
                            geometry[1:, :, :2]-geometry[:-1, :, :2]), 0)
        relative = (geometry[:, :1, :2] - geometry[:, 1:, :2])
        appearance = torch.einsum("tehw,tchw->tec", weight,
                                 torch.cat((image, self.edges(image)), 1))
        return dict(position=geometry, displacement=motion, relative=relative, appearance=appearance)


class FrozenDecoderCheckpointBlock(nn.Module):
    """Local VAE block checkpoint, without inference bundle's train-mode flag.

    The bundled native maybe_checkpoint rejects training; wrapping individual
    frozen decoder blocks retains the original eval values/padding/tiling while
    avoiding all transformer activations being live in one decode backward.
    This in-memory wrapper is never written back to a weight directory.
    """
    def __init__(self, block):
        super().__init__()
        self.block = block.requires_grad_(False)

    def forward(self, *args, **kwargs):
        if torch.is_grad_enabled():
            return checkpoint(self.block, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        return self.block(*args, **kwargs)


def entity_pair_loss(student, teacher, student_audio, teacher_audio, *, scales=ENTITY_SCALES,
                     audio_scale=AUDIO_SCALE):
    """L_branch + L_CF + L_audio; both independent complete rollouts supervised."""
    from echo_rw.h3_dmd import normalized_huber
    if len(student) != 2 or len(teacher) != 2 or len(student_audio) != 2 or len(teacher_audio) != 2:
        raise ValueError("entity pair requires exactly GT and hold branches")
    if not scales or any(not torch.isfinite(torch.tensor(s)) or s < .01 for s in scales.values()):
        raise ValueError("entity block scales must be fixed finite values >= .01")
    if not torch.isfinite(torch.tensor(audio_scale)) or audio_scale < .01:
        raise ValueError("entity audio scale must be fixed, finite and >= .01")
    for blocks in (*student, *teacher):
        if set(blocks) != set(scales):
            raise ValueError("entity reader blocks must exactly match frozen scale blocks")
    for b in scales:
        if any(blocks[b].shape != teacher[0][b].shape for blocks in (*student, *teacher)):
            raise ValueError("entity GT/hold/teacher/student must share identical horizon and entity support")
    branch = [sum(normalized_huber(s[b], t[b], scale=scales[b], floor=.01)
                  for b in scales)/len(scales) for s, t in zip(student, teacher)]
    cf = sum(normalized_huber(student[0][b]-student[1][b],
                             teacher[0][b].detach()-teacher[1][b].detach(),
                             scale=scales[b], floor=.01) for b in scales)/len(scales)
    audio_branch = [normalized_huber(s, t, scale=audio_scale, floor=.01)
                    for s, t in zip(student_audio, teacher_audio)]
    loss = .5*(branch[0]+branch[1]) + cf + .5*(audio_branch[0]+audio_branch[1])
    with torch.no_grad():
        ds = torch.cat([(student[0][b]-student[1][b]).flatten()/scales[b] for b in scales])
        dt = torch.cat([(teacher[0][b]-teacher[1][b]).flatten()/scales[b] for b in scales])
        energy = dt.square().sum()
        projection = (ds*dt).sum()/energy.clamp_min(1e-8)
        metrics = dict(entity_gt_loss=float(branch[0]), entity_hold_loss=float(branch[1]),
            entity_branch_loss=float(.5*(branch[0]+branch[1])), entity_cf_loss=float(cf),
            entity_audio_loss=float(.5*(audio_branch[0]+audio_branch[1])),
            entity_audio_gt_loss=float(audio_branch[0]), entity_audio_hold_loss=float(audio_branch[1]),
            entity_response_cosine=float(F.cosine_similarity(ds, dt, dim=0, eps=1e-8)),
            entity_response_projection=float(projection),
            entity_response_perpendicular_rms=float((ds-projection*dt).square().mean().sqrt()),
            entity_teacher_response_rms=float(dt.square().mean().sqrt()),
            entity_projection_signal_valid=bool(energy > 1e-8))
    return loss, metrics


def rng_state(device):
    return (torch.get_rng_state().clone(),
            torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None)


def restore_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def euler_step(runner, role, x, audio, batch, maps, gv, ga, i):
    if role == "teacher":
        v, av = runner.teacher_outputs(x, audio, batch, maps, gv[i], ga[i])
    else:
        v, av = runner.forward("student", x, audio, batch, maps, gv[i], ga[i])
    # Match native carry/query dtype, including bf16 rounding; no fp32 solver change.
    return x + float(gv[i]-gv[i+1])*v, audio + float(ga[i]-ga[i+1])*av


@torch.no_grad()
def rollout(runner, role, noise, audio, batch, maps, steps=8, *, tape=False):
    from echo_rw.h3_dmd import AUDIO_SHIFT, euler_grid
    if steps != 8:
        raise ValueError("entity pair requires the complete native eight-step grid")
    runner.reset_alignment_stats()
    gv, ga = euler_grid(steps), euler_grid(steps, AUDIO_SHIFT)
    x, at, records = noise.detach().clone(), torch.zeros_like(audio), []
    for i in range(steps):
        if tape:
            records.append(dict(x=x.cpu().clone(), audio=at.cpu().clone(),
                                alignment=runner.alignment_state(), rng=rng_state(x.device)))
        x, at = euler_step(runner, role, x, at, batch, maps, gv, ga, i)
        if not torch.isfinite(x).all() or not torch.isfinite(at).all():
            raise FloatingPointError(f"entity {role} nonfinite state at interval {i}")
    return (x, at), records


def replay_vjp(runner, records, final, cotangents, batch, maps):
    """One live DiT graph at a time; propagate BOTH state cotangents to step 0.

    Leaves at each replay boundary are not a truncation: incoming cotangents
    come from the complete suffix, and shared parameter gradients accumulate.
    Backward finishes before another role/payload can be bound. Refuse any
    grad/no-grad replay value mismatch instead of silently changing the graph.
    """
    from echo_rw.h3_dmd import AUDIO_SHIFT, euler_grid
    if len(records) != 8:
        raise ValueError("entity VJP needs all eight interval records")
    device = final[0].device
    gv, ga = euler_grid(8), euler_grid(8, AUDIO_SHIFT)
    cv, ca = cotangents
    diagnostics = []
    for i in reversed(range(8)):
        record = records[i]
        runner.restore_alignment_state(record["alignment"])
        restore_rng(record["rng"], device)
        x = record["x"].to(device).detach().requires_grad_()
        audio = record["audio"].to(device).detach().requires_grad_()
        nx, na = euler_step(runner, "student", x, audio, batch, maps, gv, ga, i)
        expected = final if i == 7 else (records[i+1]["x"].to(device), records[i+1]["audio"].to(device))
        if not torch.equal(nx.detach(), expected[0]) or not torch.equal(na.detach(), expected[1]):
            raise RuntimeError(f"entity interval {i} replay differs from native no-grad rollout")
        torch.autograd.backward((nx, na), (cv.to(nx.dtype), ca.to(na.dtype)))
        if x.grad is None or audio.grad is None:
            raise RuntimeError(f"entity interval {i} lost a video/audio state cotangent")
        cv, ca = x.grad.detach(), audio.grad.detach()
        if not torch.isfinite(cv).all() or not torch.isfinite(ca).all():
            raise FloatingPointError(f"nonfinite entity cotangent at interval {i}")
        diagnostics.append(dict(interval=i, video_norm=float(cv.float().norm()),
                                audio_norm=float(ca.float().norm())))
        # Drop the graph and old state before constructing the preceding one.
        del nx, na, x, audio, expected
    return (cv, ca), diagnostics


def decode_rgb(backend, latent, frames):
    """Native decode values with frozen weights but differentiable latent input.

    The installed inference VAE has BOTH a no_grad decorator on decode_video
    and eval-mode freeze_scope inside decode. Locally bypass those two gradient
    guards, without switching train mode, changing tiling/solver, or editing the
    third-party VAE. Its temporal padding contract therefore remains unchanged.
    """
    backend._ensure_vae()
    vae = backend.pipe.video_vae
    if isinstance(vae, nn.Module):
        vae.requires_grad_(False).eval()
        decoder = getattr(vae, "decoder", None)
        blocks = getattr(decoder, "transformer_blocks", ())
        for i, block in enumerate(blocks):
            if not isinstance(block, FrozenDecoderCheckpointBlock):
                blocks[i] = FrozenDecoderCheckpointBlock(block).eval()
    decode = vae.decode_video
    unwrapped = inspect.unwrap(getattr(decode, "__func__", decode))
    scope = getattr(vae, "freeze_scope", None)
    had_scope = "freeze_scope" in getattr(vae, "__dict__", {})
    try:
        if scope is not None:
            vae.freeze_scope = lambda _name: nullcontext()
        if unwrapped is getattr(decode, "__func__", decode):
            decoded = decode(latent, dtype=backend.torch_dtype)
        else:
            decoded = unwrapped(vae, latent, dtype=backend.torch_dtype)
    finally:
        if scope is not None:
            if had_scope:
                vae.freeze_scope = scope
            else:
                del vae.freeze_scope
    rgb_frames(decoded, frames)
    if torch.is_grad_enabled() and latent.requires_grad and not decoded.requires_grad:
        raise RuntimeError("VAE decode detached the entity training latent")
    return decoded


def backward_entity_pair(runner, noise, audio, batch, maps, *, reader=None, decode=None, progress=None):
    """Online frozen teacher pairs; serial decode/read VJPs, then interval VJPs.

    Online targets are a minimal implementation (not a 191h precompute job).
    Four complete independent rollouts, same seed noise and frozen initial
    align statistics. Tape stores solver states on CPU, not eight DiT graphs.
    """
    from echo_rw.h3_dmd import control_map_variant
    device = noise.device
    initial_alignment = runner.alignment_state()
    original_roles = [layer.role for layer in runner.layers]
    original_payload = getattr(runner.backend.dit, "_echo_spatial", None)
    initial_rng = rng_state(device)
    forward_rng = initial_rng
    frames = int(batch["num_frames"])
    decode = decode or (lambda z: decode_rgb(runner.backend, z, frames))
    branch_maps = (maps, control_map_variant(maps, "hold"))

    def trace(event, **fields):
        if progress is not None:
            if device.type == "cuda":
                fields.update(allocated_gib=torch.cuda.memory_allocated(device)/1024**3,
                              peak_allocated_gib=torch.cuda.max_memory_allocated(device)/1024**3)
            progress(event, **fields)

    try:
        teacher, student, tapes = [], [], []
        for role in ("teacher", "student"):
            for branch in branch_maps:
                restore_rng(initial_rng, device)
                final, records = rollout(runner, role, noise, audio, batch, branch, tape=role == "student")
                if role == "teacher":
                    teacher.append(final)
                else:
                    student.append(final)
                    tapes.append(records)
                    forward_rng = rng_state(device)
                trace("rollout", role=role, branch="gt" if len(teacher if role == "teacher" else student) == 1 else "hold")
        # Only decode after all no-grad DiT rollouts. Source first-frame identity
        # is shared, fixed, and independent of teacher/student future positions.
        with torch.no_grad():
            if reader is None:
                source = batch["video_latents"].unsqueeze(0).to(device, noise.dtype)
                reference = rgb_frames(decode(source), frames)[:1]
                reader = RGBGeometryReader(reference)
            reader.requires_grad_(False).eval()
            tq = [reader(decode(final[0])) for final in teacher]
            sq = [reader(decode(final[0])) for final in student]
        leaves = [{b: q.detach().requires_grad_() for b, q in blocks.items()} for blocks in sq]
        audio_leaves = [final[1].detach().requires_grad_() for final in student]
        loss, metrics = entity_pair_loss(leaves, tq, audio_leaves,
                                        [final[1] for final in teacher], scales=reader.scales)
        metrics["entity_projection_signal_valid"] = bool(reader.calibrated and metrics["entity_projection_signal_valid"])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite entity pair loss")
        trace("decoded_pair_loss", loss=float(loss.detach()), finite_loss=True, **metrics)
        loss.backward()
        terminal = []
        names = list(reader.scales)
        for final, blocks in zip(student, leaves):
            z = final[0].detach().requires_grad_()

            def read_decoded(latent):
                result = reader(decode(latent))
                return tuple(result[b] for b in names)

            outputs = checkpoint(read_decoded, z, use_reentrant=False, preserve_rng_state=True)
            for name, output in zip(names, outputs):
                if not torch.equal(output.detach(), blocks[name].detach()):
                    raise RuntimeError("entity decoded reader replay mismatch")
            cv, = torch.autograd.grad(outputs, z, grad_outputs=tuple(blocks[b].grad for b in names))
            terminal.append(cv.detach())
            del outputs, z
            trace("decoded_vjp", branch="gt" if len(terminal) == 1 else "hold", video_norm=float(cv.float().norm()))
        if decode is not None and runner.backend.pipe.video_vae is not None:
            # Frozen VAE need not coexist with a live DiT backward graph.
            runner.backend.pipe.video_vae = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        details = []
        for i, (final, tape, branch) in enumerate(zip(student, tapes, branch_maps)):
            _, diag = replay_vjp(runner, tape, final, (terminal[i], audio_leaves[i].grad), batch, branch)
            details.append(diag)
            trace("trajectory_vjp", branch="gt" if i == 0 else "hold", replay_exact=True, intervals=8)
        runner._regression_ctx = None
        metrics.update(entity_reader=reader.name, entity_reader_calibrated=reader.calibrated,
            entity_projection_signal_valid=bool(reader.calibrated and metrics["entity_projection_signal_valid"]),
            entity_scale_source="fixed_bootstrap_not_C2_calibration", entity_block_scales=dict(reader.scales),
            entity_audio_scale=AUDIO_SCALE, entity_gradient="eight_interval_video_audio_vjp_replay",
            entity_replay_steps=16, entity_replay_exact=True, sample_weights="raw",
            entity_decoder_checkpoint="frozen_transformer_blocks_and_decode_read",
            entity_video_terminal_grad_norms=[float(c.float().norm()) for c in terminal],
            entity_audio_terminal_grad_norms=[float(a.grad.float().norm()) for a in audio_leaves],
            entity_cotangents=details, entity_support="all_frames_shared_no_student_mask")
        return loss.detach(), metrics
    finally:
        runner.restore_alignment_state(initial_alignment)
        for layer, role in zip(runner.layers, original_roles):
            layer.role = role
        runner.backend.dit._echo_spatial = original_payload
        restore_rng(forward_rng, device)


def exclude_probe_episodes(dataset, rows):
    """Exclude all chunks of four probe episodes, before fallback data loading."""
    from pathlib import Path
    from echo_rw.h3_dmd_probes import episode_key
    forbidden = {episode_key(row) for row in rows}
    def key(row):
        parts = Path(row.get("video", "")).stem.split("_")
        return "_".join(parts[:3]) if len(parts) >= 3 and parts[0] == "agibot" else None
    before = len(dataset.rows)
    dataset.rows = [row for row in dataset.rows if key(row) not in forbidden]
    if not dataset.rows:
        raise ValueError("no entity training rows remain after excluding probe episodes")
    return before - len(dataset.rows)
