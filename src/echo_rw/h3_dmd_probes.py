"""Student-only DMD follow probes; deliberately separate from SFT dump_probes.

Four fixed AgiBot groups, full 243-frame clips, gt/hold/gt_seed1. Sampling
always uses FollowDistiller.generate (8 intervals, CFG 1, video shift 12;
trajectory-consistency checkpoints use endpoint-conditioned EMA maps),
never H3TrainingModule.sample_video or the teacher's null/CFG forwards.
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from echo_rw.h3_eef_spatial import control_map_variant, load_precomputed_maps
from echo_rw.h3_posttrain_contracts import (REFERENCE_VERSION, ALIGNMENT_VERSION,
    matched_reference, decoded_pils, strict_future_psnr, source_indices)
from echo_rw.probes import (
    future_psnr, load_probe_rows, load_probe_video, tensor_to_pils,
    write_overview, write_probe_visuals,
)

ROOT = Path(__file__).resolve().parents[2]
PROBE_INDEX = ROOT / "indexes/probes_dmd_follow_4group.jsonl"
HORIZONS = (243,)
VARIANTS = ("gt", "hold", "gt_seed1")
SEED = 1234
SELECTION_SEED = 20261031
SELECTION_RULE = (
    "Groups 1/2 preserve probes_robot10s_v2_f243_agibot.jsonl in file order. "
    "Groups 3/4: teacher191h AgiBot-only, 243 frames, sorted by (video, "
    "start_frame, cache), shuffled with random.Random(20261031); take first "
    "two usable distinct (task_id, episode_id) episodes excluding groups 1/2. "
    "Require readable cache/video, valid eef_v2, finite nonzero full-timeline "
    "precomputed spatial map with matching patch grid, and good loadable "
    "head calibration. No RoboCOIN/Galaxea; no score-based selection."
)


def episode_key(row: dict) -> str:
    # Existing SFT episode_id=0/3 are seed offsets, not actual episode IDs.
    parts = Path(row["video"]).stem.split("_")
    if row.get("family") != "agibot" or len(parts) < 4 or parts[0] != "agibot":
        raise ValueError("DMD follow probes require AgiBot clip names")
    return "_".join(parts[:3])


def load_dmd_probe_rows(path: str | Path = PROBE_INDEX) -> list[dict]:
    rows = load_probe_rows(path)
    if len(rows) != 4 or [r.get("probe_group") for r in rows] != [1, 2, 3, 4]:
        raise ValueError("DMD probe index must contain exactly groups 1,2,3,4")
    if len({episode_key(r) for r in rows}) != 4:
        raise ValueError("DMD probe groups must have distinct episodes")
    if any(int(r["num_frames"]) != 243 for r in rows):
        raise ValueError("DMD probe sources must be 243-frame clips")
    return rows


def probe_settings(environ=None) -> tuple[bool, int]:
    env = os.environ if environ is None else environ
    enabled = env.get("DMD_PROBE", "1") != "0"
    every = int(env.get("DMD_PROBE_EVERY", "250")) if enabled else 250
    if every < 1:
        raise ValueError("DMD_PROBE_EVERY must be positive; use DMD_PROBE=0 to disable")
    return enabled, every


def should_probe(step: int, total: int, every: int = 250, enabled: bool = True,
                 *, regression_steps: int = 0) -> bool:
    # The regression gate is mandatory even with a non-divisor probe interval.
    return 0 < step <= total and ((step == 500 and regression_steps >= 500) or
        (enabled and (step % every == 0 or step == total)))


def check_regression_probe(scores: dict, step: int, regression_steps: int, *,
                           require_each_group=False, exitstep_on_policy=False, sparse_paired=False):
    """Keep score integrity mandatory; exitstep observe skips quality thresholds."""
    if not sparse_paired and (step != 500 or regression_steps < 500):
        return
    horizon = next((h for h in scores["by_horizon"] if h["frames"] == 243), {})
    score = horizon.get("mean_gt_minus_hold")
    if (horizon.get("groups") != 4 or not horizon.get("gt_pairs_complete") or
            score is None or not math.isfinite(score)):
        raise RuntimeError("regression gate step=500: missing finite four-group 243-frame mean_gt_minus_hold; refusing DMD")
    mode = os.environ.get("DMD_REGRESSION_GATE", "strict")
    observe = sparse_paired or (mode == "observe" and (not require_each_group or exitstep_on_policy))
    if require_each_group:
        groups = [g for g in scores.get("groups", []) if g["frames"] == 243]
        if (len(groups) != 4 or {g["group"] for g in groups} != {1, 2, 3, 4}
                or any(not g.get("gt_pair_complete") or g.get("gt_minus_hold") is None
                       or not math.isfinite(g["gt_minus_hold"]) for g in groups)):
            raise RuntimeError("regression gate step=500: each of four groups requires finite D243; refusing DMD")
    if observe:
        if sparse_paired:
            print(f"[paired-reg] OBSERVE step={step}: D243={score:.6f} dB threshold=0.5 dB; regression only, production_approved=false", flush=True)
        else:
            print(f"[dmd-probe] OBSERVE regression gate step=500: D243 mean_gt_minus_hold={score:.6f} dB "
                  f"threshold=0.5 dB require_each_group={require_each_group}; continuing training", flush=True)
        return
    if score < 0.5:
        msg = (f"regression gate step=500: 243-frame four-group "
               f"mean_gt_minus_hold={score:.6f} dB < 0.5 dB")
        raise RuntimeError(f"{msg}; refusing DMD")
    if require_each_group and any(g["gt_minus_hold"] < 0.5 for g in groups):
        raise RuntimeError("regression gate step=500: each of four groups requires finite D243 >= 0.5 dB; refusing DMD")


def quality_observation(scores: dict, step: int, regression_steps: int, *,
                        require_each_group=False, exitstep_on_policy=False, training_stage=None,
                        sparse_paired=False) -> dict:
    """Explicit D243 evidence; legacy d22 field names remain for consumers."""
    phase = "regression" if training_stage == "regression" or (
        training_stage != "dmd" and step <= regression_steps) else "dmd"
    mode = os.environ.get("DMD_REGRESSION_GATE", "strict")
    if phase == "dmd" or (require_each_group and not exitstep_on_policy):
        mode = "observe" if phase == "dmd" else "strict"
    if sparse_paired:
        phase, mode = "regression", "observe"
    horizon = next((h for h in scores["by_horizon"] if h["frames"] == 243), {})
    mean = horizon.get("mean_gt_minus_hold")
    groups = {str(g["group"]): g.get("gt_minus_hold") for g in scores.get("groups", []) if g["frames"] == 243}
    finite = mean is not None and math.isfinite(mean)
    each_passed = len(groups) == 4 and all(v is not None and math.isfinite(v) and v >= .5 for v in groups.values())
    complete = (finite and horizon.get("groups") == 4 and horizon.get("gt_pairs_complete")
                and set(groups) == {"1", "2", "3", "4"}
                and all(v is not None and math.isfinite(v) for v in groups.values()))
    return dict(phase=phase, mode=mode, hard_gate=phase == "regression" and step == 500 and mode != "observe",
                metric="time_matched_four_group_GT_minus_hold_243", threshold_db=.5,
                mean_d22_db=mean, group_d22_db=groups,
                mean_meets_threshold=finite and mean >= .5, each_group_meets_threshold=each_passed,
                **(dict(d22_complete=bool(complete), production_approved=False, dmd_allowed=False)
                   if sparse_paired else {}))


def probe_jobs(rows: list[dict], world: int = 1) -> list[dict]:
    if world < 1:
        raise ValueError("world size must be positive")
    jobs = []
    for frames in HORIZONS:
        for row in rows:
            for variant in VARIANTS:
                group = int(row["probe_group"])
                seed0 = SEED + int(row.get("episode_id", group - 1))
                jobs.append(dict(job_id=len(jobs), rank=len(jobs) % world,
                    group=group, frames=frames, variant=variant,
                    seed=seed0 + (variant == "gt_seed1"),
                    slug=f"group{group}_f{frames}_{variant}", row=row))
    return jobs


def prefix_video_record(row: dict, frames: int) -> dict:
    if frames not in HORIZONS:
        raise ValueError("DMD probe horizon must be the full 243-frame clip")
    start = int(row.get("start_frame") or 0)
    # The SFT reader uses mid-alignment by default. Pin the exact full clip
    # to start..start+243 rather than selecting another window.
    return dict(row, start_frame=start, end_frame=start + frames)


def summarize_scores(samples: list[dict]) -> dict:
    """Pair future-only PSNR within group/horizon, never pool frame pixels."""
    pairs, identities = {}, {}
    for sample in samples:
        key = (sample["group"], sample["frames"], sample["variant"])
        if key[0] not in range(1, 5) or key[1] not in HORIZONS or key[2] not in VARIANTS:
            raise ValueError(f"invalid probe identity: {key}")
        if key in identities:
            raise ValueError(f"duplicate probe score: {key}")
        identities[key] = sample  # Nonfinite scores still occupy their identity.
        value = sample.get("psnr_future")
        if value is not None and math.isfinite(value):
            pairs[key] = sample
    # Pairing is a metadata contract, independent of whether a score is finite.
    # Otherwise a NaN could hide a wrong seed, just as it once hid duplicates.
    for frames in HORIZONS:
        for group in range(1, 5):
            gt, hold, seed1 = [identities.get((group, frames, v)) for v in VARIANTS]
            if (gt is not None and hold is not None and gt["seed"] != hold["seed"]) or (
                    seed1 is not None and hold is not None and seed1["seed"] != hold["seed"] + 1):
                raise ValueError("gt/hold must share seed; gt_seed1 must use seed+1")
    groups, summary = [], []
    for frames in HORIZONS:
        horizon_groups = []
        for group in range(1, 5):
            records = [pairs.get((group, frames, v)) for v in VARIANTS]
            complete = all(r is not None for r in records)
            gt, hold, seed1 = records
            gt_complete = gt is not None and hold is not None
            seed1_complete = seed1 is not None and hold is not None
            result = dict(group=group, frames=frames, complete=complete,
                gt_pair_complete=gt_complete, seed1_pair_complete=seed1_complete,
                psnr_future={v: r["psnr_future"] if r else None
                             for v, r in zip(VARIANTS, records)},
                gt_minus_hold=gt["psnr_future"] - hold["psnr_future"] if gt_complete else None,
                seed1_minus_hold=seed1["psnr_future"] - hold["psnr_future"] if seed1_complete else None)
            # Absolute per-group fidelity is retained alongside the response
            # delta, so destroying hold cannot hide behind a larger GT-hold.
            # This is source-video PSNR, not an unmeasured teacher baseline.
            result["fidelity"] = dict(reference="source_video_future_only",
                gt_psnr_future=gt["psnr_future"] if gt else None,
                hold_psnr_future=hold["psnr_future"] if hold else None,
                teacher_baseline_available=False)
            groups.append(result)
            horizon_groups.append(result)
        complete = all(g["complete"] for g in horizon_groups)
        gt_complete = all(g["gt_pair_complete"] for g in horizon_groups)
        seed1_complete = all(g["seed1_pair_complete"] for g in horizon_groups)
        # Never silently report a 1/2/3-group mean as the requested 4-group score.
        summary.append(dict(frames=frames, complete=complete, groups=4,
            gt_pairs_complete=gt_complete, seed1_pairs_complete=seed1_complete,
            mean_gt_minus_hold=sum(g["gt_minus_hold"] for g in horizon_groups)/4 if gt_complete else None,
            mean_seed1_minus_hold=sum(g["seed1_minus_hold"] for g in horizon_groups)/4 if seed1_complete else None))
    complete = all(h["complete"] for h in summary)
    gt_complete = all(h["gt_pairs_complete"] for h in summary)
    seed1_complete = all(h["seed1_pairs_complete"] for h in summary)
    return dict(groups=groups, by_horizon=summary, complete=complete,
        mean_gt_minus_hold=sum(h["mean_gt_minus_hold"] for h in summary)/len(HORIZONS) if gt_complete else None,
        mean_seed1_minus_hold=sum(h["mean_seed1_minus_hold"] for h in summary)/len(HORIZONS) if seed1_complete else None)


def _load_probe_inputs(backend, dataset, job: dict):
    """Load the exact group; accept filesystem aliases, not different clips."""
    row = job["row"]
    # Do NOT use __getitem__: its bad-row fallback could substitute another
    # episode under the fixed group's label, breaking the paired experiment.
    raw = dataset._load_row(job["group"] - 1)
    # Cached videos retain <DATA_ROOT>/... while the frozen index uses
    # <WORKSPACE_ROOT>/...; these resolve to the same actual file.
    if (Path(raw["cache"]).resolve() != Path(row["cache"]).resolve() or
            Path(raw["video"]).resolve() != Path(row["video"]).resolve()):
        raise ValueError("probe cache/video identity mismatch")
    if raw.get("traj_valid") is False or not backend.head_calib.is_good(row["video"]):
        raise ValueError("probe requires valid action and good calibration")
    maps = load_precomputed_maps(raw["cache"])
    if maps is None or not torch.isfinite(maps).all() or not maps.abs().any():
        raise ValueError("probe requires a finite nonzero precomputed spatial map")
    z = raw["video_latents"]
    if tuple(maps.shape) != (z.shape[-3], z.shape[-2] // 2, z.shape[-1] // 2, 6):
        raise ValueError("probe spatial map must match full video latent patch grid")
    return raw, maps


def _probe_sample(runner, dataset, job: dict, step_dir: Path) -> dict:
    from echo_rw.h3_dmd import crop_prefix
    from echo_rw.h3_flow import audio_latent_t

    backend, row = runner.backend, job["row"]
    raw, maps = _load_probe_inputs(backend, dataset, job)
    batch, maps = crop_prefix(raw, maps, job["frames"])
    if job["variant"] == "hold":
        # Hold AFTER selecting the full clip; no temporal interpolation.
        maps = control_map_variant(maps, "hold")
    device, dtype = backend.pipe.device, backend.torch_dtype
    generator = torch.Generator(device=device).manual_seed(job["seed"])
    noise = torch.randn((1, *batch["video_latents"].shape),
                        device=device, dtype=dtype, generator=generator)
    audio = torch.zeros(2, 32, audio_latent_t(job["frames"]), device=device, dtype=dtype)
    started = time.monotonic()
    with torch.no_grad():
        generated, _ = runner.generate(noise, audio, batch, maps, steps=8)
        if not torch.isfinite(generated).all():
            raise ValueError("nonfinite generated video latent")
        # VAE is loaded only AFTER the 8 DiT forwards, and released every wave.
        backend._ensure_vae()
        decoded = backend.pipe.video_vae.decode_video(generated, dtype=dtype)
        gen_frames = decoded_pils(backend, decoded, job["frames"])
    if len(gen_frames) != job["frames"]:
        raise ValueError(f"decoded {len(gen_frames)} frames; expected {job['frames']}")
    gt = matched_reference(row, raw, job["frames"], backend.height, backend.width)
    # MUST score before write_probe_visuals invokes any lossy video encoding.
    psnr = strict_future_psnr(gen_frames, gt, job["frames"], backend.height, backend.width)
    historical = load_probe_video(prefix_video_record(row, job["frames"]), job["frames"],
                                  backend.height, backend.width, window="contiguous")
    legacy_psnr = strict_future_psnr(gen_frames, historical, job["frames"], backend.height, backend.width)
    if not math.isfinite(psnr):
        raise ValueError("nonfinite future PSNR")
    result = {k: job[k] for k in ("job_id", "rank", "group", "frames", "variant", "seed", "slug")}
    result.update(task="i2v", psnr_future=psnr, caption=batch["caption"],
                  video=row["video"], episode=episode_key(row), elapsed_s=time.monotonic()-started,
                  legacy_psnr_future=legacy_psnr, reference_timeline="src_idx",
                  reference_version=REFERENCE_VERSION, cache_src_idx=source_indices(raw, job["frames"]))
    probe_dir = step_dir / job["slug"]
    probe_dir.mkdir(parents=True, exist_ok=True)
    # Persist numeric evidence before video/sheet I/O; visualization failures
    # do not discard a completed score or invalidate the paired summary.
    (probe_dir / "score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        write_probe_visuals(probe_dir, tensor_to_pils(gt), gen_frames, row,
            psnr, "i2v", fps=24, traj_variant=job["variant"], prompt=batch["caption"])
    except Exception as exc:
        result["visual_error"] = f"{type(exc).__name__}: {exc}"
        print(f"[dmd-probe] {job['slug']} visual failure: {result['visual_error']}", flush=True)
    print(f"[dmd-probe] {job['slug']} seed={job['seed']} psnr_future={psnr:.4f}", flush=True)
    return result


def _write_manifest(step_dir: Path, step: int, samples: list[dict], errors: list[dict], world: int,
                    *, sampler_metadata=None, run_contract=None, regression_steps=0,
                    require_each_group=False, exitstep_on_policy=False, sparse_paired=False):
    samples.sort(key=lambda s: s["job_id"])
    scores = summarize_scores(samples)
    quality = quality_observation(scores, step, regression_steps,
        require_each_group=require_each_group, exitstep_on_policy=exitstep_on_policy,
        training_stage=(run_contract or {}).get("stage"), sparse_paired=sparse_paired)
    if sparse_paired:
        start = quality["mean_d22_db"] if step == 0 else json.loads(
            (step_dir.parent / "step_000000" / "manifest.json").read_text())["quality_observation"]["mean_d22_db"]
        delta = None if start is None or quality["mean_d22_db"] is None else quality["mean_d22_db"] - start
        quality.update(arm_start_d22_db=start, delta_from_arm_start_db=delta,
                       advisory_drop_db=.5, advisory=delta is not None and delta < -.5)
        if quality["advisory"]:
            print(f"[paired-reg] ADVISORY step={step}: D243 dropped {delta:.6f} dB from arm start; regression only, no production approval", flush=True)
    legacy = summarize_scores([dict(s, psnr_future=s.get("legacy_psnr_future")) for s in samples])
    manifest = dict(step=step, sampler="FollowDistiller.generate", student_steps=8,
        cfg=1, null_forward=False, solver="Euler", video_shift=12, audio_shift=3,
        horizons=list(HORIZONS), variants=list(VARIANTS), frames="full_clip_243",
        metric="future_psnr (exclude frame 0; computed before video encoding)",
        probe_index=str(PROBE_INDEX), selection_seed=SELECTION_SEED,
        selection_rule=SELECTION_RULE, world_size=world, expected_samples=4 * len(VARIANTS) * len(HORIZONS),
        samples=samples, scores=scores, legacy_scores=legacy, errors=errors, quality_observation=quality,
        reference_timeline="src_idx", reference_version=REFERENCE_VERSION,
        alignment_version=ALIGNMENT_VERSION,
        legacy_reference_timeline="contiguous_full_clip_243", legacy_status="observation_only_not_gate",
        gate_threshold_db=.5, gate_metric="time_matched_four_group_GT_minus_hold_243")
    manifest["run_contract"] = run_contract
    if sampler_metadata is not None:
        manifest.update(sampler_metadata)
    (step_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # Numeric output is mandatory; overview/JPG output remains best-effort.
    (step_dir.parent / "latest_step.txt").write_text(str(step), encoding="utf-8")
    try:
        _write_probe_overview(step_dir, samples)
    except Exception as exc:
        print(f"[dmd-probe] step={step} overview visual failure: {type(exc).__name__}: {exc}", flush=True)
    print(f"[dmd-probe] step={step} scores={json.dumps(scores['by_horizon'])} errors={len(errors)}", flush=True)
    print(f"[dmd-probe] step={step} group_fidelity={json.dumps(scores['groups'])}", flush=True)
    status = "OBSERVE" if quality["mode"] == "observe" else "STRICT"
    mean_text = "missing" if quality["mean_d22_db"] is None else f"{quality['mean_d22_db']:.6f}"
    print(f"[dmd-probe] {status} phase={quality['phase']} step={step} D243_mean={mean_text} dB "
          f"D243_groups={json.dumps(quality['group_d22_db'])} threshold=0.5 dB hard_gate={quality['hard_gate']}", flush=True)
    return scores


def _write_probe_overview(step_dir: Path, samples: list[dict]):
    from PIL import Image

    tiles = []
    for sample in samples:
        folder = step_dir / sample["slug"]
        names = ("gt_t0", "gt_mid", "gt_last", "gen_mid", "gen_last")
        if not all((folder / f"{name}.jpg").is_file() for name in names):
            continue
        ims = []
        for name in names:
            with Image.open(folder / f"{name}.jpg") as im:
                ims.append(im.copy())
        tiles.append(dict(slug=sample["slug"], caption=sample["caption"],
            task="i2v", psnr=sample["psnr_future"],
            **dict(zip(("first", "gt_mid", "gt_last", "gen_mid", "gen_last"), ims))))
    overview = write_overview(step_dir, tiles)
    for tile in tiles:
        for key in ("first", "gt_mid", "gt_last", "gen_mid", "gen_last"):
            tile[key].close()
    shutil.copy2(overview, step_dir.parent / "latest_overview.jpg")


def dump_dmd_probes(runner, out: Path, step: int, rank: int = 0, world: int = 1,
                    *, regression_steps: int = 0) -> None:
    """All ranks enter; 12 full-clip jobs are sharded, only small scores gathered.

    Sample/setup failures are collected BEFORE the collective. Rank 0 writes
    the manifest and broadcasts fatal setup/output/zero-score failures to all
    ranks; only individual sample/visual failures may continue training.
    No VAE/text/teacher reload on idle ranks, no training RNG/state drift.
    """
    from echo_rw.h3_cache import H3CacheDataset

    backend = runner.backend
    step_dir = Path(out) / "probes" / f"step_{step:06d}"
    samples, errors, setup_failed = [], [], False
    roles = [layer.role for layer in runner.layers]
    was_training = backend.dit.training
    spatial = getattr(backend.dit, "_echo_spatial", None)
    alignment = runner.alignment_state() if callable(getattr(runner, "alignment_state", None)) else None
    endpoint_time = getattr(runner, "endpoint_time", None)
    endpoint_role = endpoint_time.role if endpoint_time is not None else None
    endpoint_context = endpoint_time.context if endpoint_time is not None else None
    try:
        step_dir.mkdir(parents=True, exist_ok=True)
        rows = load_dmd_probe_rows()
        jobs = [j for j in probe_jobs(rows, world) if j["rank"] == rank]
        if jobs:
            dataset = H3CacheDataset(PROBE_INDEX, text_dir=backend.spec.get("text_sidecar_dir"))
            backend.dit.eval()
            # Save only this rank's CUDA RNG, never enumerate/access other GPUs.
            devices = [torch.device(backend.pipe.device).index] if str(backend.pipe.device).startswith("cuda") else []
            with torch.random.fork_rng(devices=devices):
                for job in jobs:
                    try:
                        samples.append(_probe_sample(runner, dataset, job, step_dir))
                    except Exception as exc:
                        error = dict(rank=rank, slug=job["slug"], error=f"{type(exc).__name__}: {exc}")
                        errors.append(error)
                        print(f"[dmd-probe] failure {error}; continuing this wave", flush=True)
                    finally:
                        backend.dit._echo_spatial = None
    except Exception as exc:
        setup_failed = True
        errors.append(dict(rank=rank, scope="setup", error=f"{type(exc).__name__}: {exc}"))
        print(f"[dmd-probe] rank{rank} setup failure: {exc}; stopping after collective", flush=True)
    finally:
        backend.pipe.video_vae = None
        backend.dit._echo_spatial = spatial
        backend.dit.train(was_training)
        for layer, role in zip(runner.layers, roles):
            layer.role = role
        if endpoint_time is not None:
            endpoint_time.role, endpoint_time.context = endpoint_role, endpoint_context
        if alignment is not None:
            runner.restore_alignment_state(alignment)
        gc.collect()
        if str(backend.pipe.device).startswith("cuda"):
            torch.cuda.empty_cache()
    local = dict(samples=samples, errors=errors, setup_failed=setup_failed)
    gathered = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(local, gathered, dst=0)
    else:
        gathered = [local]
    outcome = [None]
    if rank == 0:
        try:
            samples = [s for part in gathered for s in part["samples"]]
            errors = [e for part in gathered for e in part["errors"]]
            quality_kwargs = dict(regression_steps=regression_steps,
                require_each_group=getattr(runner, "fake_exit_banks", 1) == 8 or getattr(runner, "sparse_paired", False),
                exitstep_on_policy=getattr(runner, "exitstep_on_policy", False),
                sparse_paired=getattr(runner, "sparse_paired", False))
            if getattr(runner, "traj_consistency", False):
                from echo_rw.h3_dmd import TRAJCONS_EMA_DECAY, TRAJCONS_LOSS
                scores = _write_manifest(step_dir, step, samples, errors, world,
                    **quality_kwargs,
                    run_contract=getattr(runner, "run_contract", None),
                    sampler_metadata=dict(solver="endpoint_conditioned_interval", sample_weights="ema",
                                          ema_decay=TRAJCONS_EMA_DECAY, regression_objective="traj_consistency",
                                          trajcons_loss=TRAJCONS_LOSS))
            elif getattr(runner, "entity_pair", False):
                from echo_rw.h3_entity_pair import READER_NAME
                scores = _write_manifest(step_dir, step, samples, errors, world,
                    **quality_kwargs,
                    run_contract=getattr(runner, "run_contract", None),
                    sampler_metadata=dict(sample_weights="raw", regression_objective="entity_pair",
                                          entity_reader=READER_NAME, entity_reader_calibrated=False))
            else:
                scores = _write_manifest(step_dir, step, samples, errors, world,
                                         **quality_kwargs,
                                         run_contract=getattr(runner, "run_contract", None))
            if any(part["setup_failed"] for part in gathered):
                raise RuntimeError(f"probe setup failed: {errors}")
            if not any(s.get("psnr_future") is not None and math.isfinite(s["psnr_future"]) for s in samples):
                raise RuntimeError("probe wave has zero successful scored samples")
            # Use the same fatal-outcome broadcast as wave/output failures:
            # every rank must receive the gate decision BEFORE any barrier.
            check_regression_probe(scores, step, **quality_kwargs)
            if step == 500 and regression_steps >= 500 and any(
                    not e.get("slug", "").endswith("_gt_seed1") for e in errors):
                raise RuntimeError("step-500 gate has a primary probe error")
        except Exception as exc:
            outcome[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        # Rank 0 manifest errors must also stop idle/healthy ranks, not strand
        # them at the next training barrier. Collective errors propagate as-is.
        dist.broadcast_object_list(outcome, src=0)
    if outcome[0] is not None:
        raise RuntimeError(f"DMD probe step={step} failed: {outcome[0]}")


def run_dmd_probe_safely(*args, **kwargs) -> None:
    """Restore state in dump_dmd_probes, but never swallow fatal wave errors."""
    try:
        dump_dmd_probes(*args, **kwargs)
    except Exception as exc:
        print(f"[dmd-probe] fatal wave/output/collective failure: {type(exc).__name__}: {exc}; stopping training", flush=True)
        raise
