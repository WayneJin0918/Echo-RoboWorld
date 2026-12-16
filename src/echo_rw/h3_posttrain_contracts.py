"""CPU-checkable, versioned post-training contracts (no model loading)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
import subprocess

import numpy as np
import torch

REFERENCE_VERSION = "src_idx_future_psnr_v2"
ALIGNMENT_VERSION = "fp32_stats_reset_v2"
RGB_FORMAT_VERSION = "h3_vae_rgb01_uint8_v2"
RNG_CONTRACT = "rank_start_reseed_v1_not_exact_resume"
CFG_RESIDUAL_PARAMETERIZATION = "gain_gated_student_lora_v1"
EXITSTEP_REGRESSION_ACCEPTANCE = "exitstep_row_rms_v1"


def is_exitstep_on_policy(args):
    """Include banks1 control, but never cfg_residual/legacy regression."""
    return (args.stage == "both" and args.regression_objective == "on_policy"
            and args.teacher_cfg == 4 and args.student_steps == 8
            and args.dmd_readout == "x0" and args.fake_rank > 0 and args.fake_blocks > 0
            and args.action_delta_weight == 0)


def validate_rgb01(rgb):
    if not rgb.numel() or not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("VAE/reader RGB requires finite [0,1]")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_header(path):
    """Read only the generated adapter's safetensors header, never tensors."""
    with Path(path).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 16 * 1024 * 1024:
            raise ValueError("invalid adapter header")
        header = json.loads(stream.read(size))
    return {key: dict(dtype=value["dtype"], shape=value["shape"])
            for key, value in header.items() if key != "__metadata__"}


def source_indices(raw, frames):
    indices = torch.as_tensor(raw.get("eef_v2", {}).get("src_idx", []))
    if (indices.ndim != 1 or len(indices) < frames or indices.dtype == torch.bool
            or indices.is_floating_point() or indices.is_complex()):
        raise ValueError("reference requires integer eef_v2.src_idx covering the exact horizon")
    indices = indices[:frames].cpu()
    if (indices < 0).any() or (indices[1:] < indices[:-1]).any():
        raise ValueError("src_idx must be nonnegative monotonic source-frame indices")
    return indices.tolist()


def resolved_episode_key(video):
    stem = Path(video).stem
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0] == "agibot":
        return "_".join(parts[:3])
    # Galaxea/RoboCOIN task names contain underscores; remove ONLY the final
    # six-digit chunk source offset, not the task/episode identifier.
    if len(parts) > 1 and len(parts[-1]) == 6 and parts[-1].isdigit():
        return stem.rsplit("_", 1)[0]
    return stem


def read_source_rgb(path, indices, width, height):
    """Exact source frames, [T,3,H,W] float [0,1]; repeat indices are retained."""
    unique, inverse = np.unique(indices, return_inverse=True)
    if len(unique) == 0 or unique.min() < 0 or not np.issubdtype(unique.dtype, np.integer):
        raise ValueError("RGB source indices must be nonempty nonnegative integers")
    select = "+".join(f"eq(n\\,{int(i)})" for i in unique)
    data = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
         "-vf", f"select={select},scale={width}:{height}", "-vsync", "0",
         "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True, timeout=45).stdout
    image = np.frombuffer(data, dtype=np.uint8).reshape(-1, height, width, 3)
    if len(image) != len(unique):
        raise ValueError(f"RGB reference missing source frames: {len(image)} != {len(unique)}")
    return torch.from_numpy(image[inverse].copy()).permute(0, 3, 1, 2).float() / 255


def matched_reference(row, raw, frames, height, width):
    # PSNR's reference tensor uses [-1,1]; decoder/reader use [0,1].
    return read_source_rgb(row["video"], source_indices(raw, frames), width, height) * 2 - 1


def strict_future_psnr(generated, reference, frames, height, width):
    from echo_rw.probes import future_psnr
    if len(generated) != frames or any(im.size != (width, height) for im in generated):
        raise ValueError("decoded frame count/grid does not match requested horizon/grid")
    if tuple(reference.shape) != (frames, 3, height, width):
        raise ValueError("reference shape does not match exact frames/grid")
    if not torch.isfinite(reference).all():
        raise ValueError("nonfinite reference video")
    if reference.min() < -1 or reference.max() > 1:
        raise ValueError("PSNR reference requires [-1,1] RGB")
    value = future_psnr(generated, reference)
    if not math.isfinite(value):
        raise ValueError("nonfinite future PSNR")
    return value


def decoded_pils(backend, decoded, frames):
    # Must happen BEFORE uint8/PIL conversion: NaN casting is irreversible.
    if not torch.isfinite(decoded).all():
        raise ValueError("nonfinite decoded video before PIL conversion")
    generated = backend._frames_to_pils(decoded)
    if len(generated) != frames or any(im.size != (backend.width, backend.height) for im in generated):
        raise ValueError("decoded frame count/grid does not match requested horizon/grid")
    return generated


def rgb01_to_uint8(decoded):
    validate_rgb01(decoded)
    return (decoded * 255).round().to(torch.uint8)


def validate_teacher_rgb(rgb, format_version=None):
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("teacher RGB requires uint8 [T,H,W,3]")
    # Unknown/old formats fail closed, including legacy 128..255 contamination.
    if format_version != RGB_FORMAT_VERSION:
        raise ValueError("teacher RGB format_version missing/obsolete (legacy RGB contamination)")
    return rgb


RESUME_FIELDS = (
    "stage", "regression_steps", "regression_objective", "horizons", "student_steps",
    "mix_steps", "lora_rank", "fake_rank", "fake_exit_banks", "lora_blocks", "fake_blocks", "lora_targets",
    "teacher_cfg", "teacher_substeps", "trajcons_substeps", "action_delta_weight", "dmd_readout",
    "lr", "regression_lr", "fake_lr", "fake_updates", "fake_warmup", "anchor_weight", "warmup",
)


def run_contract(args, probe_index, world):
    from echo_rw.h3_sparse_paired import OBJECTIVE, paired_contract
    return dict(contract_version=2, teacher=str(Path(args.teacher).resolve()) if hasattr(args, "teacher") else None,
        index_sha256=file_sha256(args.index), index=str(Path(args.index).resolve()),
        probe_index_sha256=file_sha256(probe_index), reference_timeline="src_idx",
        reference_version=REFERENCE_VERSION, alignment_version=ALIGNMENT_VERSION,
        rng_contract=RNG_CONTRACT, world_size=world, probe_episode_policy="exclude_all_chunks_v2",
        **{key: getattr(args, key) for key in RESUME_FIELDS},
        **({"cfg_residual_parameterization": CFG_RESIDUAL_PARAMETERIZATION}
           if args.regression_objective == "cfg_residual" else {}),
        **({"exitstep_regression_acceptance": EXITSTEP_REGRESSION_ACCEPTANCE}
           if is_exitstep_on_policy(args) else {}),
        **({"sparse_paired_regression": paired_contract(args)} if args.regression_objective == OBJECTIVE else {}),
        **({"bounded_diag": True, "diagnostic_scope": "single_gpu_3_to_100_not_quality"}
           if getattr(args, "bounded_diag", False) else {}),
        **({"student_attention": dict(backend="vsa_triton", tile_size=args.vsa_tile_size,
                sparsity=args.vsa_sparsity, fastvideo_root=str(Path(args.vsa_fastvideo_root).resolve()),
                source_blob="22d0b13e57f885b3bcadafbc6a03a33ec90df50f",
                selector="detached_block_mean_qk_topk", teacher="dense", fake="dense")}
           if getattr(args, "student_attn", "dense") == "vsa_triton" else {}))


def validate_resume_checkpoint(path, contract, teacher):
    """Manifest/gate/artifact checks only, BEFORE CUDA or adapter/optimizer loading.

    Old/missing fields are never defaulted. This is a deterministic re-seeded
    continuation, NOT a claim of bitwise/per-rank RNG restoration.
    """
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("teacher") != str(teacher) or manifest.get("run_contract") != contract:
        raise ValueError("resume configuration/content/version mismatch or missing run_contract")
    step = manifest.get("step")
    if type(step) is not int or step < 500:
        raise ValueError("resume requires this checkpoint's passed step-500 gate")
    layout = manifest.get("layer_paths")
    if not isinstance(layout, list) or not layout or len(set(layout)) != len(layout):
        raise ValueError("resume missing/invalid adapter layout")
    artifacts = manifest.get("artifact_sha256")
    required = {"student_lora.safetensors", "optimizer.pt"}
    if contract["stage"] != "regression":
        required.add("fake_lora.safetensors")
    if not isinstance(artifacts, dict) or set(artifacts) != required:
        raise ValueError("resume missing checkpoint artifact identity")
    for name, digest in artifacts.items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"resume checkpoint artifact identity mismatch: {name}")
    saved_layout = manifest.get("adapter_layout")
    if not isinstance(saved_layout, dict):
        raise ValueError("resume missing adapter layout headers")
    for role in ("student", "fake"):
        name = f"{role}_lora.safetensors"
        if name not in required:
            continue
        header = adapter_header(path / name)
        if not header or saved_layout.get(role) != header:
            raise ValueError("resume adapter layout header mismatch")
        banks = [role] if role == "student" or contract["fake_exit_banks"] == 1 else [f"fake_exit_{i}" for i in range(8)]
        expected_keys = {f"layers.{i}.{ab}.{bank}" for i, layer_path in enumerate(layout)
            for ab in ("a", "b") for bank in banks
            if role == "student" or int(re.search(r"blocks\.(\d+)\.", layer_path)[1]) < contract["fake_blocks"]}
        if set(header) != expected_keys:
            raise ValueError("resume adapter bank keys/count/layout mismatch")
        for key, spec in header.items():
            match = re.fullmatch(r"layers\.(\d+)\.([ab])\.(?:" + "|".join(banks) + ")", key)
            if not match or int(match[1]) >= len(layout) or len(spec["shape"]) != 2:
                raise ValueError("resume invalid adapter layout key/shape")
            rank = contract["lora_rank" if role == "student" else "fake_rank"]
            if spec["shape"][0 if match[2] == "a" else 1] != rank:
                raise ValueError("resume adapter rank/layout mismatch")
    gate = manifest.get("step500_gate", {})
    if (gate.get("passed") is not True or gate.get("step") != 500
            or gate.get("reference_version") != REFERENCE_VERSION
            or gate.get("run_contract") != contract):
        raise ValueError("resume missing/failed step-500 gate evidence")
    evidence_path = Path(gate.get("manifest", ""))
    if file_sha256(evidence_path) != gate.get("manifest_sha256"):
        raise ValueError("resume step-500 gate evidence identity mismatch")
    evidence = json.loads(evidence_path.read_text())
    if (evidence.get("step") != 500 or evidence.get("reference_timeline") != "src_idx"
            or evidence.get("reference_version") != REFERENCE_VERSION
            or evidence.get("run_contract") != contract
            or evidence.get("alignment_version") != ALIGNMENT_VERSION
            or evidence.get("cfg") != 1 or evidence.get("null_forward") is not False
            or evidence.get("student_steps") != 8 or evidence.get("horizons") != [243]
            or not isinstance(evidence.get("errors"), list)
            or any(not e.get("slug", "").endswith("_gt_seed1") for e in evidence.get("errors", []))):
        raise ValueError("resume invalid step-500 gate evidence protocol")
    from echo_rw.h3_dmd_probes import (check_regression_probe, summarize_scores,
        load_dmd_probe_rows, probe_jobs, episode_key)
    expected = {(j["group"], j["frames"], j["variant"]): j for j in probe_jobs(load_dmd_probe_rows())}
    for sample in evidence["samples"]:
        job = expected.get((sample.get("group"), sample.get("frames"), sample.get("variant")))
        if (job is None or sample.get("seed") != job["seed"]
                or sample.get("episode") != episode_key(job["row"])
                or sample.get("video") != job["row"]["video"]
                or sample.get("reference_version") != REFERENCE_VERSION
                or sample.get("reference_timeline") != "src_idx"):
            raise ValueError("resume step-500 sample identity/time contract mismatch")
        indices = sample.get("cache_src_idx")
        if not isinstance(indices, list) or len(indices) != job["frames"] or any(type(i) is not int for i in indices):
            raise ValueError("resume step-500 sample missing source-frame indices")
        source_indices(dict(eef_v2=dict(src_idx=indices)), job["frames"])
    check_regression_probe(summarize_scores(evidence["samples"]), 500, 500,
                           require_each_group=contract["fake_exit_banks"] == 8)
    # The step500 adapter itself must still be the artifact which passed.
    gate_checkpoint = evidence_path.parents[2] / "step_000500"
    if file_sha256(gate_checkpoint / "student_lora.safetensors") != gate.get("student_sha256"):
        raise ValueError("resume gate checkpoint identity mismatch")
    if step == 500 and artifacts["student_lora.safetensors"] != gate["student_sha256"]:
        raise ValueError("resume step500 student does not match passed evidence")
    return manifest
