"""Dense↔sparse native8 regression course; CPU-checkable internal lineage.

This is not exitstep→DMD. Only student adapters are initialized between arms;
optimizer/RNG start fresh, and observation never certifies production quality.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from echo_rw.h3_posttrain_contracts import adapter_header, file_sha256

OBJECTIVE = "dense_sparse_paired"
ARMS = (("s000", 0.0), ("s025", 0.25), ("s050", 0.5), ("s080", 0.8))
MIN_STEPS, MAX_STEPS = 500, 2000
PARENT_PREFIX = "sft_h3_32gpu_sparse_paired_reg_20261109_"


def paired_contract(args):
    return dict(version=1, course="dense_sparse_paired_regression_only",
        arm_steps=args.steps, deployment_grid="native8", student_steps=8,
        teacher_cfg=4, cfg_distill=False, spatial="eef_spatial", null="gain0_same_maps",
        video_shift=12, audio_shift=3, horizons=[22, 56],
        pairing="identical_batch_noise_maps_video_audio_state_time_alignment_snapshot",
        state="stopgrad_sparse_student_native8_prefix", target="dense_teacher_CFG4_video_velocity",
        prediction="vsa_triton_student_video_velocity", loss="fp32_normalized_huber",
        audio="shared_student_prefix_context_not_separate_audio_loss",
        nfe="same_native8_grid_no_teacher_substeps_CFG4_uses_cond_and_gain0_queries",
        teacher_attention="dense", fake_attention="dense", fake_training=False, dmd=False,
        optimizer="fresh_AdamW_per_arm_student_only", quality="observe_not_production_approval",
        zero_sparsity="Triton_all_tiles_no_speedup_claim")


def validate_lineage_path(args, root):
    """Structural checks even in dry-run, where future checkpoints don't exist."""
    out = Path(args.out).resolve()
    parent = out.parent
    if (parent.parent != (Path(root) / "outputs").resolve()
            or not parent.name.startswith(PARENT_PREFIX)):
        raise ValueError("paired course needs a dedicated fresh direct outputs parent")
    position = next((i for i, (name, sparse) in enumerate(ARMS)
                     if out.name == name and args.vsa_sparsity == sparse), None)
    if position is None:
        raise ValueError("paired arm must match ordered s000/0 → s025/.25 → s050/.5 → s080/.8")
    init = getattr(args, "paired_init_from", None)
    expected = None if position == 0 else parent / ARMS[position - 1][0] / f"step_{args.steps:06d}"
    if (init is None) != (expected is None) or (init and Path(init).resolve() != expected):
        raise ValueError("paired init only accepts same-parent previous arm FINAL checkpoint; first arm is fresh")
    return expected


def validate_init_checkpoint(args, contract, root, teacher):
    """Before CUDA: verify course, final step, content hashes and adapter header.

    Observe-only checkpoints intentionally cannot satisfy strict DMD resume.
    Only sparsity may differ between the previous/current run contracts.
    """
    path = validate_lineage_path(args, root)
    if path is None:
        return None
    manifest = json.loads((path / "manifest.json").read_text())
    previous = copy.deepcopy(manifest.get("run_contract"))
    expected = copy.deepcopy(contract)
    position = [name for name, _ in ARMS].index(Path(args.out).name)
    expected["student_attention"]["sparsity"] = ARMS[position - 1][1]
    if (previous != expected or manifest.get("teacher") != str(teacher)
            or manifest.get("step") != args.steps or manifest.get("steps") != args.steps
            or manifest.get("out") != str(path.parent)
            or manifest.get("stage") != "regression" or manifest.get("regression_objective") != OBJECTIVE):
        raise ValueError("paired previous FINAL checkpoint course/configuration mismatch")
    artifacts = manifest.get("artifact_sha256", {})
    if set(artifacts) != {"student_lora.safetensors", "optimizer.pt"}:
        raise ValueError("paired init requires student-only artifacts, never fake/teacher weights")
    for name, digest in artifacts.items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"paired init artifact identity mismatch: {name}")
    if adapter_header(path / "student_lora.safetensors") != manifest.get("adapter_layout", {}).get("student"):
        raise ValueError("paired init adapter header mismatch")
    evidence = json.loads((path.parent / "probes" / f"step_{args.steps:06d}" / "manifest.json").read_text())
    observation = evidence.get("quality_observation", {})
    if (evidence.get("run_contract") != previous or evidence.get("step") != args.steps
            or observation.get("mode") != "observe" or observation.get("production_approved") is not False
            or not observation.get("d22_complete")):
        raise ValueError("paired init requires complete final D22 observation, not production approval")
    return dict(path=str(path), student_sha256=artifacts["student_lora.safetensors"],
        previous_sparsity=ARMS[position - 1][1], optimizer_loaded=False, rng_loaded=False,
        production_approved=False, manifest=manifest)
