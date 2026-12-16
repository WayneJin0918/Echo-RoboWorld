# Acceleration, Distillation & H-Pack Auditing

Scaling a 40-step frontier video model (MiniMax H3) to synthesize **~1,000,000 audited robotic windows** requires reducing both per-window compute and export cost while preserving spatial EEF responsiveness and strict data provenance.

Echo-RoboWorld's acceleration & data-platform stack consists of four modular components:

## 1. Video Sparse Attention (VSA) Post-Training

- **Modules**: `src/echo_rw/h3_vsa_adapter.py`, `src/echo_rw/h3_vsa_triton_student.py`, `src/echo_rw/h3_sparse_paired.py`
- **Config**: `configs/accel_vsa_fewstep.json`
- Replaces dense self-attention in the student DiT with block-sparse Triton Video Sparse Attention (`tile_size = 64`), keeping all initial-frame conditioning tokens dense (`reference_policy: all_conditioning_dense_initial_patch`).
- Supports progressive sparsity schedules (`[0.0, 0.25, 0.5, 0.8]`) while keeping teacher weights strictly read-only.
- On Hopper/Blackwell GPUs where Triton MMA v3 compatibility is required, set `DISABLE_MMA_V3=1`.

## 2. Few-Step Distillation (40 → 8 Steps)

- **Modules**: `src/echo_rw/h3_dmd.py` (CLI: `echo-distill`), `src/echo_rw/h3_ptd.py`, `src/echo_rw/h3_ptd_polish.py`, `src/echo_rw/h3_posttrain_contracts.py`
- Compresses the 40-step teacher ODE into an **8-step** student sampler using paired dense-velocity / DMD / PTD distillation targets while keeping the teacher's `eef_spatial` residual path intact.
- Before promoting a student checkpoint for batch generation, matched counterfactual interventions (`src/echo_rw/h3_dmd_probes.py`) verify action response against the teacher under fixed frame, prompt, and noise.

Example launch (`echo-distill` / `echo_rw.h3_dmd`):

```bash
torchrun --nproc_per_node 8 -m echo_rw.h3_dmd --help
```

## 3. Fast Approximate Video Decoder (TAEH3)

- **Module**: `src/echo_rw/h3_taeh3.py`
- During high-throughput batch export, the full 3D video VAE still encodes the initial head-camera frame (`v_0`), while an optional lightweight approximate decoder (`TAEH3`) reduces latent-to-RGB decode overhead during large-scale generation.

## 4. Audited H-Pack Data Platform (`G0` / `G1` Gates)

- **Modules**: `src/echo_rw/wam_hpack.py`, `src/echo_rw/wam_postgen.py`, `src/echo_rw/robotwin_windows.py`
- Every accepted rollout is packaged into an **H-pack** containing:
  - Generated head-camera RGB video
  - Initial frame (`v_0`), original commanded bimanual EEF actions, and available spatial maps
  - Source episode provenance (`parent_id`) for parent-disjoint train/holdout splitting
- **Audit gates**:
  - **G0 (Completeness & Provenance)**: verifies decodable video, file integrity, and source lineage.
  - **G1 (Trajectory & Video–Action Consistency)**: verifies valid EEF masks and temporal alignment.
  - **G2 (Verified Execution / Success)**: intentionally decoupled—H-packs always leave `task_success = unknown` so downstream learners never train on fabricated success labels.
