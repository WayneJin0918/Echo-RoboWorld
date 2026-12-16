# Training Guide

Echo-RoboWorld adapts the **MiniMax H3 (Ref2VA / FL2VA)** video world model to robot head-camera views while conditioning on calibrated bimanual end-effector (EEF) trajectories and decoupled static scene captions (`PE-v3`).

## Key Design Choices

| Component | Default (`configs/train_base_v0_velocity.yaml`) | Notes |
| :--- | :--- | :--- |
| Backbone | MiniMax H3 (`Ref2VA`, frozen DiT) | Preserves 3D video VAE, VLM text encoder, and pretrained video prior |
| LoRA adapters | Rank `16`, alpha `16`, first `16` DiT blocks | Targets `to_qkv,to_out,linear_1,linear_2`; LR `5e-6` |
| Action interface | `eef_spatial` (`eef_spatial_diff: hold`) | 6-channel spatial heatmap (`heat, depth, grip` × 2 arms), zero-init residual (`m_t - m_0`) |
| Action branch | `alpha_0 = 0.1`, residual gain `g = 12.0`, LR `2e-4` | Zero-initialized projection preserves pretrained behavior at step 0 |
| Objective | Shifted rectified flow (`shift = 12.0`, velocity) | EEF-region loss weight `8.0`, action dropout `0.2`, guidance-fit scale `3.0` |
| Canvas | `480 × 832` · `243` frames · `24 fps` | Audio conditioning and audio loss disabled (`audio_loss_weight: 0.0`) |

## 1. Configure Paths

Copy `configs/train_base_v0_velocity.yaml` and replace all `<...>` placeholders:

- `backend_h3.root`: path to local `MiniMax-H3/Ref2VA` (or `FL2VA`)
- `backend_h3.diffsynth_root`: path to tested `DiffSynth-Studio` checkout
- `backend_h3.cache_dir` & `backend_h3.cache_index`: precomputed video latent & first-frame cache directory + JSONL index
- `backend_h3.text_sidecar_dir` & `backend_h3.prompt_index`: `PE-v3` static scene caption sidecars
- `recipe.head_calib_index`: verified camera intrinsics/extrinsics index for projecting 3D EEF trajectories
- `data.robot.index`: training window JSONL index
- `train.out_dir`: output directory for checkpoints and logs

## 2. Launch Multi-GPU Training

`echo-train` wraps `echo_rw.train_h3:main` via Hugging Face `accelerate`:

```bash
accelerate launch --num_processes 8 -m echo_rw.train_h3 \
  --config configs/train_base_v0_velocity.yaml
```

Or for single-node quick verification:

```bash
echo-train --config configs/train_base_v0_velocity.yaml
```

Checkpoints are written every `train.ckpt_every` steps under `train.out_dir` (`lora_adapter.safetensors`, `action_embedder.safetensors`, and `ckpt.json`).

## 3. Merge LoRA into Standalone Inference Checkpoint

After training, merge the early-block LoRA weights into the base DiT so the resulting checkpoint can be loaded directly by `echo-infer`:

```bash
echo-merge-lora \
  --config configs/train_base_v0_velocity.yaml \
  --ckpt /path/to/out_dir/step_005061 \
  --out /path/to/out_dir/step_005061_merged
```

The merged directory contains `diffusion_pytorch_model.safetensors` (or sharded safetensors), `action_embedder.safetensors`, and `ckpt.json` with `full_dit: true`, `lora_merged: true`, and `action_embedder: true`.

## 4. Counterfactual Action-Following Probes

During training (`eval.traj_variants`), Echo-RoboWorld supports matched-seed counterfactual interventions from the exact same initial frame, caption, and noise:

- `gt`: recorded bimanual EEF trajectory
- `hold`: stationary initial EEF pose (arm should remain still)
- `reverse`: time-reversed EEF trajectory
- `null`: zeroed action branch (fallback to pure I2V)

## Related Modules

- `src/echo_rw/train_h3.py` — main distributed training loop and probe scheduler
- `src/echo_rw/backends/h3_train.py` — MiniMax H3 Ref2VA/FL2VA training backend
- `src/echo_rw/h3_eef_spatial.py` — calibrated 6-channel spatial EEF projection and residual injection
- `src/echo_rw/h3_flow.py` — shifted rectified-flow schedule and EEF-weighted velocity loss
- `src/echo_rw/merge_lora_ckpt.py` — LoRA-to-full-DiT checkpoint merger
