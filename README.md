<div align="center">

<h1>Echo-RoboWorld</h1>

<p>
  <strong>English</strong> &nbsp;&middot;&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;&middot;&nbsp;
  <a href="https://waynejin0918.github.io/echo-roboworld-page/">Project Page</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/releases/latest">Releases</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/discussions">Discussions</a>
</p>

<p><strong>Action-Conditioned Video World Model as a Generalist Robotic Data Platform</strong></p>

<p>
  Weiyang Jin<sup>1</sup>, Haoyu Wu<sup>1</sup>, Songchun Zhang<sup>2</sup>, Jun-hao Zhuang<sup>3</sup>,
  Yaowei Li<sup>3</sup>, Zihan Su<sup>3</sup>, Yuming Li<sup>1</sup>, Haoran Li<sup>3</sup>,<br/>
  Xinyu Lian<sup>1</sup>, Xiaoxiao Ma<sup>4</sup>, Sihan Xu<sup>5</sup>, Shuai Liu<sup>6</sup>,
  Haoyang Huang<sup>3</sup>, Zeyue Xue<sup>3,*</sup>, Nan Duan<sup>3</sup>, Xihui Liu<sup>1</sup>
</p>

<p>
  <sup>1</sup> HKU &nbsp;&middot;&nbsp;
  <sup>2</sup> HKUST &nbsp;&middot;&nbsp;
  <sup>3</sup> Joy Future Academy, JD &nbsp;&middot;&nbsp;
  <sup>4</sup> USTC &nbsp;&middot;&nbsp;
  <sup>5</sup> UMich &nbsp;&middot;&nbsp;
  <sup>6</sup> NTU &nbsp;&middot;&nbsp;
  <sup>*</sup> Project Leader
</p>

<p>
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/releases/latest"><img src="https://img.shields.io/github/v/release/WayneJin0918/Echo-RoboWorld?style=for-the-badge&color=da291c" alt="Release"></a>
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/stargazers"><img src="https://img.shields.io/github/stars/WayneJin0918/Echo-RoboWorld?style=for-the-badge&color=0f172a" alt="GitHub Stars"></a>
  <a href="https://arxiv.org/abs/2612.18985"><img src="https://img.shields.io/badge/arXiv-2612.18985-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.18985"><img src="https://img.shields.io/badge/HF-Daily%20Paper-ff9d00?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Daily Paper"></a>
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Base"><img src="https://img.shields.io/badge/HuggingFace-Model%20Weights-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="Model Weights"></a>
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Fast-LoRA"><img src="https://img.shields.io/badge/LoRA-92MB%20Fast%20Adapter-ff9d00?style=for-the-badge&logo=huggingface&logoColor=black" alt="Fast LoRA"></a>
  <a href="https://modelscope.cn/models/SOTAowner/Echo-RoboWorld-Fast-LoRA"><img src="https://img.shields.io/badge/ModelScope-92MB%20LoRA-624aff?style=for-the-badge" alt="ModelScope LoRA"></a>
  <a href="https://huggingface.co/datasets/Wayne-King/ERWBench"><img src="https://img.shields.io/badge/Benchmark-ERWBench-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="ERWBench"></a>
</p>

<p>
  <a href="#news">News</a> &nbsp;&bull;&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#overview">Overview</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#training--acceleration">Training &amp; Acceleration</a> &nbsp;&bull;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<img src="assets/gallery.webp" alt="Echo-RoboWorld qualitative open-loop rollout gallery across AgiBot, Galaxea, RoboCOIN, and human egocentric tasks" width="960">

</div>

---

**Echo-RoboWorld** turns an action-conditioned video world model (**MiniMax H3 / Ref2VA**) into a generalist robotic data platform: **initial head-camera frame + static scene caption + synchronized bimanual end-effector (EEF) trajectory → high-frequency head-camera rollout**. Accepted rollouts are accelerated via **VSA + few-step distillation + TAEH3** and audited into reusable **H-packs** that preserve original commanded actions and provenance without fabricating task success labels.

## News

- **[2026.12.20]** **Lightweight 92 MB Fast LoRA Released**: Published [`Wayne-King/Echo-RoboWorld-Fast-LoRA`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Fast-LoRA) (VSA + 8-step student LoRA + 127 KB EEF embedder) linked directly to `MiniMaxAI/MiniMax-H3` on Hugging Face.
- **[2026.12.16]** **Full Training & Acceleration Code Released (`v0.2.0`)**: Added head-camera + spatial EEF training (`echo-train`), LoRA merging (`echo-merge-lora`), VSA sparse attention, few-step DMD/PTD distillation (`echo-distill`), TAEH3 fast decoder, and `G0`/`G1` H-pack auditing.
- **[2026.12.16]** **Open-Source Weights & ERWBench Live on Hugging Face**: Publicly released [`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base) and [`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench) (50-case embodied video benchmark), both linked on [HF Daily Papers](https://huggingface.co/papers/2612.18985).
- **[2026.12.14]** **Paper & Project Page Online**: Released [arXiv:2612.18985](https://arxiv.org/abs/2612.18985), [interactive 30fps project website](https://waynejin0918.github.io/echo-roboworld-page/), and inference package (`echo-infer`).

## Highlights

- **Spatial bimanual EEF conditioning on MiniMax H3.** Projects synchronized left/right end-effector paths, heatmaps, and gripper apertures into 6-channel spatial residuals (`m_t − m_0`), improving matched AgiBot future-frame PSNR by **+1.36 dB** (`14.58 → 15.94 dB`) and SSIM by **+0.1088** (`0.5982 → 0.7070`) over untuned FL2VA while preserving zero-EEF human egocentric generalization.
- **Industrial batch acceleration & audited H-packs.** Combines Video Sparse Attention (**VSA**), **few-step distillation** (`40 → 8` steps), optional **TAEH3** fast decode, and `G0`/`G1` provenance & alignment gates to produce **986,596 audited H-packs** while explicitly keeping `task_success = unknown`.
- **Monotonic pretraining scaling.** At a fixed update budget (`32,768` updates on OpenWAM-α), expanding distinct audited Mixture-H windows from `10k` to `982k` cuts parent-isolated held-out action loss by **69.5%** (`0.02561 → 0.00781`) across all four robot families.
- **Closed-loop RoboTwin SFT dose curve.** Replacing **20%** of simulator head RGB views with paired audited H-packs boosts clean policy Elo by **+52** and randomized Elo by **+123**; **60%** peaks at **+223** randomized Elo while higher quotas erode clean execution.

## Overview

<div align="center">
  <img src="assets/overview.webp" alt="Echo-RoboWorld platform overview: real-robot conditioning, cross-embodiment synthesis, causal distillation, and data flywheel" width="920">
</div>

<details>
<summary><strong>View bimanual EEF spatial conditioning visualization</strong></summary>
<br/>
<div align="center">
  <img src="assets/control.webp" alt="Projected bimanual EEF paths, heatmaps, and gripper aperture" width="920">
</div>
</details>

## Repository Structure

```text
Echo-RoboWorld/
├── configs/
│   ├── infer_base.yaml                # Default 243-frame @ 24fps inference config
│   ├── train_base_v0_velocity.yaml    # Head-camera + spatial EEF LoRA training config
│   └── accel_vsa_fewstep.json         # VSA sparse attention + 8-step distillation spec
├── echo_infer/                        # High-level inference CLI (echo-infer) & Python API
├── src/echo_rw/
│   ├── backends/
│   │   ├── h3_infer.py                # Merged MiniMax H3 Ref2VA inference backend
│   │   └── h3_train.py                # MiniMax H3 Ref2VA/FL2VA training backend
│   ├── train_h3.py                    # Multi-GPU training entrypoint (echo-train)
│   ├── merge_lora_ckpt.py             # Merge early-block LoRA into standalone DiT (echo-merge-lora)
│   ├── h3_eef_spatial.py              # Calibrated 6-channel spatial EEF residual module
│   ├── h3_flow.py                     # Shifted rectified-flow schedule & EEF-weighted loss
│   ├── h3_vsa_adapter.py              # Video Sparse Attention (VSA) adapter
│   ├── h3_vsa_triton_student.py       # Triton block-sparse student attention kernel
│   ├── h3_dmd.py                      # Few-step distillation entrypoint (echo-distill)
│   ├── h3_ptd.py / h3_ptd_polish.py   # Progressive trajectory distillation & polish
│   ├── h3_taeh3.py                    # Lightweight approximate video decoder (TAEH3)
│   └── wam_hpack.py / wam_postgen.py  # G0/G1 auditing & H-pack export utilities
├── docs/                              # Setup, Inference, EEF Inputs, Training & Acceleration guides
└── examples/infer_example.py          # Minimal end-to-end Python inference script
```

## Quick Start

**Install with an AI agent** — paste into Claude Code, Codex, Cursor, or Antigravity:

```text
Read https://raw.githubusercontent.com/WayneJin0918/Echo-RoboWorld/main/llms-install.md and follow it step by step to install Echo-RoboWorld and download the open-source weights.
```

### 1. Install & Download Weights

Follow [docs/SETUP.md](docs/SETUP.md) to install the tested `DiffSynth-Studio` revision, install `echo-roboworld`, and download open-source weights:

```bash
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .

# Download open-source Echo-RoboWorld Base weights (62 GB merged DiT)
hf download Wayne-King/Echo-RoboWorld-Base --local-dir "$ECHO_CKPT"

# Or download the lightweight 92 MB VSA + 8-step Fast LoRA adapter + 127 KB EEF embedder
hf download Wayne-King/Echo-RoboWorld-Fast-LoRA --local-dir ./Echo-RoboWorld-Fast-LoRA
# ModelScope mirror (China high-speed):
# modelscope download --model SOTAowner/Echo-RoboWorld-Fast-LoRA --local_dir ./Echo-RoboWorld-Fast-LoRA
# modelscope download --dataset SOTAowner/ERWBench --local_dir ./ERWBench

# (Optional) Download ERWBench 50-case evaluation benchmark
hf download Wayne-King/ERWBench --repo-type dataset --local-dir ./ERWBench
```

### 2. Run Inference (CLI & Python API)

```bash
echo-infer --config configs/infer_base.yaml \
  --first-frame first.png \
  --prompt 'The robot lifts the red block and places it in the tray.' \
  --eef action.npy \
  --output prediction.mp4
```

```python
import numpy as np
from echo_infer import EchoInfer

infer = EchoInfer.from_pretrained(device="cuda")
frames = infer.generate(
    "first.png",
    "The robot lifts the red block.",
    eef_maps_or_traj=np.load("action.npy", allow_pickle=False),
    steps=40,
    cfg_scale=1.0,
    seed=1234,
)
```

## Training & Acceleration

### 1. Train Spatial EEF World Model (`echo-train`)

Fill in your local paths in `configs/train_base_v0_velocity.yaml` and launch distributed training:

```bash
accelerate launch --num_processes 8 -m echo_rw.train_h3 \
  --config configs/train_base_v0_velocity.yaml
```

Merge early-block LoRA weights into a standalone inference checkpoint:

```bash
echo-merge-lora \
  --config configs/train_base_v0_velocity.yaml \
  --ckpt /path/to/out_dir/step_005061 \
  --out /path/to/out_dir/step_005061_merged
```

### 2. VSA Sparse Attention, Few-Step Distillation (`echo-distill`) & TAEH3

See [docs/ACCELERATION.md](docs/ACCELERATION.md) for the full 3-stage acceleration stack (`h3_vsa_triton_student.py`, `h3_dmd.py`, `h3_ptd.py`, `h3_taeh3.py`) and `G0`/`G1` H-pack audit pipeline (`wam_hpack.py`):

```bash
# Inspect distillation CLI flags
echo-distill --help
```

### Documentation

| Guide | Description |
| :--- | :--- |
| [docs/SETUP.md](docs/SETUP.md) | Hardware requirements (BF16 CUDA, ~62 GiB DiT), installation, and HF weight / ERWBench download |
| [docs/INFER.md](docs/INFER.md) | CLI flags (`echo-infer`), Python API, canvas defaults (`832 × 480`, `243` frames @ `24 fps`), and action CFG |
| [docs/INPUTS.md](docs/INPUTS.md) | Calibrated 6-channel EEF control map & trajectory `.npy` input formats |
| [docs/TRAIN.md](docs/TRAIN.md) | Head-camera + spatial EEF training (`echo-train`), LoRA merging (`echo-merge-lora`), and counterfactual probes |
| [docs/ACCELERATION.md](docs/ACCELERATION.md) | VSA sparse attention, few-step distillation (`echo-distill`), TAEH3 fast decode, and `G0`/`G1` H-pack auditing |
| [examples/infer_example.py](examples/infer_example.py) | End-to-end Python script writing generated frames to MP4 |

## Benchmarks

### ERWBench ([`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench))

| Model | Input | Overall ↑ | Fidelity | Temporal | Sharpness | Endpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Echo-RoboWorld** | Action | **75.32** | 68.74 | **83.01** | 66.79 | 65.98 |
| Cosmos 3 Nano | Open I2V | 71.55 | **69.78** | 74.76 | **87.07** | **66.19** |
| DreamDojo | Action | 58.79 | 69.73 | 49.50 | 82.23 | 65.60 |
| LingBot-Video | Open I2V | 57.62 | 63.47 | 49.04 | 84.05 | 55.69 |
| Ctrl-World | Action | 57.17 | 59.21 | 55.46 | 15.43 | 58.42 |
| IRASim | Action | 44.85 | 56.40 | 34.59 | 22.28 | 53.19 |

<sub>Mixed-input comparison across action-conditioned and open I2V models under Visual RSI `2.0-rsi5` (local 50-case diagnostic).</sub>

### WorldArena Track-1

| Model | IQ ↑ | AQ ↑ | JEPA ↑ | Dyn ↑ | LPIPS ↓ | FID ↓ | FVD ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wan2.2-TI2V-5B | 0.4248 | 0.3272 | 0.2002 | 0.4919 | **0.3130** | 199.9 | 1443 |
| CogVideoX-5b-I2V | **0.5545** | 0.4036 | 0.2147 | 0.4183 | 0.4182 | 228.1 | 1995 |
| Open-Sora-v2 | 0.4650 | 0.3693 | 0.1391 | 0.3910 | 0.3987 | 263.2 | 1708 |
| LTX-Video | 0.2955 | 0.3169 | 0.1586 | **0.5124** | 0.3519 | 228.9 | 1858 |
| LingBot-30B-A3B | 0.3273 | 0.2274 | 0.0021 | 0.1244 | 0.4505 | 472.2 | 1894 |
| **Echo-RoboWorld** | 0.5511 | **0.4342** | **0.3204** | 0.5055 | 0.3806 | **197.1** | **1397** |

<sub>All baselines use image + text; Echo-RoboWorld additionally uses projected EEF control.</sub>

## Release Scope

- [x] **Inference CLI & Python API** (`echo-infer`, `EchoInfer.from_pretrained`)
- [x] **Open-Source Base Checkpoint** on Hugging Face ([`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base))
- [x] **Lightweight Fast LoRA (92 MB)** on Hugging Face ([`Wayne-King/Echo-RoboWorld-Fast-LoRA`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Fast-LoRA))
- [x] **ERWBench Benchmark** on Hugging Face ([`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench))
- [x] **Technical Report** on arXiv ([`arXiv:2612.18985`](https://arxiv.org/abs/2612.18985)) & [HF Daily Papers](https://huggingface.co/papers/2612.18985)
- [x] **Project Website** ([waynejin0918.github.io/echo-roboworld-page](https://waynejin0918.github.io/echo-roboworld-page/))
- [x] **Training Code & Configs** (`echo-train`, `echo-merge-lora`, `configs/train_base_v0_velocity.yaml`)
- [x] **Acceleration & H-Pack Audit Code** (`echo-distill`, VSA Triton student, DMD/PTD, TAEH3, `wam_hpack`)

## Citation

If you find Echo-RoboWorld useful in your research, please cite:

```bibtex
@article{jin2026echoroboworld,
  title         = {Action-Conditioned Video World Model as a Generalist Robotic Data Platform},
  author        = {Jin, Weiyang and Wu, Haoyu and Zhang, Songchun and Zhuang, Jun-hao
                   and Li, Yaowei and Su, Zihan and Li, Yuming and Li, Haoran
                   and Lian, Xinyu and Ma, Xiaoxiao and Xu, Sihan and Liu, Shuai
                   and Huang, Haoyang and Xue, Zeyue and Duan, Nan and Liu, Xihui},
  journal       = {arXiv preprint arXiv:2612.18985},
  year          = {2026},
  eprint        = {2612.18985},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.18985}
}
```

## License

Research release subject to [LICENSE](LICENSE) and upstream [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
