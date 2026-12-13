<div align="center">

<h1>Echo-RoboWorld</h1>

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
  <a href="https://waynejin0918.github.io/echo-roboworld-page/"><img src="https://img.shields.io/badge/Project-Website-da291c?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Website"></a>
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Base"><img src="https://img.shields.io/badge/HuggingFace-Weights%20(Restricted)-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="Model Weights"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/ERWBench-75.32%20%231-0f172a?style=for-the-badge" alt="ERWBench 75.32"></a>
  <img src="https://img.shields.io/badge/Paper-arXiv%20TBA-64748b?style=for-the-badge" alt="Paper TBA">
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#overview">Overview</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&bull;&nbsp;
  <a href="#release-scope">Release Scope</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<img src="assets/gallery.webp" alt="Echo-RoboWorld qualitative open-loop rollout gallery across AgiBot, Galaxea, RoboCOIN, and human egocentric tasks" width="960">

</div>

---

**Echo-RoboWorld** is an action-conditioned video world model designed as a generalist robotic data platform: **initial head-camera frame + scene caption + synchronized bimanual end-effector (EEF) trajectory → RGB video rollout**. Accepted rollouts are audited and packaged as reusable **H-packs** that preserve the original commanded actions and source provenance without fabricating task success labels.

> **Note:** This official repository is an **inference-only release** (CLI, Python API, EEF input spec, and frozen ERWBench snapshot). Training code is not yet publicly available.

## Highlights

- **Spatial bimanual EEF conditioning.** Projects synchronized left/right end-effector paths, heatmaps, and gripper apertures into the robot head-camera view, improving matched AgiBot future-frame PSNR by **+1.36 dB** (`14.58 → 15.94 dB`) and SSIM by **+0.1088** (`0.5982 → 0.7070`) over the untuned FL2VA backbone.
- **Audited H-pack data platform.** Applies completeness/provenance (`G0`) and trajectory/video–action consistency (`G1`) gates to produce reusable action-paired video windows while keeping task success explicitly unlabeled.
- **Monotonic pretraining scaling.** During continued world-action pretraining (OpenWAM α, fixed `32,768` updates), scaling distinct audited Mixture-H windows from `10k` to `982k` cuts parent-isolated held-out action loss by **69.5%** (`0.02561 → 0.00781`).
- **Downstream RoboTwin SFT gains.** Substituting **20%** of simulator head RGB views with paired audited H-packs boosts clean policy Elo by **+52** and randomized Elo by **+123** (with randomized robustness rising up to **+223 Elo** at 60% H).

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

## Quick Start

### 1. Install & Configure Weights

Follow [docs/SETUP.md](docs/SETUP.md) to install the tested `DiffSynth-Studio` revision, install `echo-infer`, and configure the three required paths (`ECHO_CKPT`, `ECHO_H3_ROOT`, `ECHO_DIFFSYNTH_ROOT`):

```bash
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .
echo-infer --help
```

### 2. Run Inference (CLI)

```bash
echo-infer --config configs/infer_base.yaml \
  --first-frame first.png \
  --prompt 'The robot lifts the red block and places it in the tray.' \
  --eef action.npy \
  --output prediction.mp4
```

### 3. Run Inference (Python API)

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

### Documentation

| Guide | Description |
| :--- | :--- |
| [docs/SETUP.md](docs/SETUP.md) | Hardware requirements (BF16 CUDA, ~62 GiB DiT), installation, and Hugging Face weight download |
| [docs/INFER.md](docs/INFER.md) | CLI flags, Python API, canvas defaults (`832 × 480`, `243` frames @ `24 fps`), and action CFG |
| [docs/INPUTS.md](docs/INPUTS.md) | EEF control map & calibrated trajectory `.npy` input formats |
| [examples/infer_example.py](examples/infer_example.py) | End-to-end Python script writing generated frames to MP4 |
| [benchmarks/erwbench/](benchmarks/erwbench/) | Frozen ERWBench `2.0-rsi5` diagnostic cases, scores, and summary |

## Benchmarks

### ERWBench Visual RSI (`2.0-rsi5`, Matched 5 s, N = 50)

| Rank | Model | Input | Overall ↑ | Fidelity | Temporal | Sharpness | Endpoint |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | **Echo-RoboWorld** | Action | **75.32** | 68.74 | **83.01** | 66.79 | 65.98 |
| 02 | Cosmos 3 Nano | Open I2V | 71.55 | **69.78** | 74.76 | **87.07** | **66.19** |
| 03 | DreamDojo | Action | 58.79 | 69.73 | 49.50 | 82.23 | 65.60 |
| 04 | LingBot-Video | Open I2V | 57.62 | 63.47 | 49.04 | 84.05 | 55.69 |
| 05 | Ctrl-World | Action | 57.17 | 59.21 | 55.46 | 15.43 | 58.42 |
| 06 | IRASim | Action | 44.85 | 56.40 | 34.59 | 22.28 | 53.19 |

<sub>Local diagnostic snapshot (38 PET-generated + 12 reused A1 cases, mixed-input setting; <code>official_leaderboard=false</code>). Echo-RoboWorld wins 40/50 cases over Cosmos 3 Nano. See <a href="benchmarks/erwbench/summary.md">benchmarks/erwbench/summary.md</a> for metric weights and subsets.</sub>

### WorldArena Track-1 (8 Shared Scenes, 0.1–2.4 s)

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
- [x] **Sharded Base Checkpoint** on Hugging Face ([`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base), restricted research access)
- [x] **Project Website & Interactive Demos** ([waynejin0918.github.io/echo-roboworld-page](https://waynejin0918.github.io/echo-roboworld-page/))
- [x] **Frozen ERWBench Snapshot** (`benchmarks/erwbench/`)
- [ ] **Training & Distillation Code** (not yet released)

## Citation

If you find Echo-RoboWorld useful in your research, please cite:

```bibtex
@article{jin2026echoroboworld,
  title   = {Action-Conditioned Video World Model as a Generalist Robotic Data Platform},
  author  = {Jin, Weiyang and Wu, Haoyu and Zhang, Songchun and Zhuang, Jun-hao
             and Li, Yaowei and Su, Zihan and Li, Yuming and Li, Haoran
             and Lian, Xinyu and Ma, Xiaoxiao and Xu, Sihan and Liu, Shuai
             and Huang, Haoyang and Xue, Zeyue and Duan, Nan and Liu, Xihui},
  year    = {2026},
  note    = {Project page: https://waynejin0918.github.io/echo-roboworld-page/}
}
```

## License

Private research release; public license pending redistribution clearance. See [LICENSE](LICENSE) and upstream [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
