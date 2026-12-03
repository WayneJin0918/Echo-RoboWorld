# Echo-RoboWorld — minimal inference

Project page: https://waynejin0918.github.io/echo-roboworld-page/

First frame + single-shot caption + end-effector motion → RGB video. This package contains inference code and ERWBench scores only. It does not include training code, checkpoints, datasets, or videos.

## Install

Use Python 3.10.1+ and a BF16-capable CUDA GPU. Install a CUDA-compatible PyTorch build and FFmpeg with `libx264` (MP4 output only). Use an H3-capable DiffSynth-Studio checkout; the source environment used revision `d1056cfb4d057b686fdd71e9623523023cc29df7`. DiffSynth and the MiniMax H3 weights are external dependencies.

```bash
export ECHO_DIFFSYNTH_ROOT="$HOME/models/DiffSynth-Studio"
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .
echo-infer --help
```

Use a large-memory GPU (for example, a 141 GB H200 for the default canvas). Inference stages the text encoder separately from the DiT to reduce peak VRAM. Component weights are loaded on each `generate` call. The stock DiffSynth loader also needs substantial host RAM. The DiT alone is about 62 GiB; smaller GPUs are not a supported default.

## Weights

- **Echo base:** merged MiniMax H3 Ref2VA DiT + EEF spatial conditioning (hold reference), PE-v3, velocity prediction, step **5061**. Get all three files in one directory: `diffusion_pytorch_model.safetensors` (~62 GiB), `action_embedder.safetensors`, and `ckpt.json`.
- **HF plan:** `WayneJin0918/Echo-RoboWorld-Base` is a placeholder for a **private** Hugging Face repository, not a live download. After publication, users with access can run `hf download WayneJin0918/Echo-RoboWorld-Base diffusion_pytorch_model.safetensors action_embedder.safetensors ckpt.json --local-dir "$ECHO_CKPT"` in an already-authenticated environment. For an existing local checkpoint, set `ECHO_CKPT` and skip the download.
- **MiniMax H3 Ref2VA:** obtain separately under the upstream terms. Set `ECHO_H3_ROOT` to the `Ref2VA` partition containing `text_encoder/model*.safetensors`, `processor/`, and `video_vae/source/model.safetensors` (or `video_vae/model.safetensors`). The merged Echo DiT replaces the upstream DiT; neither upstream DiT nor audio VAE weights are needed.

## Generate a video

```bash
export ECHO_CKPT="$HOME/models/Echo-RoboWorld-Base"
export ECHO_H3_ROOT="$HOME/models/MiniMax-H3/Ref2VA"
echo-infer --config configs/infer_base.yaml --first-frame first.png \
  --prompt 'The robot lifts the red block and places it in the tray.' \
  --eef action.npy --output prediction.mp4
```

The default is 243 frames at 832×480 and 24 fps, 40 denoising steps, action CFG 1.0, and seed 1234. `--steps`, `--cfg-scale`, and `--seed` override YAML settings. CFG above 1 performs a second forward pass with action dropped, not with text dropped. A plain caption is wrapped in the single-shot PE-v3 format; a complete PE-v3 prompt is used as supplied. No remote prompt expansion service is used.

```python
import numpy as np
from echo_infer import EchoInfer

infer = EchoInfer.from_pretrained(device="cuda")  # Reads the three ECHO_* paths above.
frames = infer.generate("first.png", "The robot lifts the red block.",
                        eef_maps_or_traj=np.load("action.npy", allow_pickle=False),
                        steps=40, cfg_scale=1.0, seed=1234)
```

**EEF inputs:** Supply a finite float array/tensor `[latent_t, patched_h, patched_w, 6]` (`[72, 15, 26, 6]` by default). Channels are `[left_heat, left_depth, left_grip, right_heat, right_depth, right_grip]`; depth and grip are heat-weighted. Supply the original maps, **not** a hold-subtracted volume. CLI accepts `.npy`, tensor-only `.pt` (a tensor or `{"maps": tensor}`), or calibrated trajectory `.json` (see [input format](benchmarks/erwbench/README.md#calibrated-trajectory)). EEF is required; this is not an open I2V model.

## ERWBench — Visual RSI 2.0-rsi5

Full-pack board, 50 cases, matched 5-second horizon. These are local diagnostic results, not an official or globally held-out leaderboard. Echo uses EEF inputs; Cosmos 3 Nano and LingBot-Video do not.

| Rank | Model | Overall ↑ |
| ---: | --- | ---: |
| 1 | **Echo-RoboWorld** | **75.32** |
| 2 | Cosmos 3 Nano | 71.55 |
| 3 | DreamDojo | 58.79 |
| 4 | LingBot-Video | 57.62 |
| 5 | Ctrl-World | 57.17 |
| 6 | IRASim | 44.85 |

See [benchmark details and raw scores](benchmarks/erwbench/README.md) and [release terms](LICENSE).
