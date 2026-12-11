# Inference

Complete [setup](SETUP.md) first. Each generation takes a first frame, a single-shot caption, and [EEF control maps or a calibrated trajectory](INPUTS.md).

## CLI

From the repository root:

```bash
echo-infer --config configs/infer_base.yaml --first-frame first.png \
  --prompt 'The robot lifts the red block and places it in the tray.' \
  --eef action.npy --output prediction.mp4
```

`--config` is optional. The output must be a new `.mp4` file in an existing directory. The CLI reads model paths from `ECHO_CKPT`, `ECHO_H3_ROOT`, and `ECHO_DIFFSYNTH_ROOT`; override them with `--ckpt-dir`, `--h3-root`, and `--diffsynth-root`.

## Python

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

`from_pretrained` reads the same environment variables unless you pass `ckpt_dir`, `h3_root`, or `diffsynth_root`. `generate` accepts an image path or a PIL image and returns a list of RGB PIL images. See the [runnable example](../examples/infer_example.py) for writing the result to MP4.

## Defaults and Guidance

- **Video:** 243 RGB frames at 832 × 480 (width × height); the CLI writes 24 fps MP4 without audio.
- **Device:** The supported runtime is BF16 CUDA; CPU-only environments can import the API and run `echo-infer --help` but are not supported for generation.
- **Sampling:** 40 denoising steps, action CFG `1.0`, seed `1234`. The CLI flags `--steps`, `--cfg-scale`, and `--seed` override the YAML values.
- **Canvas:** Override `height`, `width`, and `num_frames` in YAML or in `from_pretrained`. Width and height must be positive multiples of 32, and `num_frames` must be at least 5 and satisfy `num_frames % 17 == 5`.
- **Caption:** A plain single-shot caption is wrapped locally in the PE-v3 format. A complete PE-v3 prompt is used as supplied. No remote prompt expansion is used.
- **Action CFG:** At `1.0`, each step uses one action-conditioned forward pass. Any other nonnegative scale adds an action-dropped pass with the same caption and first frame. Above `1.0` amplifies the action contribution; this is not text CFG.
