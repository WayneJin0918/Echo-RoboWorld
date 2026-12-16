# Setup

## Requirements

- Python 3.10.1 or newer and a CUDA-compatible PyTorch build (PyTorch 2.3 or newer).
- A BF16-capable CUDA GPU with high VRAM (e.g., 141 GB GPU) for the default canvas; smaller GPUs are not supported for the default settings.
- FFmpeg with `libx264` on `PATH` for MP4 output.
- A local H3-capable DiffSynth-Studio checkout containing `diffsynth/pipelines/minimax_h3_audio_video.py`. The revision used for this release was `d1056cfb4d057b686fdd71e9623523023cc29df7`.

The DiT weights alone take about 62 GiB. Inference loads the text encoder and DiT in separate stages to reduce peak VRAM and reloads components on each `generate` call. DiffSynth also needs substantial host RAM when loading weights.

## Install

From the Echo-RoboWorld repository root, clone the [tested DiffSynth-Studio revision](https://github.com/modelscope/DiffSynth-Studio/tree/d1056cfb4d057b686fdd71e9623523023cc29df7) into a separate directory and install both packages:

```bash
export ECHO_DIFFSYNTH_ROOT="$HOME/models/DiffSynth-Studio"
git clone https://github.com/modelscope/DiffSynth-Studio.git "$ECHO_DIFFSYNTH_ROOT"
git -C "$ECHO_DIFFSYNTH_ROOT" checkout d1056cfb4d057b686fdd71e9623523023cc29df7
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .
echo-infer --help
```

## Weights & Benchmark

**Echo-RoboWorld Base (Open-Source).** The [`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base) checkpoint contains the merged MiniMax H3 Ref2VA DiT and EEF action embedder. Download directly with the Hugging Face CLI:

```bash
export ECHO_CKPT="$HOME/models/Echo-RoboWorld-Base"
hf download Wayne-King/Echo-RoboWorld-Base --local-dir "$ECHO_CKPT"
```

**ERWBench Benchmark (Open-Source).** The 50-case embodied video benchmark ([`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench)) includes frozen initial frames, reference videos, bimanual EEF trajectories, calibrated spatial maps, and baseline action adapters:

```bash
hf download Wayne-King/ERWBench --repo-type dataset --local-dir ./ERWBench
```

The checkpoint directory should contain:

```text
diffusion_pytorch_model-00001-of-00002.safetensors
diffusion_pytorch_model-00002-of-00002.safetensors
diffusion_pytorch_model.safetensors.index.json
action_embedder.safetensors
ckpt.json
```

A local single-file `diffusion_pytorch_model.safetensors` can replace the shards and index. Keep `action_embedder.safetensors` and `ckpt.json` alongside it.

**MiniMax H3 Ref2VA.** Obtain the upstream components from [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) only where authorized under the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE). Point `ECHO_H3_ROOT` to the `Ref2VA` directory:

```bash
export ECHO_H3_ROOT="$HOME/models/MiniMax-H3/Ref2VA"
```

It must contain `text_encoder/model*.safetensors`, `processor/`, and `video_vae/source/model.safetensors` (or `video_vae/model.safetensors`). The Echo checkpoint replaces the upstream DiT; upstream DiT and audio VAE weights are not needed.

With all three `ECHO_*` paths set, see [inference](INFER.md) for CLI and Python usage.
