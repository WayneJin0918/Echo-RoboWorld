# Setup

## Requirements

- Python 3.10.1 or newer and a CUDA-compatible PyTorch build (PyTorch 2.3 or newer).
- A BF16-capable CUDA GPU. Use a large-memory GPU for the default canvas (for example, a 141 GB H200); smaller GPUs are not supported for the default settings.
- FFmpeg with `libx264` on `PATH` for MP4 output.
- A local H3-capable DiffSynth-Studio checkout containing `diffsynth/pipelines/minimax_h3_audio_video.py`. The revision used for this release was `d1056cfb4d057b686fdd71e9623523023cc29df7`.

The DiT weights alone take about 62 GiB. Inference loads the text encoder and DiT in separate stages to reduce peak VRAM and reloads components on each `generate` call. DiffSynth also needs substantial host RAM when loading weights.

## Install

From the Echo-RoboWorld repository root, point `ECHO_DIFFSYNTH_ROOT` to your checkout and install both packages:

```bash
export ECHO_DIFFSYNTH_ROOT="$HOME/models/DiffSynth-Studio"
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .
echo-infer --help
```

## Weights

**Echo-RoboWorld Base.** The private [`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base) checkpoint contains the merged MiniMax H3 Ref2VA DiT and EEF action embedder (step 5061). With access to the model repository and the Hugging Face CLI installed:

```bash
export ECHO_CKPT="$HOME/models/Echo-RoboWorld-Base"
hf auth login
hf download Wayne-King/Echo-RoboWorld-Base --local-dir "$ECHO_CKPT"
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

**MiniMax H3 Ref2VA.** Obtain the upstream components separately under their own terms. Point `ECHO_H3_ROOT` to the `Ref2VA` directory:

```bash
export ECHO_H3_ROOT="$HOME/models/MiniMax-H3/Ref2VA"
```

It must contain `text_encoder/model*.safetensors`, `processor/`, and `video_vae/source/model.safetensors` (or `video_vae/model.safetensors`). The Echo checkpoint replaces the upstream DiT; upstream DiT and audio VAE weights are not needed.

With all three `ECHO_*` paths set, see [inference](INFER.md) for CLI and Python usage.
