# Echo-RoboWorld — AI Agent Installation Guide

This document is designed for coding agents (Claude Code, Codex, Cursor, Antigravity, etc.) to install and verify **Echo-RoboWorld** step by step.

## Step 1: Verify Environment

Check Python (>= 3.10.1), CUDA PyTorch (>= 2.3), and `ffmpeg`:

```bash
python3 --version
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ffmpeg -version | head -n 1
```

## Step 2: Clone Echo-RoboWorld & Tested DiffSynth-Studio

```bash
git clone https://github.com/WayneJin0918/Echo-RoboWorld.git
cd Echo-RoboWorld

export ECHO_DIFFSYNTH_ROOT="${ECHO_DIFFSYNTH_ROOT:-$HOME/models/DiffSynth-Studio}"
if [ ! -d "$ECHO_DIFFSYNTH_ROOT" ]; then
  git clone https://github.com/modelscope/DiffSynth-Studio.git "$ECHO_DIFFSYNTH_ROOT"
fi
git -C "$ECHO_DIFFSYNTH_ROOT" checkout d1056cfb4d057b686fdd71e9623523023cc29df7
```

## Step 3: Install Packages

```bash
python3 -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python3 -m pip install -e .
```

Verify CLI entrypoints:

```bash
echo-infer --help
echo-distill --help
echo-merge-lora --help
```

## Step 4: Download Open-Source Model Weights & ERWBench

```bash
export ECHO_CKPT="${ECHO_CKPT:-$HOME/models/Echo-RoboWorld-Base}"
hf download Wayne-King/Echo-RoboWorld-Base --local-dir "$ECHO_CKPT"

# Optional: download ERWBench (50-case embodied video benchmark, ~60 MB)
hf download Wayne-King/ERWBench --repo-type dataset --local-dir ./ERWBench
```

## Step 5: Configure Upstream MiniMax H3 Components

Obtain upstream `MiniMaxAI/MiniMax-H3` (`Ref2VA` text encoder, processor, and video VAE) under the MiniMax H3 Community License Agreement and set:

```bash
export ECHO_H3_ROOT="$HOME/models/MiniMax-H3/Ref2VA"
```

## Step 6: Smoke Test

Run a quick import & CLI verification (CPU-safe):

```bash
python3 -c "import echo_infer, echo_rw.train_h3, echo_rw.h3_dmd, echo_rw.wam_hpack; print('Echo-RoboWorld ready!')"
```

For full inference, training, and VSA/few-step acceleration instructions, read:
- `docs/INFER.md`
- `docs/TRAIN.md`
- `docs/ACCELERATION.md`
