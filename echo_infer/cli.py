import argparse
import json
import shutil
import subprocess
from pathlib import Path

from echo_rw.h3_flow import SUPPORTED_FPS

from .pipeline import EchoInfer


def read_condition(path):
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".npy":
        import numpy as np

        return np.load(path, allow_pickle=False)
    if path.suffix == ".pt":
        import torch

        maps = torch.load(path, map_location="cpu", weights_only=True)
        return maps["maps"] if isinstance(maps, dict) else maps
    raise ValueError("EEF input must be .npy, a tensor-only .pt, or a trajectory .json")


def write_video(frames, output, *, fps=SUPPORTED_FPS):
    if not frames:
        raise ValueError("No generated frames to encode")
    width, height = frames[0].size
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
               str(Path(output).resolve())]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            with encoder.stdin:
                for frame in frames:
                    encoder.stdin.write(frame.convert("RGB").tobytes())
        except BrokenPipeError as error:
            raise RuntimeError(f"FFmpeg stopped while writing {output}") from error
        if encoder.wait():
            raise RuntimeError(f"FFmpeg could not write {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Echo-RoboWorld: first frame + EEF action to video")
    parser.add_argument("--first-frame", required=True, type=Path)
    parser.add_argument("--prompt", required=True, help="Single-shot caption or complete PE-v3 prompt")
    parser.add_argument("--eef", required=True, type=Path, help="Control maps (.npy or .pt) or calibrated trajectory (.json)")
    parser.add_argument("--output", required=True, type=Path, help="Output MP4 path (must not exist)")
    parser.add_argument("--ckpt-dir", help="Defaults to ECHO_CKPT")
    parser.add_argument("--h3-root", help="Defaults to ECHO_H3_ROOT")
    parser.add_argument("--diffsynth-root", help="Defaults to ECHO_DIFFSYNTH_ROOT")
    parser.add_argument("--config", type=Path, help="Optional canvas and sampling YAML")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--cfg-scale", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg with libx264 is required to write MP4")
    if args.output.suffix.lower() != ".mp4" or args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new .mp4 in an existing directory")
    config = {}
    if args.config:
        import yaml

        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.keys() - {"height", "width", "num_frames", "steps", "cfg_scale", "seed"}:
            parser.error("invalid inference config keys")
    sampling = {name: config.pop(name) for name in ("steps", "cfg_scale", "seed") if name in config}
    sampling.update({name: getattr(args, name) for name in ("steps", "cfg_scale", "seed")
                     if getattr(args, name) is not None})
    condition = read_condition(args.eef)
    infer = EchoInfer.from_pretrained(args.ckpt_dir, h3_root=args.h3_root,
                                      diffsynth_root=args.diffsynth_root, device=args.device, **config)
    frames = infer.generate(args.first_frame, args.prompt, condition, **sampling)
    write_video(frames, args.output)


if __name__ == "__main__":
    main()
