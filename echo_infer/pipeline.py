import math
import os
import sys
from pathlib import Path


def _directory(value, variable):
    value = value or os.environ.get(variable)
    if not value:
        raise ValueError(f"Pass a directory or set {variable}")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path


class EchoInfer:
    """Generate a first-frame and calibrated-action conditioned RGB clip."""

    def __init__(self, sampler):
        self._sampler = sampler

    @classmethod
    def from_pretrained(cls, ckpt_dir=None, *, h3_root=None, diffsynth_root=None, device="cuda",
                        height=480, width=832, num_frames=243):
        """Validate model locations; stage and load submodels when generate is called."""
        checkpoint = _directory(ckpt_dir, "ECHO_CKPT")
        h3 = _directory(h3_root, "ECHO_H3_ROOT")
        diffsynth = _directory(diffsynth_root, "ECHO_DIFFSYNTH_ROOT")
        if not (diffsynth / "diffsynth" / "pipelines" / "minimax_h3_audio_video.py").is_file():
            raise ValueError(f"Not an H3-capable DiffSynth checkout: {diffsynth}")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if num_frames < 5 or num_frames % 17 != 5:
            raise ValueError("num_frames must be at least 5 and satisfy num_frames % 17 == 5")
        if str(diffsynth) not in sys.path:
            sys.path.insert(0, str(diffsynth))
        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")

        from echo_rw.backends.h3_infer import H3Sampler

        return cls(H3Sampler(checkpoint, h3, device, height=height, width=width, num_frames=num_frames))

    def generate(self, first_frame, prompt, eef_maps_or_traj=None, *, steps=40, cfg_scale=1.0, seed=1234):
        """Return a list of PIL RGB images from a PIL image or image path."""
        from PIL import Image

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if eef_maps_or_traj is None:
            raise ValueError("EEF control maps or a calibrated trajectory are required")
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("cfg_scale must be finite and nonnegative")
        if isinstance(first_frame, (str, os.PathLike)):
            with Image.open(first_frame) as source:
                first_frame = source.convert("RGB")
        if not isinstance(first_frame, Image.Image):
            raise TypeError("first_frame must be a PIL image or image path")
        return self._sampler.sample_video(prompt, first_frame, eef_maps_or_traj,
                                          steps=steps, cfg_scale=cfg_scale, seed=int(seed))
