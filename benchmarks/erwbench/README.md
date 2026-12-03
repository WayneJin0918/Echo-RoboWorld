# ERWBench Visual RSI

This directory contains the December 2, 2026 Visual RSI `2.0-rsi5` results. It is a frozen score snapshot, not a runner or dataset.

- [`summary.md`](summary.md): full-pack board, protocol, and interpretation.
- [`scores.json`](scores.json): original scores, subsets, case metrics and pairwise results; internal video and run paths removed.
- [`cases.csv`](cases.csv): 300 case/model rows, six models on 50 matched cases.

## Calibrated trajectory

As an alternative to pre-rendered maps, pass a dict (Python) or JSON object containing `eef_v2` and `calib`. The geometry must come from the source camera and match the first frame's crop and resize.

| `eef_v2` field | Meaning |
| --- | --- |
| `pos` | `[T, 2, 3]` left/right EEF positions in meters in the calibrated world frame |
| `rot6d` | `[T, 2, 6]` first two rotation-matrix columns concatenated per arm |
| `grip` | `[T, 2]` gripper values in `[0, 1]` |
| `mask_pos`, `mask_rot` | `[2]` availability flags per arm |

`calib` takes either of these forms:

- `kind: "official"`: `R` (`[T, 3, 3]`, camera-to-world rotation), `t` (`[T, 3]`, camera center), `K` (`fx`, `fy`, `ppx`, `ppy` on a 640×480 reference raster), and `tool` (tip offset along EEF +Z, meters).
- `kind: "pnp"`: `R_wc` (`[3, 3]`, camera-to-world rotation), `t` (`[3]`, camera center), `fx_norm`, `fy_norm` (focal lengths divided by width and height), and `tool` (meters). This variant assumes a centered principal point.

Use frame-aligned EEF poses and extrinsics. The renderer samples them on the latent timeline. Uncalibrated trajectories or joint commands alone are not valid inputs.
