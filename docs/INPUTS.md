# EEF Inputs

End-effector (EEF) control is required. Supply either precomputed maps or a calibrated trajectory that matches the first frame.

## Control Maps

Provide a finite, nonempty float array or tensor of shape `[latent_t, patched_h, patched_w, 6]`. For the default 243-frame, 832 × 480 video, use `[72, 15, 26, 6]`.
If the time or spatial dimensions differ from the selected canvas, inference resamples the maps by nearest neighbor onto the packed video grid.

The channel order is `[left_heat, left_depth, left_grip, right_heat, right_depth, right_grip]`. Depth and grip are heat-weighted. Supply the original maps, not a hold-subtracted volume; inference subtracts the held-first-plane reference internally.

- **CLI:** `.npy` or tensor-only `.pt` (a tensor or `{"maps": tensor}`).
- **Python:** Pass a NumPy array or PyTorch tensor as `eef_maps_or_traj`.

## Calibrated Trajectory

Pass a `.json` file to `--eef` or a Python dict to `eef_maps_or_traj`. Both use the top-level keys `eef_v2` and `calib`. Use the source camera geometry, matched to the first frame's crop and resize.

| `eef_v2` field | Meaning |
| --- | --- |
| `pos` | `[T, 2, 3]` left/right EEF positions in meters in the calibrated world frame |
| `rot6d` | `[T, 2, 6]` first two rotation-matrix columns concatenated per arm |
| `grip` | `[T, 2]` gripper values in `[0, 1]` |
| `mask_pos`, `mask_rot` | `[2]` position and rotation availability flags per arm |

`calib` supports two formats:

- `kind: "official"`: `R` (`[T, 3, 3]`, camera-to-world rotation), `t` (`[T, 3]`, camera center in meters), `K` (`fx`, `fy`, `ppx`, `ppy` on a 640 × 480 reference raster), and `tool` (tip offset along EEF +Z in meters).
- `kind: "pnp"`: `R_wc` (`[3, 3]`, camera-to-world rotation), `t` (`[3]`, camera center in meters), `fx_norm` and `fy_norm` (focal lengths divided by width and height, respectively), and `tool` (same tip offset). This format assumes a centered principal point.

Use frame-aligned EEF poses and extrinsics. The renderer projects them into the camera view and samples the control maps on the latent timeline. Uncalibrated trajectories or joint commands alone are not valid inputs.
