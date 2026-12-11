<p align="center">
  <img src="assets/gallery.webp" alt="Echo-RoboWorld gallery of bimanual robot tasks" width="720">
</p>

<p align="center">
  <a href="https://waynejin0918.github.io/echo-roboworld-page/">Website</a> |
  Paper (TBA) |
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Base">Models</a>
</p>

# Echo-RoboWorld

Echo-RoboWorld is an action-conditioned robotic video world model designed as a generalist robotic data platform: **first frame + caption + end-effector (EEF) motion → RGB video**.

This [official repository](https://github.com/WayneJin0918/Echo-RoboWorld) is an inference-only release. Training code is not yet available.

## Highlights

- **Action-conditioned rollouts.** Steer robot head-camera video with bimanual end-effector targets projected into the camera view.
- **Audited robot data.** Package accepted rollouts with their original actions, without assuming task success.
- **Data scaling.** Growing the audited data from 10K to 982K windows cuts held-out action loss by about 70% in the project evaluation.

## Quick Start

Follow the [setup guide](docs/SETUP.md) to install dependencies and configure model weights. Then run with your own first frame and EEF input:

```bash
echo-infer --first-frame first.png --prompt 'The robot lifts the red block.' \
  --eef action.npy --output prediction.mp4
```

See [CLI and Python usage](docs/INFER.md) and [EEF input formats](docs/INPUTS.md).

## ERWBench

Echo-RoboWorld scores **75.32 overall** on the frozen [ERWBench snapshot](benchmarks/erwbench), a local diagnostic with 50 matched cases and mixed input settings.

## Citation

```bibtex
@article{jin2026echoroboworld,
  title   = {Action-Conditioned Video World Models as a Generalist Robotic Data Platform},
  author  = {Jin, Weiyang and Wu, Haoyu and Zhang, Songchun and Zhuang, Jun-hao
             and Li, Yaowei and Su, Zihan and Li, Yuming and Li, Haoran
             and Lian, Xinyu and Ma, Xiaoxiao and Xu, Sihan and Liu, Shuai
             and Huang, Haoyang and Xue, Zeyue and Duan, Nan and Liu, Xihui},
  year    = {2026},
  note    = {Project page: https://waynejin0918.github.io/echo-roboworld-page/}
}
```

## License

Private research release; license pending. See [LICENSE](LICENSE).
