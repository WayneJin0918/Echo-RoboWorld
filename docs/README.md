# Echo-RoboWorld Documentation

- [Setup](SETUP.md) — requirements, installation, and Hugging Face weight / benchmark download
- [Inference](INFER.md) — CLI (`echo-infer`) and Python API usage
- [EEF Inputs](INPUTS.md) — calibrated 6-channel spatial control maps and trajectory `.npy` formats
- [Training](TRAIN.md) — head-camera I2V + spatial EEF (`eef_spatial`) training, LoRA merging (`echo-merge-lora`), and counterfactual probes
- [Acceleration & H-Packs](ACCELERATION.md) — VSA sparse attention, few-step distillation (`echo-distill`), TAEH3 fast decode, and `G0`/`G1` H-pack auditing

For interactive 30fps demos, figures, and paper results, visit the [project website](https://waynejin0918.github.io/echo-roboworld-page/) or read the paper on [arXiv:2612.18985](https://arxiv.org/abs/2612.18985).
