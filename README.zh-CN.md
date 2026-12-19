<div align="center">

<h1>Echo-RoboWorld</h1>

<p>
  <a href="README.md">English</a> &nbsp;&middot;&nbsp;
  <strong>简体中文</strong> &nbsp;&middot;&nbsp;
  <a href="https://waynejin0918.github.io/echo-roboworld-page/">项目主页</a> &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/abs/2612.18985">论文 (arXiv)</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/releases/latest">Releases</a>
</p>

<p><strong>把 MiniMax-H3 打造成百万级双臂具身机器人数据平台：动作条件视频世界模型、空间 EEF 训练、VSA/少步加速与 ERWBench 基准</strong></p>

<p>
  Weiyang Jin<sup>1</sup>, Haoyu Wu<sup>1</sup>, Songchun Zhang<sup>2</sup>, Jun-hao Zhuang<sup>3</sup>,
  Yaowei Li<sup>3</sup>, Zihan Su<sup>3</sup>, Yuming Li<sup>1</sup>, Haoran Li<sup>3</sup>,<br/>
  Xinyu Lian<sup>1</sup>, Xiaoxiao Ma<sup>4</sup>, Sihan Xu<sup>5</sup>, Shuai Liu<sup>6</sup>,
  Haoyang Huang<sup>3</sup>, Zeyue Xue<sup>3,*</sup>, Nan Duan<sup>3</sup>, Xihui Liu<sup>1</sup>
</p>

<p>
  <sup>1</sup> 香港大学 (HKU) &nbsp;&middot;&nbsp;
  <sup>2</sup> 香港科技大学 (HKUST) &nbsp;&middot;&nbsp;
  <sup>3</sup> 京东探索研究院 (Joy Future Academy, JD) &nbsp;&middot;&nbsp;
  <sup>4</sup> 中国科学技术大学 (USTC) &nbsp;&middot;&nbsp;
  <sup>5</sup> 密歇根大学 (UMich) &nbsp;&middot;&nbsp;
  <sup>6</sup> 南洋理工大学 (NTU) &nbsp;&middot;&nbsp;
  <sup>*</sup> Project Leader
</p>

<p>
  <a href="https://github.com/WayneJin0918/Echo-RoboWorld/releases/latest"><img src="https://img.shields.io/github/v/release/WayneJin0918/Echo-RoboWorld?style=for-the-badge&color=da291c" alt="Release"></a>
  <a href="https://arxiv.org/abs/2612.18985"><img src="https://img.shields.io/badge/arXiv-2612.18985-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.18985"><img src="https://img.shields.io/badge/HF-Daily%20Paper-ff9d00?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Daily Paper"></a>
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Base"><img src="https://img.shields.io/badge/HuggingFace-Model%20Weights-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="Model Weights"></a>
  <a href="https://huggingface.co/Wayne-King/Echo-RoboWorld-Fast-LoRA"><img src="https://img.shields.io/badge/LoRA-92MB%20Fast%20Adapter-ff9d00?style=for-the-badge&logo=huggingface&logoColor=black" alt="Fast LoRA"></a>
  <a href="https://modelscope.cn/models/SOTAowner/Echo-RoboWorld-Fast-LoRA"><img src="https://img.shields.io/badge/%E9%AD%94%E6%90%AD-92MB%20LoRA-624aff?style=for-the-badge" alt="ModelScope LoRA"></a>
  <a href="https://modelscope.cn/datasets/SOTAowner/ERWBench"><img src="https://img.shields.io/badge/%E9%AD%94%E6%90%AD-ERWBench-624aff?style=for-the-badge" alt="ModelScope ERWBench"></a>
  <a href="https://huggingface.co/datasets/Wayne-King/ERWBench"><img src="https://img.shields.io/badge/Benchmark-ERWBench-ffb000?style=for-the-badge&logo=huggingface&logoColor=black" alt="ERWBench"></a>
</p>

<img src="assets/gallery.webp" alt="Echo-RoboWorld 跨构型与人类第一视角生成展示" width="960">

</div>

---

**Echo-RoboWorld** 将动作条件视频世界模型（**MiniMax H3 / Ref2VA**）构建为通用的具身机器人数据平台：**头摄首帧 + 静态场景文本（PE-v3）+ 同步双臂末端轨迹（EEF）→ 高频头摄未来视频**。通过 **VSA 稀疏注意力 + 少步蒸馏（40→8 步）+ TAEH3 轻量解码** 提升批量吞吐，并经 **G0/G1** 严格审计封装为可复用的 **H-pack**（保留原始控制动作与父轨迹血缘，显式标记 `task_success = unknown`，绝不编造成功标签）。

## 最新动态

- **[2026.12.20]** **92 MB 轻量级加速 LoRA 开源上线**：发布 [`Wayne-King/Echo-RoboWorld-Fast-LoRA`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Fast-LoRA)（VSA + 8 步蒸馏 LoRA + 127 KB EEF Embedder），已在 HF 关联至 `MiniMaxAI/MiniMax-H3` 模型树。
- **[2026.12.16]** **全量训练与加速代码开源（`v0.2.0`）**：上线头摄 + 空间 EEF 训练（`echo-train`）、LoRA 合并（`echo-merge-lora`）、VSA Triton 稀疏注意力、少步 DMD/PTD 蒸馏（`echo-distill`）、TAEH3 轻量解码与 `G0`/`G1` H-pack 审计代码。
- **[2026.12.16]** **模型权重与 ERWBench 基准开源上线 Hugging Face**：公开 [`Wayne-King/Echo-RoboWorld-Base`](https://huggingface.co/Wayne-King/Echo-RoboWorld-Base) 与 [`Wayne-King/ERWBench`](https://huggingface.co/datasets/Wayne-King/ERWBench)（50 样本具身视频评测集），均已关联至 [HF Daily Paper](https://huggingface.co/papers/2612.18985)。
- **[2026.12.14]** **论文与项目主页上线**：发布 [arXiv:2612.18985](https://arxiv.org/abs/2612.18985)、[30fps 交互演示主页](https://waynejin0918.github.io/echo-roboworld-page/) 与推理工具包（`echo-infer`）。

## 核心亮点

- **MiniMax-H3 双臂空间 EEF 精准控制**：将校准后的 3D 双臂位姿与夹爪开合投影至 6 通道空间热力图，以零初始化残差（`m_t − m_0`）+ 前 16 层 LoRA 注入，在保持 H3 原生视觉与物理先验的同时，AgiBot 同协议未来帧 PSNR 提升 **+1.36 dB**（`14.58 → 15.94 dB`）、SSIM 提升 **+0.1088**，并保留零 EEF 人类第一视角（Ego4D / EgoVerse）泛化能力。
- **工业级加速造数与可审计 H-pack**：结合 **VSA 稀疏注意力**、**少步蒸馏（40→8 步）** 与可选 **TAEH3** 快速解码，经 `G0`/`G1` 门控产出 **986,596 条可审计 H-pack**。
- **固定算力下百万级合成数据 Scaling**：固定更新步数（`32,768` steps，OpenWAM-α），将 Mixture-H 唯一窗口从 `10k` 扩展到 `982k`，严格父轨迹隔离留出集的动作 Loss 单调下降 **69.5%**（`0.02561 → 0.00781`），四个机器人数据源全线提升。
- **RoboTwin 闭环 SFT 的「20% vs 60%」剂量法则**：仅替换 **20%** 仿真头摄为配对 H-pack，Clean Elo 提升 **+52**、随机泛化提升 **+123**；提升至 **60%** 时随机泛化达到峰值 **+223 Elo**，但过量会损伤 Clean 表现（`-101`）。

## 快速开始

### 方式一：让 AI Agent 一键帮你安装

直接把下面这句话发给你的编码 Agent（Claude Code / Codex / Cursor / Antigravity 等）：

```text
Read https://raw.githubusercontent.com/WayneJin0918/Echo-RoboWorld/main/llms-install.md and follow it step by step to install Echo-RoboWorld and download the open-source weights.
```

### 方式二：手动安装、推理、训练与加速

```bash
# 1. 安装依赖与本体
python -m pip install -e "$ECHO_DIFFSYNTH_ROOT"
python -m pip install -e .

# 2. 下载开源模型权重（62 GB 完整版 或 92 MB 轻量 LoRA）与 ERWBench 基准
# 国内推荐魔搭高速下载：
modelscope download --model SOTAowner/Echo-RoboWorld-Fast-LoRA --local_dir ./Echo-RoboWorld-Fast-LoRA
modelscope download --dataset SOTAowner/ERWBench --local_dir ./ERWBench

# 或使用 Hugging Face 下载：
hf download Wayne-King/Echo-RoboWorld-Base --local-dir "$ECHO_CKPT"
hf download Wayne-King/Echo-RoboWorld-Fast-LoRA --local-dir ./Echo-RoboWorld-Fast-LoRA
hf download Wayne-King/ERWBench --repo-type dataset --local-dir ./ERWBench

# 3. 运行推理
echo-infer --config configs/infer_base.yaml \
  --first-frame first.png \
  --prompt 'The robot lifts the red block and places it in the tray.' \
  --eef action.npy \
  --output prediction.mp4

# 4. 启动多卡训练 / 合并 LoRA / 查看少步蒸馏参数
accelerate launch --num_processes 8 -m echo_rw.train_h3 --config configs/train_base_v0_velocity.yaml
echo-merge-lora --config configs/train_base_v0_velocity.yaml --ckpt <CKPT_DIR> --out <OUT_DIR>
echo-distill --help
```

详细文档请查看：[安装配置](docs/SETUP.md) · [推理指南](docs/INFER.md) · [EEF 输入格式](docs/INPUTS.md) · [训练指南](docs/TRAIN.md) · [加速与 H-pack 审计](docs/ACCELERATION.md)。

## 引用（Citation）

```bibtex
@article{jin2026echoroboworld,
  title         = {Action-Conditioned Video World Model as a Generalist Robotic Data Platform},
  author        = {Jin, Weiyang and Wu, Haoyu and Zhang, Songchun and Zhuang, Jun-hao
                   and Li, Yaowei and Su, Zihan and Li, Yuming and Li, Haoran
                   and Lian, Xinyu and Ma, Xiaoxiao and Xu, Sihan and Liu, Shuai
                   and Huang, Haoyang and Xue, Zeyue and Duan, Nan and Liu, Xihui},
  journal       = {arXiv preprint arXiv:2612.18985},
  year          = {2026},
  eprint        = {2612.18985},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.18985}
}
```
