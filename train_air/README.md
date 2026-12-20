# VoxLock 路线 B：轻量因果 7.35–24 kHz 神经 Air 掩码训练

完全不动现有 `Models/chunk_q8_mlp.onnx`，额外训练一个 ~250K 参数的 2 层因果 GRU（CPU 耗时通常 `< 0.2 ms / 32 ms`），用 **16 kHz 目标人声低频谱 + 原始 48 kHz 混合谱** 预测 `7.35–24 kHz` 24 个 ERB 子带掩码，取代目前的规则能量门控 `AIR`。

所有依赖、`.venv/`、`.uv-cache/` 和 Hugging Face 缓存 `.hf-cache/` 均留在当前工作目录 `train_air/` 内，不污染系统盘。

---

## 1. 环境初始化（使用 `uv`）

在 `D:\code\projects\voxlock-vst\train_air\` 下运行：

```powershell
uv sync
```

会自动创建 `./.venv`、缓存到 `./.uv-cache`，并安装 PyTorch CUDA 12.4 版本（适配 RTX 4060M）。

检查 GPU：

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 2. 准备真 48 kHz 语料

### 方案 1：直接拉取 EARS（推荐先试水）

```powershell
# 先下 800 条 train + 80 条 validation 快速跑通流程
uv run python prepare_data.py --source ears --out-dir datasets --max-train 800 --max-val 80

# 正式训练可去掉 --max-train / --max-val 拉全量 (~92h train)
```

> 所有 Hugging Face 下载缓存自动放在 `datasets/.hf-cache/`，并自动踢掉假 48 kHz（`8–16 kHz` 能量比 `< -55 dB`）文件。

### 方案 2：使用本地 48 kHz 文件夹（VCTK / DiDiSpeech / DNS5 / 自录干声）

```powershell
uv run python prepare_data.py --source local --speech-dir D:\data\speech_48k --noise-dir D:\data\noise_48k --out-dir datasets
```

不传 `--noise-dir` 也可以跑：训练时会自动用合成白噪/粉噪/键盘敲击声兜底。

---

## 3. 开始训练（RTX 4060M 显存占用 < 1.5 GB）

```powershell
# 快速试水（约 10–15 分钟）
uv run python train.py --data-dir datasets --out-dir checkpoints --epochs 15 --epoch-size 1200 --batch-size 16

# 断点续训 / 正式训练
uv run python train.py --data-dir datasets --out-dir checkpoints --epochs 40 --epoch-size 2000 --batch-size 16 --resume
```

训练结束会自动导出：
- `checkpoints/air_mask.onnx`（流式输入：`feats [1, T, 96]`、`h_in [2, 1, 128]`；输出：`mask_bands [1, T, 24]`、`h_out [2, 1, 128]`）
- `checkpoints/erb_filterbank.json`（与 Rust 端逐点对齐的 ERB 滤波器矩阵）

并自动用 `onnxruntime` 校验 `T=2` 流式推理与整段推理的数值一致性。

---

## 4. A/B 试听对比（真实 VoxLock + 神经 Air）

```powershell
uv run python eval_e2e.py `
  --enroll D:\path\to\my_voice.wav `
  --mix D:\path\to\test_mix_48k.wav `
  --models-dir ..\Models `
  --air-onnx checkpoints\air_mask.onnx `
  --out-dir eval_out
```

对比输出文件：
- `eval_out/out_16k_only.wav`：纯 16 kHz 模型输出（`AIR = 0%`）
- `eval_out/out_rule_air.wav`：当前插件的规则能量比 `AIR`
- `eval_out/out_neural_air.wav`：新训练的因果神经 `AIR` 掩码

---

## 5. 在 Google Colab 上跑

1. 上传整个 `train_air/` 到 Drive 或直接拉仓库；
2. 装依赖：`pip install numpy scipy soundfile datasets huggingface_hub onnx onnxruntime tqdm`（Colab 已自带 CUDA 版 PyTorch）；
3. `--out-dir` 指向 `/content/drive/MyDrive/voxlock_air_ckpt` 定期落盘，数据放到 `/content/datasets` 避免 Drive IO 瓶颈。
