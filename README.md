# VoxLock VST

一个用 Rust (`nih-plug`) 写的 VST3 / CLAP 目标人声提取插件，目前主要在 Windows 上测过。

录几秒你自己的声音当声纹，插件就会在实时音频里只留你的声音，把旁边人说话、音响外放、键盘敲击和环境底噪压下去。

## 大概原理

主干用的是 [VoxLock](https://github.com/arbazsiddiqui/voxlock) 的 16 kHz 流式 TSE-BSRNN（`enroll.onnx` + `chunk_q8_mlp.onnx`），负责 7.35 kHz 以下的人声分离。

原模型带宽只有 16 kHz，直接输出会比较闷，以前靠低频能量比硬切高频又容易把 `/s/`、`/f/` 这类清辅音切掉或者漏键盘声。所以额外训了一个 25 万参数左右的 2 层因果 GRU（`air_mask.onnx`，训练代码在 [`train_air/`](train_air/)），用 16 kHz 提取结果和原始 48 kHz 频谱去预测 7.35–24 kHz 的 24 个 ERB 子带掩码，只把目标人声的高频空气感和齿音补回来。如果目录里没放 `air_mask.onnx`，插件会自动退回原来的规则门控，不会报错。

输入支持单声道或立体声（立体声会先并成单声道提取再输出到双声道），宿主不是 48 kHz 时会自动做流式重采样。

## 安装和用法

### 插件放置

- **VST3**：把打包好的整个 `VoxLock.vst3` 文件夹丢到 `C:\Program Files\Common Files\VST3\`。
- **CLAP**：把 `VoxLock.clap`、`onnxruntime.dll` 和 `Models/` 放在同一个目录下，丢进宿主的 CLAP 插件目录。

插件启动时会按以下顺序找 `onnxruntime.dll`（需要 1.20+，API 20）和 `Models/` 里的三个 `.onnx` 文件：

1. 环境变量 `VOXLOCK_MODELS_DIR`（及其下的 `Models/`）
2. 插件二进制所在目录（及其下的 `Models/`）
3. VST3 bundle 的 `Contents/Resources/`（及其下的 `Models/`）
4. `%LOCALAPPDATA%\VoxLock`（及其下的 `Models/`）

### 注册声纹

打开界面后点 `Enroll`，对着麦说 3–12 秒干净人声再点停止（满 12 秒也会自动停）。

也可以点 `Load`，或者直接把现成的干声文件（WAV / FLAC / MP3）或 SoloVoice 生成的 `solovoice_tse_v2.json` 拖进插件窗口。注册完声纹会直接存进 DAW 工程预设里，下次开工程不用重录。

### 参数说明

- **Isolation**：目标人声分离的干湿比（0–100%）。
- **Air**：7.35–24 kHz 高频补回比例（0–100%）。频谱 7.35k 虚线上显示 `AIR 7.35k · NN` 说明神经高频模型生效中，只显示 `AIR 7.35k` 说明走的是规则回退。
- **Output**：输出电平微调（-12 ~ +12 dB）。
- **Natural / Strict**：`Natural` 在你正常说话时会偷偷放一点干声让听感没那么干涩；`Strict` 拉满就是纯湿声，压得更狠。
- **Async / Sync**：
  - `Async`（默认）：把 ONNX 推理放到独立后台线程，小 buffer（64/128）不容易爆音，48 kHz 下总延迟约 **97 ms**（4668 samples）。
  - `Sync`：直接在音频线程跑，延迟低一档，48 kHz 下约 **65 ms**（3132 samples），适合大 buffer 宿主。
  - DAW 离线导出 / Freeze 时会自动强制切到 `Sync`，防止后台线程来不及算导致丢帧错位。
- **Bypass**：真旁通，0 延迟，停掉推理直接过干声。

## 自己编译

装好 Rust 工具链后，在仓库根目录跑：

```powershell
cargo run --package xtask -- bundle voxlock-vst --release
```

编译完的插件在 `target/bundled/` 下（`VoxLock.vst3` 和 `VoxLock.clap`）。发布或放进宿主前，记得把 `onnxruntime.dll`（v1.20.1）和仓库里的 `Models/{enroll.onnx, chunk_q8_mlp.onnx, air_mask.onnx}` 一并放进对应目录（VST3 放在 `VoxLock.vst3/Contents/x86_64-win/onnxruntime.dll` 和 `VoxLock.vst3/Contents/Resources/Models/`）。

### 跑测试

```powershell
# 纯 DSP 与滤波器单测（不依赖 onnxruntime.dll）
cargo test

# 带真实 ONNX 模型的端到端测试（把路径换成同时包含 onnxruntime.dll 和 Models/ 的目录）
$env:VOXLOCK_MODELS_DIR = "D:\path\to\dir_with_dll_and_Models"
cargo test --release
```

## 重训高频模型

如果想拿自己的 48 kHz 语料重训 `air_mask.onnx`，步骤写在 [`train_air/README.md`](train_air/README.md)。

## 协议与致谢

- 本仓库的 Rust 插件代码与高频掩码训练代码采用 [MIT License](LICENSE)。
- `Models/enroll.onnx` 与 `Models/chunk_q8_mlp.onnx` 源自 [VoxLock](https://github.com/arbazsiddiqui/voxlock)、[voxlock-distill](https://huggingface.co/YamiSukkehirho/voxlock-distill) 与 [WeSep REAL-TSE](https://github.com/wenet-e2e/wesep)，遵循 Apache-2.0 协议；流式 DSP 管线参考了 SoloVoice AI。完整声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
