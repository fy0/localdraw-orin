# LocalDraw Orin

> Headless image generation core & lightweight offline drawing studio optimized for **Jetson Orin (`sm_87`)** — also compatible with desktop NVIDIA GPUs (`sm_89` / standard CUDA FP16 fallback).

面向 **Jetson Orin / Linux 边缘板端（SM87）** 与 **本机 NVIDIA GPU** 的轻量无头图像生成核心服务，内置零编译依赖的离线绘图页面。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ui-dark.png">
  <img alt="LocalDraw Orin 轻量画室界面预览" src="docs/ui-light.png" width="100%">
</picture>

<details>
<summary>查看浅色 / 深色双主题截图</summary>

| 浅色模式 | 深色模式 |
|---|---|
| ![浅色模式](docs/ui-light.png) | ![深色模式](docs/ui-dark.png) |

</details>

仅聚焦 **MOSS SFT** 与 **Anima** 两套主流开源文生图模型，提供独立受控推理子进程、SM87/SM89 自定义 INT8 ConvRot CUDA 算子、Spectrum28 隐藏态预测、按内存自适应分块 VAE 解码与简洁的 HTTP API。

## 特性概览

- **零额外 Web 依赖的监督主进程**：`core/server.py` 仅使用 Python 标准库，启动时不导入 PyTorch/CUDA；收到首次 `/generate` 请求才拉起独立 CUDA 推理子进程，并支持一键释放（`/free`）与即时中止（`/interrupt`）。
- **板端与桌面双向兼容**：自动识别 Jetson Orin 统一内存（`/proc/meminfo`）与桌面独显（NVML / Windows `psapi`），支持板端安全内存阈值保护（`LOCALDRAW_MIN_FREE_GIB`）和按内存自动切换分块 VAE（`LOCALDRAW_VAE_MODE=auto|full|tiled`）。
- **自定义算子与采样加速**：
  - `core/tcx/`：面向 SM87（Orin）与 SM89（Ada）的 INT8 ConvRot 旋转量化与 TensorCore `mma.sync` GEMM 算子，**已内置离线预编译的 `.cubin` 二进制（`core/tcx/cubins/`，CUDA 11.8 ABI，零 register spill，兼容 JetPack 6 / CUDA 12.x / 13.x 驱动）**，部署到板端直接加载无需二次编译或安装 NVRTC；源码校验不一致时自动回退 NVRTC 或 FP16 路径（`LOCALDRAW_TCX_DISABLE=1` 可关闭，`LOCALDRAW_TCX_JIT=1` 可强制实时编译）。
  - `core/spectrum28.py`：面向 28 步 Euler 采样的 Chebyshev + 线性混合隐藏态预测器（`safe` / `speed` 两档），同时支持 MOSS SFT（2B）与 Anima。
  - `core/moss_adapter.py`：内置 MOSS Mini 逐 token 线性投影适配器，无需额外安装 ComfyUI 自定义节点即可使用 Qwen3.5 0.8B / 2B 轻量编码器。
- **内置轻量离线绘图页面**：`web/` 为纯原生 HTML/CSS/JS，无外部字体或 CDN，支持浅/深色切换、实时步骤进度条、画幅预设、种子锁定、参数复用与浏览器本地 IndexedDB 会话作品记录。

## 支持的模型与下载链接

本仓库不包含模型权重。请将下载的文件放入模型根目录（通过 `LOCALDRAW_MODELS_DIR` 或 `config.json` 的 `models_dir` 指定，默认探测 `./models`、`~/LocalDrawModels`、`<ComfyUI>/models`、` /opt/sd-models`）：

```text
<models_dir>/
├── diffusion_models/
├── text_encoders/
├── vae/
├── loras/
└── moss_encoder_adapters/
```

### 1. MOSS SFT (`model: "moss"`)

支持中英文自然语言与复杂文字排版，提供 4 步 LoRA 加速（可选）、2B 编码器 28S 预测及 16 / 25 / 28 步原生采样。

| 组件 | 推荐文件名 | 放置子目录 | 下载地址 |
|---|---|---|---|
| **DiT 主模型（必选）** | `moss_image_sft_int8_convrot.safetensors`（或 `moss_image_sft_bf16.safetensors`） | `diffusion_models/` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)（官方源：[OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)） |
| **VAE（必选）** | `flux2-vae.safetensors`（或 `flux2-vae_small.safetensors`） | `vae/` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |
| **Mini 编码器 0.8B / 2B（推荐板端）** | `qwen3.5-0.8b-int8.safetensors`、`qwen3.5-2b-int8.safetensors` | `text_encoders/` | [cyberlangke/moss-image-mini-encoder](https://huggingface.co/cyberlangke/moss-image-mini-encoder) (`weights/`) |
| **Mini 投影适配器（配 0.8B / 2B）** | `qwen3.5-0.8b/int8_linear.safetensors`（或重命名为 `0.8b.safetensors`）<br>`qwen3.5-2b/int8_linear.safetensors`（或重命名为 `2b.safetensors`） | `moss_encoder_adapters/` | [cyberlangke/moss-image-mini-encoder](https://huggingface.co/cyberlangke/moss-image-mini-encoder) |
| **9B 原生编码器（可选，高显存）** | `qwen3.5_9b_int8_convrot.safetensors`（或 `qwen3.5_9b_w4a8_gptq.safetensors`） | `text_encoders/` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |
| **4 步蒸馏加速 LoRA（可选）** | `moss_sft_4step_rank_64_lora.safetensors` | `loras/` | [lvladikov/MOSS-SFT-Distill-4step-LoRA](https://huggingface.co/lvladikov/MOSS-SFT-Distill-4step-LoRA) |

> 提示：至少放入 0.8B / 2B / 9B 中任意一套文本编码器即可启用 `moss`；未放置 4 步 LoRA 时仍可正常使用 16 / 25 / 28 步原生与 28S 档位。

### 2. Anima (`model: "anima"`)

2B 参数插画/二次元向模型，使用 Qwen3 0.6B 文本编码器，支持 16 / 20 / 28 步 Euler / simple 采样、Spectrum28（`safe` / `speed`）以及 Orin SM87 INT8 ConvRot 加速算子。

| 组件 | 推荐文件名 | 放置子目录 | 下载地址 |
|---|---|---|---|
| **DiT 主模型 · INT8 ConvRot（推荐板端/低显存）** | `anima-aesthetic-v1.1-int8convrot.safetensors` | `diffusion_models/` | [Bedovyy/Anima-INT8](https://huggingface.co/Bedovyy/Anima-INT8) |
| **DiT 主模型 · 原版（可选替代）** | `anima-aesthetic-v1.1.safetensors`（或 `anima-base-v1.0.safetensors`） | `diffusion_models/` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) (`split_files/diffusion_models/`) |
| **文本编码器（必选）** | `qwen_3_06b_base.safetensors` | `text_encoders/` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) (`split_files/text_encoders/`) |
| **VAE（必选）** | `qwen_image_vae.safetensors` | `vae/` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) (`split_files/vae/`) |

## 目录结构

```text
localdraw-orin/
├── core/
│   ├── server.py          # HTTP 监督主进程（API + 静态页托管 + 鉴权）
│   ├── worker.py          # 独立受控 CUDA 推理子进程与 MOSS SFT 管线
│   ├── anima_runtime.py   # Anima 运行时（逐层流式加载 / SM87 TCX / Spectrum28 / 自动分块 VAE）
│   ├── moss_adapter.py    # 内置 MOSS Mini 投影适配器
│   ├── spectrum28.py      # 28 步 Chebyshev + 线性隐藏态预测器
│   ├── memory.py          # 跨平台内存与显存遥测（Orin 统一内存 / Linux / Windows）
│   ├── settings.py        # 路径探测、配置加载与请求参数校验
│   └── tcx/               # SM87 / SM89 INT8 ConvRot CUDA 算子源码与预编译 cubins/
├── web/                   # 简易离线绘图页面（纯 HTML/CSS/JS）
├── deploy/
│   ├── start-board.sh     # Linux / Orin 板端启动脚本
│   ├── localdraw-orin.service # systemd 服务模板
│   └── start-win.cmd      # Windows 启动脚本
├── tests/
│   └── test_service.py    # 隔离假子进程回环合约测试（无需 GPU）
├── config.example.json    # 可选配置模板
├── requirements.txt       # 推理子进程依赖参考
├── LICENSE                # MITNC-1.0 (LicenseRef-MITNC-1.0)
└── NOTICE                 # 第三方组件许可声明
```

## 快速开始

### 环境准备

推理子进程复用标准 **ComfyUI** 代码库（需包含 MOSS-Image 与 Anima 模型定义及 `comfy-kitchen`）。核心运行依赖见 [requirements.txt](requirements.txt)。

复制配置模板并填写你的本地路径（`config.json` 已加入 `.gitignore`）：

```bash
cp config.example.json config.json
```

### Linux / Jetson Orin 板端启动

```bash
chmod +x deploy/start-board.sh
LOCALDRAW_COMFY_DIR=/path/to/ComfyUI \
LOCALDRAW_MODELS_DIR=/path/to/models \
./deploy/start-board.sh --host 0.0.0.0 --port 18257
```

浏览器访问 `http://<设备IP>:18257/` 即可打开绘图页面。如需常驻后台，可按需修改并安装 `deploy/localdraw-orin.service`。

### Windows 启动

```powershell
set LOCALDRAW_COMFY_DIR=C:\path\to\ComfyUI
set LOCALDRAW_MODELS_DIR=C:\path\to\models
deploy\start-win.cmd --host 127.0.0.1 --port 18257
```

浏览器访问 `http://127.0.0.1:18257/`。

## 配置项（环境变量或 `config.json`）

| 环境变量 | `config.json` 键 | 说明 |
|---|---|---|
| `LOCALDRAW_HOST` | `host` | 监听地址（默认 `127.0.0.1`，局域网请设为 `0.0.0.0`） |
| `LOCALDRAW_PORT` | `port` | 监听端口（默认 `18257`） |
| `LOCALDRAW_COMFY_DIR` | `comfy_dir` | ComfyUI 源码目录 |
| `LOCALDRAW_MODELS_DIR` | `models_dir` | 模型权重根目录 |
| `LOCALDRAW_MOSS_DIR` | `moss_dir` | 可选 MOSS 权重附加搜索目录 |
| `LOCALDRAW_ADAPTER_DIR` | `adapter_dir` | MOSS Mini 投影适配器目录 |
| `LOCALDRAW_MOSS_DIT` | `moss_dit` | 可选显式指定 MOSS SFT DiT 文件路径 |
| `LOCALDRAW_MOSS_TE_9B` | `moss_te_9b` | 可选显式指定 MOSS 9B 编码器路径 |
| `LOCALDRAW_ANIMA_DIT` | `anima_dit` | 可选显式指定 Anima DiT 文件路径 |
| `LOCALDRAW_VAE_MODE` | `vae_mode` | `auto`（板端按内存自动分块） / `full` / `tiled` |
| `LOCALDRAW_MIN_FREE_GIB` | `min_free_gib` | 内存保护下限 GiB（`0` 为仅监控，板端建议 `2.2`） |
| `LOCALDRAW_API_KEY` | `api_key` | 可选访问密钥（校验 `X-LocalDraw-Key` 或 `Authorization: Bearer`） |
| `LOCALDRAW_ALLOW_IPS` | `allow_ips` | 可选逗号分隔的局域网来源 IP 白名单 |
| `LOCALDRAW_TCX_DISABLE` | — | 设为 `1` 时禁用自定义算子，走标准 FP16/CK 路径 |
| `LOCALDRAW_TCX_JIT` | — | 设为 `1` 时忽略预编译 `.cubin`，强制通过 NVRTC 实时编译（修改 `.cu` 后也可用 `python -B core/tcx/precompile.py` 重新打包） |

## HTTP API

- `GET /` / `GET /draw`：内置简易绘图页面（启动加 `--no-web` 可关闭）。
- `GET /health`：返回服务状态、可用模型与编码器、当前常驻模型、实时生成进度（`progress`）与内存/显存遥测。
- `POST /generate`：同步生成图像并返回 `image/png`，响应头附带 `X-Seed`、`X-Model`、`X-Timing`。
- `POST /free`：空闲时释放常驻子进程（忙碌时返回 `409`）。
- `POST /interrupt`：立即中止当前生图并释放子进程。

请求示例：

```json
{"model": "moss", "encoder": "2b", "prompt": "晨光下的白瓷茶壶与木桌", "width": 768, "height": 896, "steps": 28, "cfg": 3, "sampler": "euler", "lora": false, "spectrum": true, "spectrum_mode": "safe"}
```

```json
{"model": "anima", "prompt": "1girl, sunlit library, warm afternoon light, detailed illustration", "negative_prompt": "lowres, blurry", "width": 832, "height": 1216, "steps": 28, "cfg": 4, "spectrum": true, "spectrum_mode": "speed"}
```

## 测试（无需 GPU）

```bash
python -B -m unittest discover -s tests -v
```

## 许可协议

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`），第三方适配组件（如 `core/moss_adapter.py`）的原始许可与归属声明见 [NOTICE](NOTICE)。
