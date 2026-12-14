# Fixed-Line Image Fit (V2 Pure CUDA Engine)

将任意宽高比图像拟合为严格固定规则的有序贯穿直线序列 `[rho, theta, R, G, B]`（几何方程 $x\cos\theta + y\sin\theta = \rho$），输出支持**严格纯硬切（`|s| <= width / 2`、无抗锯齿）**的高分辨率矢量级线条参数 `lines.json` 与渲染图像。

---

## 核心特性

1. **零训练纯 CUDA 极速引擎**（`src/renderer.py` + `src/engine/`）：
   - Tile-culled 纯硬切前向、精确硬切颜色线性反传（`HardColorRenderFn`）与软切退火联合精修（`SoftLineRenderFn`）。
   - Sinogram 局部 NMS 批量选线（`radon_batch_nms`）相对逐根选线提速 **11.4×**，`512px` 单图默认配方仅需 **~10–15s**（RTX 5060 8 GB）。
2. **视觉主体焦点加权 + 边际收益早停**：
   - 支持从本地 `models/` 目录加载视觉基础模型（`dinov3_focus` / `dinov3_clean_bg` / `radio_focus` / `dino_b8_focus`，单图跑完即释放显存，批量与视频管道自动缓存复用），也内置免下载的纯 CV 显著性权重 `focus_cv`，将共同主体区 `Focus-PSNR` 提升 **+1.06 至 +1.45 dB**，避免后期线条浪费在纯色边缘背景。
   - `optical_auto` 支持 4 种选参模式（全锁定、锁定 `w/α` 自动早停、锁定 `N` 快速反推 `w*/α*`、全自动 `256px` 代理选参 + 主体早停）。
3. **原生 8K 无损条带导出与低显存高分精修**：
   - 优化结束后可通过 `scale_lines_to_resolution` 与 `hard_render_lines_striped` 无损等比缩放到任意目标分辨率（`7087×4134` 8K 实测 GPU 条带渲染仅 **0.51s–0.62s**）。
   - 当工作分辨率精修的反向检查点超出 `256 MB` 时，`SoftLineRenderFn` 自动启用条带无检查点精确反向传播（余弦相似度 `1.0000000`），`1536px` 精修峰值显存 `< 1.4 GB`。
4. **七槽位插件化架构**：
   - `weight_map`、`background`、`config_resolver`、`initializer`、`stopper`、`losses`、`refiners` 全部注册制解耦，支持通过 `Recipe` 或 CLI 自由替换与横向消融对照（`background` 默认为 `fixed` 纯白底，可按需开启 `--auto-bg`）。

---

## 环境要求与部署

### 环境要求

- **操作系统**：Linux（已实测；CUDA、NVML `libnvidia-ml.so.1` 与 `ffmpeg` 视频管道开箱即用）。
- **GPU 与显存**：必须配备支持 CUDA 的 NVIDIA 显卡，建议显存 **≥ 6 GB**（RTX 5060 8 GB 可流畅运行 `512px` 默认拟合、`1536px` 高分精修及原生 8K 条带渲染）。
- **CUDA 与 CuPy 版本**：[pyproject.toml](pyproject.toml) 默认依赖 `cupy-cuda13x>=14.2`（适配 **CUDA 13.x** 驱动/运行库）与 `torch>=2.7`。如果你的本机环境为 **CUDA 12.x**，安装前请先将 `pyproject.toml` 中的 `cupy-cuda13x` 改为 `cupy-cuda12x`。
- **Python 与包管理器**：`Python >=3.12, <3.15`，推荐使用 [`uv`](https://docs.astral.sh/uv/)。
- **可选系统工具**：`ffmpeg`（仅使用 `fit --video` 导出绘图过程动画，或使用 `pipe` 子命令做视频流重绘时需要；纯单图/批量图片拟合无需安装）。

### 部署步骤（克隆仓库后需要补什么）

本仓库仅包含源码与工程配置，**不包含预训练视觉模型权重、测试图片或输出文件**。克隆后按以下两步即可运行：

1. **安装 Python 依赖与命令行工具**

   ```bash
   git clone https://github.com/RhysZhang1/fixed-line-image-fit.git
   cd fixed-line-image-fit
   # 如本机是 CUDA 12.x，先修改 pyproject.toml 中的 cupy-cuda13x -> cupy-cuda12x
   uv sync
   ```

   安装完成后，`uv run string-fit ...` 或 `.venv/bin/string-fit ...` 即可直接调用 CLI。

2. **补充模型权重（或零下载直接使用纯 CV 模式）**

   代码默认以纯离线模式（`local_files_only=True`）从仓库根目录的 `models/` 读取视觉权重，运行时不会自动联网拉取。部署时二选一即可跑通：

   - **方式 A — 零下载立刻试跑**：无需创建 `models/` 或下载任何权重，命令行传 `--weight-map focus_cv`（或 `uniform`）即可直接使用纯 CV 显著性运行：

     ```bash
     uv run string-fit fit path/to/image.jpg --weight-map focus_cv
     ```

   - **方式 B — 补齐视觉基础模型（推荐）**：在项目根目录创建 `models/`，按下面章节下载任意一个（无需全部下载）语义焦点模型放入对应子目录，即可使用默认 DINOv3 配方或免申请替代模型。

---

## 视觉焦点模型说明与替换指南（DINOv3 及免申请替代模型）

### 1. 默认模型 DINOv3 的说明

- 默认配方（`--weight-map dinov3_focus` 及可选 `--weight-map dinov3_clean_bg`）从 `models/DINOv3/` 加载本地 HuggingFace 模型目录。
- 本项目实测使用的是 **`facebook/dinov3-vitl16-pretrain-lvd1689m`**（ViT-L/16，约 `1.2 GB`）；同系列 `patch_size=16`、含 register tokens 的变体（如 `dinov3-vitb16`、`dinov3-vits16`）同样可直接读取。
- **注意许可门禁（Gated Repo）**：Meta 在 HuggingFace 上对 DINOv3 系列设置了申请审核（需在模型页填写信息并同意 DINOv3 License，不支持匿名直接拉取）。完成申请并执行 `hf auth login` 后再下载到 `models/DINOv3`：

  ```bash
  hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir models/DINOv3
  ```

### 2. 可直接下载 / 免模型的替代方案一览

如果你不想申请 DINOv3 门禁，下面这些内置 `weight_map` 插件全部**开箱即用**，其中 `focus_cv` 完全免模型，`radio_focus` 与 `dino_b8_focus` 均可在 HuggingFace 或官方直链**免申请直接下载**：

| 插件名 (`--weight-map`) | 背后模型 / 算法 | 权限与获取方式 | 默认读取路径 |
| --- | --- | --- | --- |
| `focus_cv` | 纯 CV 边界调色板 + 测地连通显著性 | **无需任何模型文件，零下载即用** | 无 |
| `uniform` | 全图 `1.0` 均匀像素权重 | **无需任何模型文件，零下载即用** | 无 |
| `radio_focus` | NVIDIA **`nvidia/C-RADIOv4-SO400M`**（融合 DINOv3 + SigLIP2 + SAM3 蒸馏） | **HuggingFace 公开免申请直接下载** | `models/RADIO/C-RADIOv4-SO400M/` |
| `dino_b8_focus` | Meta **DINO v1 ViT-B/8**（`328 MB`，Apache-2.0，无 register 门禁） | **官方公开直链免登录下载** | `models/DINO/dino_vitbase8_pretrain.pth` |
| `dinov3_focus` / `dinov3_clean_bg` | Meta **`facebook/dinov3-vitl16-pretrain-lvd1689m`**（`1.2 GB`，默认主体焦点） | 需在 HuggingFace 申请授权后下载 | `models/DINOv3/` |

直接下载命令示例（按需下载其中任意一个即可）：

```bash
# 选项 1：免申请直接下载 NVIDIA C-RADIOv4-SO400M（含 DINOv3 蒸馏特征，推荐公开替代）
hf download nvidia/C-RADIOv4-SO400M --local-dir models/RADIO/C-RADIOv4-SO400M

# 选项 2：官方直链免登录下载 DINO ViT-B/8（仅 328 MB）
mkdir -p models/DINO
curl -L -o models/DINO/dino_vitbase8_pretrain.pth \
  https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth
```

> **关于 `dinov2_perceptual` 损失插件**：常规拟合（`fit` / `pipe`）默认只使用 `charb_mse + sobel_edge`，**不需要**下载 DINOv2。仅当你手动调用实验性感知损失 `dinov2_perceptual` 时，才需从官方公开直链下载 `dinov2_vitb14_reg4_pretrain.pth` 到 `models/DINOv2/`：
> ```bash
> mkdir -p models/DINOv2
> curl -L -o models/DINOv2/dinov2_vitb14_reg4_pretrain.pth \
>   https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth
> ```

按需放好后的本地 `models/` 目录结构如下（仅放你打算用到的模型即可）：

```text
models/
├── DINOv3/                          # dinov3_focus / dinov3_clean_bg（需 HF 申请）
│   ├── config.json
│   ├── model.safetensors
│   └── preprocessor_config.json
├── RADIO/
│   └── C-RADIOv4-SO400M/            # radio_focus（HF 公开免申请）
└── DINO/
    └── dino_vitbase8_pretrain.pth   # dino_b8_focus（官方公开直链）
```

### 3. 怎样更换或扩展不同的模型

1. **命令行直接切换（最常用）**：在 `fit` 或 `pipe` 命令中传入 `--weight-map` 即可：
   ```bash
   # 使用纯 CV 显著性（免模型）
   uv run string-fit fit path/to/image.jpg --weight-map focus_cv --export-native

   # 使用免申请的 C-RADIOv4 模型
   uv run string-fit fit path/to/image.jpg --weight-map radio_focus --export-native

   # 使用轻量 DINO v1 ViT-B/8
   uv run string-fit fit path/to/image.jpg --weight-map dino_b8_focus --export-native
   ```
2. **更换已有模型的本地目录 / 权重文件**：
   - Python 调用时可直接通过 `PluginSpec("dinov3_focus", {"model_dir": "/你的/dinov3-vitb16目录"})` 或 `PluginSpec("dino_b8_focus", {"ckpt_path": "/你的/权重.pth"})` 指定；
   - 或直接修改 [src/engine/plugins/weight_maps.py](src/engine/plugins/weight_maps.py) 中对应函数默认的 `model_dir` / `ckpt_path`。
3. **接入新的视觉模型**：在 [src/engine/plugins/weight_maps.py](src/engine/plugins/weight_maps.py) 参考现有实现新增函数并加上 `@register_weight_map("你的插件名")`，输出 `(H, W)` CUDA `float32` 权重图（可通过 `_semantic_fg_from_patches` + `_compose_weight_map` 一行复用边界显著性与细节增强），即可立刻被 CLI `--weight-map 你的插件名` 识别调用。

---

## 统一命令行工具 (`string-fit` / `src/cli.py`)

已通过 `pyproject.toml` 注册为 `.venv/bin/string-fit`（与 `.venv/bin/python src/cli.py` 等价）。

> **自动输出编号（防误覆盖）**：`fit` 默认写入 `outputs/runs/<图名>/001/`、`002/`…，`compare` 默认写入 `outputs/compare/<图名>/001/`、`002/`…；若显式传入 `--out-dir`、`--out-png` 或 `--out-mp4` 且目标已存在/非空，会自动递增为 `_001`、`_002`…（需要直接覆盖原路径时加 `--overwrite`）。

### 1. 查看全部已注册插件
```bash
.venv/bin/string-fit list-plugins
```

### 2. 单图或文件夹批量拟合（全自动选参 + 结构化输出）
```bash
# 全自动选参、早停并导出 result.png / lines.json / weight_map.png
.venv/bin/string-fit fit example/流萤.jpg

# 批量依次处理文件夹内每张照片（自动复用 DINOv3 模型缓存，输出到 outputs/batch/<文件夹名>/001/ 与 summary.json）
.venv/bin/string-fit fit example/

# 递归扫描子文件夹，并同时等比导出每张图的原生高分辨率成品
.venv/bin/string-fit fit /path/to/photos -r --export-native --preset balanced

# 扁平化纯成图批量导出（不嵌套子目录，不保存 JSON / weight_map / summary，仅在单一目录内为每张图保存一张最终 PNG）
.venv/bin/string-fit fit /path/to/photos --flat --export-native --out-dir outputs/flat_photos

# 画完图后同时在同一输出目录生成绘图过程视频 replay.mp4（默认不生成，可配 --video-frames / --video-fps）
.venv/bin/string-fit fit example/流萤.jpg --video

# 可选：启用平坦留白防污染权重或自适应背景色模块（默认关闭，保持 1,1,1 纯白底）
.venv/bin/string-fit fit example/少偶2.jpg --weight-map dinov3_clean_bg
.venv/bin/string-fit fit example/芙芙.jpg --auto-bg

# 手动指定部分或全部参数，并输出目标长边 4096px
.venv/bin/string-fit fit example/芙宁娜.jpg --width 1.6 --alpha 0.04 --export-long-edge 4096
```

### 3. 多配方横向消融对比
```bash
.venv/bin/string-fit compare example/胡桃.png --recipes uniform focus_cv dinov3_focus dinov3_clean_bg auto
```

### 4. 已保存 `lines.json` 无损高分渲染
```bash
.venv/bin/string-fit export-hires outputs/runs/胡桃/001/lines.json --ref-image example/胡桃.png --out-png outputs/runs/胡桃/001/result_8k.png
# 或按倍率放大
.venv/bin/string-fit export-hires outputs/runs/流萤/001/lines.json --scale 2.0 --out-png outputs/runs/流萤/001/result_2x.png
```

### 5. 纯标准输入输出流式管道 (`pipe`，配合外部 `ffmpeg` 处理视频帧)
`pipe` 子命令从 `stdin` 逐帧读取 PPM (`P6`/`P5`) 或 `raw24` 帧流，全部日志输出到 `stderr`、不落盘任何 JSON 或权重图，算完后直接向 `stdout` 输出最终图像帧（指定 `--export-native` 返回原视频分辨率，未指定则默认返回 `--work-size` 缩放分辨率）。当相邻帧 L1 均值变化低于 `--scene-cut`（默认 `0.08`）时自动继承上一帧线条热启动微调（`--warm-reseed` 默认重投 `12%`），变化超过阈值或切镜时自动全量重算；静止重复帧（`< --static-eps`）直接复用上一帧输出：

```bash
# 1. 原生分辨率视频拟合 + 保留原音轨（推荐 PPM 管道，自动识别分辨率）
ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \
  | uv run string-fit pipe --export-native --auto-bg --preset balanced \
  | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - -i input.mp4 \
      -map 0:v:0 -map 1:a? -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" \
      -c:v libx264 -pix_fmt yuv420p -c:a copy output.mp4

# 2. 快速预览（不加 --export-native 时直接输出 --work-size 工作分辨率帧）
ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \
  | uv run string-fit pipe --work-size 512 --preset fast \
  | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - \
      -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -c:v libx264 -pix_fmt yuv420p preview.mp4

# 3. 禁用帧间热启动，强制逐帧独立全量重算（--scene-cut 0）
ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \
  | uv run string-fit pipe --scene-cut 0 --export-native \
  | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - -c:v libx264 -pix_fmt yuv420p out.mp4

# 4. 帧间自动避让其他高负载 GPU 进程（默认关闭，开启后无竞争时零开销全速，高算力时帧间暂停，高显存才卸载至内存，释放后自动恢复）
ffmpeg -i input.mp4 -f image2pipe -vcodec ppm - \
  | uv run string-fit pipe --export-native --gpu-yield --gpu-yield-util 35 --gpu-yield-vram 0.45 \
  | ffmpeg -y -f image2pipe -vcodec ppm -framerate 24 -i - -i input.mp4 \
      -map 0:v:0 -map 1:a? -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" \
      -c:v libx264 -pix_fmt yuv420p -c:a copy output.mp4

# 5. 裸 RGB24 流模式（需手动用 --in-size 指定输入宽高）
ffmpeg -i input.mp4 -f rawvideo -pix_fmt rgb24 - \
  | uv run string-fit pipe --pipe-format raw24 --in-size 1280x720 --export-native \
  | ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - -c:v libx264 -pix_fmt yuv420p out.mp4
```

详细参数说明见 `.venv/bin/string-fit pipe --help`。其中 `--gpu-yield` 可选参数包括 `--gpu-yield-util`（默认 `35.0`% 触发帧间暂停）、`--gpu-yield-vram`（默认 `0.45`，`<=1.0` 为总显存占比、`>1.0` 为 MiB，其他进程超限才把模型和上一帧状态卸载到内存）、`--gpu-yield-poll`（默认 `2.0s`）和 `--gpu-yield-cooldown`（默认 `4.0s` 冷却后自动恢复）。

---

## 阶段实测摘要

- **Phase 1 (`radon_batch_nms`)**：选线耗时压缩 **11.36×–11.39×**，`流萤.jpg` `10.60s`（PSNR **19.91 dB** / SSIM **0.5995**）。
- **Phase 2 (`P2_2_reseed`)**：`soft_joint(180) + dead_line_reseed(0.10) + soft_joint(120) + hard_color(150)` 将 `流萤.jpg` 提升至 PSNR **20.04 dB** / SSIM **0.6000**（`10.92s`）。
- **Phase 3 (`dinov3_focus`)**：主体加权后 `Focus-PSNR` 提升 **+1.06 至 +1.45 dB**。
- **Phase 4 (`optical_auto` + `marginal_gain`)**：`M3_full_auto` 在 `512px` 上选参 + 拟合总耗时 **14.0–15.8s**，`lines.json` 纯硬切重绘误差 `0.000e+00`。
- **Phase 5 (原生 8K `7087×4134`)**：`512px -> 8K`（`N=21,008`）拟合 `11.70s` + 8K GPU 渲染 **0.51s**；`1536px -> 8K`（`N=26,000`）拟合 `66.82s` + 8K GPU 渲染 **0.62s**。
- **Phase 6 (确定性 `exact_mse` 重投 + 可选 `background` 模块)**：修复 `weight_maps.py` 随机 `pca_lowrank` 为确定性 SVD（`max_abs_diff=0.00e+00`）；`exact_mse` 留一法剪枝 + 窄退火（`tau=0.09w->0.035w`）全面提升全图/主体 PSNR 与 SSIM 并略提速（`11.03s -> 10.83s`）；新增默认关闭的可选 `background` 插件槽位（`--auto-bg` 在暗图 `芙芙.jpg` 上 `N=20k` 提升 **+0.61 dB**、`SSIM +0.0182`，全自动模式节省 **20% 线条数** 与 **33% 耗时**）。

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE) for details.
