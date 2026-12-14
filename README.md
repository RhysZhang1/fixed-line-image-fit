# Fixed-Line Image Fit (V2 Pure CUDA Engine)

将任意宽高比图像拟合为严格固定规则的有序贯穿直线序列 `[rho, theta, R, G, B]`（几何方程 $x\cos\theta + y\sin\theta = \rho$），输出支持**严格纯硬切（`|s| <= width / 2`、无抗锯齿）**的高分辨率矢量级线条参数 `lines.json` 与渲染图像。

---

## 核心特性

1. **零训练纯 CUDA 极速引擎**（`src/renderer.py` + `src/engine/`）：
   - Tile-culled 纯硬切前向、精确硬切颜色线性反传（`HardColorRenderFn`）与软切退火联合精修（`SoftLineRenderFn`）。
   - Sinogram 局部 NMS 批量选线（`radon_batch_nms`）相对逐根选线提速 **11.4×**，`512px` 单图默认配方仅需 **~10–15s**（RTX 5060 8 GB）。
2. **DINOv3 主体视觉焦点加权 + 边际收益早停**：
   - 支持直接复用本地 `models/` 软链接加载 `dinov3_focus` / `radio_focus`（跑 1 次即释放显存），将共同主体区 `Focus-PSNR` 提升 **+1.06 至 +1.45 dB**，避免后期线条浪费在纯色边缘背景。
   - `optical_auto` 支持 4 种选参模式（全锁定、锁定 `w/α` 自动早停、锁定 `N` 快速反推 `w*/α*`、全自动 `256px` 代理选参 + 主体早停）。
3. **原生 8K 无损条带导出与低显存高分精修**：
   - 优化结束后可通过 `scale_lines_to_resolution` 与 `hard_render_lines_striped` 无损等比缩放到任意目标分辨率（`7087×4134` 8K 实测 GPU 条带渲染仅 **0.51s–0.62s**）。
   - 当工作分辨率精修的反向检查点超出 `256 MB` 时，`SoftLineRenderFn` 自动启用条带无检查点精确反向传播（余弦相似度 `1.0000000`），`1536px` 精修峰值显存 `< 1.4 GB`。
4. **七槽位插件化架构**：
   - `weight_map`、`background`、`config_resolver`、`initializer`、`stopper`、`losses`、`refiners` 全部注册制解耦，支持通过 `Recipe` 或 CLI 自由替换与横向消融对照（`background` 默认为 `fixed` 纯白底，可按需开启 `--auto-bg`）。

---

## 环境安装

使用 `uv` 管理 Python 环境（`.venv`）：

```bash
uv sync
```

本地基础视觉模型目录可通过软链接 `models -> /path/to/your/models` 零拷贝挂载（放置 DINOv3 / DINOv2 / RADIO 等权重，`models` 已被 `.gitignore` 忽略）。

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
