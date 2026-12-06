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
4. **六槽位插件化架构**：
   - `weight_map`、`config_resolver`、`initializer`、`stopper`、`losses`、`refiners` 全部注册制解耦，支持通过 `Recipe` 或 CLI 自由替换与横向消融对照。

---

## 环境安装

使用 `uv` 管理 Python 环境（`.venv`）：

```bash
uv sync
```

本地基础视觉模型目录通过软链接 `models -> /home/rhys/Desktop/other/论文组/零通异检/基础模型` 零拷贝挂载。

---

## 统一命令行工具 (`src/cli.py`)

> **自动输出编号（防误覆盖）**：`fit` 默认写入 `outputs/runs/<图名>/001/`、`002/`…，`compare` 默认写入 `outputs/compare/<图名>/001/`、`002/`…；若显式传入 `--out-dir`、`--out-png` 或 `--out-mp4` 且目标已存在/非空，会自动递增为 `_001`、`_002`…（需要直接覆盖原路径时加 `--overwrite`）。

### 1. 查看全部已注册插件
```bash
.venv/bin/python src/cli.py list-plugins
```

### 2. 单图或文件夹批量拟合（全自动选参 + 结构化输出）
```bash
# 全自动选参、早停并导出 result.png / lines.json / weight_map.png
.venv/bin/python src/cli.py fit example/流萤.jpg

# 批量依次处理文件夹内每张照片（自动输出到 outputs/batch/<文件夹名>/001/<序号_图名>/ 与 summary.json）
.venv/bin/python src/cli.py fit example/

# 递归扫描子文件夹，并同时等比导出每张图的原生高分辨率成品
.venv/bin/python src/cli.py fit /path/to/photos -r --export-native --preset balanced

# 手动指定部分或全部参数，并输出目标长边 4096px
.venv/bin/python src/cli.py fit example/芙宁娜.jpg --width 1.6 --alpha 0.04 --export-long-edge 4096
```

### 3. 多配方横向消融对比
```bash
.venv/bin/python src/cli.py compare example/胡桃.png --recipes uniform focus_cv dinov3_focus auto
```

### 4. 已保存 `lines.json` 无损高分渲染
```bash
.venv/bin/python src/cli.py export-hires outputs/runs/胡桃/001/lines.json --ref-image example/胡桃.png --out-png outputs/runs/胡桃/001/result_8k.png
# 或按倍率放大
.venv/bin/python src/cli.py export-hires outputs/runs/流萤/001/lines.json --scale 2.0 --out-png outputs/runs/流萤/001/result_2x.png
```

### 5. 可选离线绘图过程回放（默认不生成视频）
```bash
.venv/bin/python src/cli.py replay outputs/runs/流萤/001/lines.json --out-mp4 outputs/runs/流萤/001/replay.mp4
```

---

## 阶段实测摘要

- **Phase 1 (`radon_batch_nms`)**：选线耗时压缩 **11.36×–11.39×**，`流萤.jpg` `10.60s`（PSNR **19.91 dB** / SSIM **0.5995**）。
- **Phase 2 (`P2_2_reseed`)**：`soft_joint(180) + dead_line_reseed(0.10) + soft_joint(120) + hard_color(150)` 将 `流萤.jpg` 提升至 PSNR **20.04 dB** / SSIM **0.6000**（`10.92s`）。
- **Phase 3 (`dinov3_focus`)**：主体加权后 `Focus-PSNR` 提升 **+1.06 至 +1.45 dB**。
- **Phase 4 (`optical_auto` + `marginal_gain`)**：`M3_full_auto` 在 `512px` 上选参 + 拟合总耗时 **14.0–15.8s**，`lines.json` 纯硬切重绘误差 `0.000e+00`。
- **Phase 5 (原生 8K `7087×4134`)**：`512px -> 8K`（`N=21,008`）拟合 `11.70s` + 8K GPU 渲染 **0.51s**；`1536px -> 8K`（`N=26,000`）拟合 `66.82s` + 8K GPU 渲染 **0.62s**。
