# Fixed-Line Image Fit (V2 引擎与六阶段演进规划)

## 1. 核心目标与严格绘制规则

将一张任意宽高比的参考图像拟合为有序的固定规则贯穿直线序列：

- **线条参数（严格 5 参数）**：`[rho, theta, R, G, B]`
  - 几何方程：$x\cos\theta + y\sin\theta = \rho$，其中 $\theta \in [0, \pi)$，$R, G, B \in [0, 1]$，线条必须贯穿整个画布。
- **渲染规则（严格纯硬切）**：
  - 像素中心距直线距离 $d = |x\cos\theta + y\sin\theta - \rho| \le w / 2$ 时覆盖率为 `1.0`，否则为 `0.0`（无抗锯齿羽化）。
  - 固定线宽 `w` 与固定不透明度 `alpha`，默认背景为纯白 `(1, 1, 1)`，严格按顺序进行 FP32 Alpha 合成：
    `C_next = (1 - alpha * m) * C + (alpha * m) * RGB`。

---

## 2. 为什么放弃神经网络、聚焦纯 CUDA 优化引擎

### V1 实测基准（RTX 5060 8 GB，长边 `512px`，纯硬切 + 白底）
- 渲染与梯度引擎（`src/renderer.py`）：自定义 CuPy/CUDA Tile-culled 算子，`20,000` 根线前向+反向仅需 `24.93 ms`，梯度与 PyTorch 参考实现余弦相似度 `1.0000000`。
- 最佳画质实测：
  - `流萤.jpg` (`350×512`):
    - `w=1.6, α=0.04, N=20,000` (`WarmOpt`): PSNR **19.91 dB** / SSIM **0.6000** / L1 **0.0684** / EdgeL1 **0.0825**（耗时 `32.5s`）
    - `w=1.0, α=0.03, N=30,000` (`WarmOpt`): PSNR **19.55 dB** / SSIM **0.6041** / L1 **0.0726** / EdgeL1 **0.0781**（耗时 `29.2s`）
  - `芙宁娜.jpg` (`307×512`):
    - `w=1.6, α=0.04, N=20,000` (`WarmOpt`): PSNR **19.30 dB** / SSIM **0.5822** / L1 **0.0806** / EdgeL1 **0.0917**（耗时 `23.7s`）
- **决策原因**：
  1. 纯自监督神经网络从零学贯穿直线容易掉进局部极小值，而教师蒸馏需要离线生成大量路线数据（数天算力），且理论上限仍被单图优化锁死。
  2. 纯 CUDA 优化引擎零训练成本、零泛化退化、天然支持任意（含非最优）用户参数组合与全自动选参，并且提速后单图耗时可压缩到 `10s` 左右。

---

## 3. V2 插件化架构（`src/engine/`）

为便于独立开关、替换和定量对比消融实验，将流水线拆分为正交插件槽位（含可选 `background` 槽位），由 `Recipe` 统一编排：

| 槽位 | 职责 | 规划插件 |
|---|---|---|
| `weight_map` | 生成视觉焦点权重图 $W(H, W)$ | `uniform`、`focus_cv`、`dinov3_focus`、`dinov3_clean_bg`、`radio_focus`、`dino_b8_focus`、`custom_mask` |
| `background` | 解析初始底色（默认 `fixed` 关闭自适应） | `fixed`、`median`、`adaptive` |
| `config_resolver` | 补全留空的 `(w, alpha, N)` | `fixed`、`optical_auto` |
| `initializer` | 生成初始有序线条 | `radon_exact`、`radon_batch_nms`、`radon_batch_nms_subpixel`、`radon_fine`、`inherit`、`random` |
| `stopper` | 控制何处自动停止 | `fixed_n`、`marginal_gain`、`auto` |
| `losses` | 精修阶段可组合加权损失 | `charb_mse`、`sobel_edge`、`oklab_color`、`dinov2_perceptual` |
| `refiners` | 可串联的后段全局精修器 | `none`、`soft_joint`、`hard_color`、`dead_line_reseed`、`layer_reorder` |

---

## 4. 六阶段开发路线图

### Phase 1：插件化 V2 引擎骨架 + 批量选线加速（已完成）
- 搭建 `src/engine/` 6 槽位插件注册表、运行管线与多配方消融对比工具。
- 升级 Radon CUDA 内核（原生支持像素权重图 `target4.w`、GPU 归约 argmax、Sinogram 局部 NMS 批量选线 `radon_batch_nms`）。
- **实测结果**：`R2_batch_nms` 相对逐根精确选线提速 **11.36×–11.39×**（`流萤.jpg` `10.60s`，PSNR **19.91 dB** / SSIM **0.5995**；`芙宁娜.jpg` `9.83s`，PSNR **19.31 dB** / SSIM **0.5840**）。

### Phase 2：纯硬切精确颜色求解器 + 死线重投 + 色彩损失（已完成）
- 实现 `hard_color` Refiner（`hard_color_backward_kernel`）、`dead_line_reseed` Refiner 与 `oklab_color` Loss。
- **实测结果**：`P2_2_reseed`（`soft_joint(180) + dead_line_reseed(0.10) + soft_joint(120) + hard_color(150)`）成为画质/速度冠军：`流萤.jpg` PSNR **20.04 dB** / SSIM **0.6000**（`10.92s`），`芙宁娜.jpg` PSNR **19.46 dB** / SSIM **0.5868**（`10.21s`），`1px` 超细线 PSNR **19.69 dB** / SSIM **0.6030**（`14.32s`）。`oklab_color` 实测略掉指标，不纳入默认配方。

### Phase 3：主体视觉焦点权重图（已完成）
- 通过工作区软链接 `models/` 直接复用本地基础模型：实现 `focus_cv`、`dinov3_focus`、`radio_focus`、`dino_b8_focus` 与 `dinov2_perceptual`（跑 1 次即释放显存）。
- **实测结果**：`dinov3_focus`（`~0.26s`）与 `radio_focus`（`~0.28s`）显著改善主体聚焦效果，共同主体区 `Focus-PSNR` 提升 **+1.06 至 +1.45 dB**（`流萤` `18.69 -> 19.75 dB`，`芙宁娜` `19.37 -> 20.82 dB`，`胡桃` `20.30 -> 21.41 dB`），选定 `dinov3_focus` 作为默认主体权重插件；`dinov2_perceptual` 拖慢速度且降质，不纳入默认配方。

### Phase 4：三模式自动选参 + 主体加权早停 + 结构化导出（已完成）
- `marginal_gain` & `auto` Stopper：监控主体加权 `Focus-PSNR` 边际收益，连续低收益自动止步于拐点 $N^*$（仅当用户未锁定 `N` 时生效）。
- `optical_auto` ConfigResolver：统一支持 4 种参数组合——全锁定、锁定 `(w, α)` + `N=None` 自动早停、锁定 `N` + `256px` 试探选 `(w*, α*)`、全留空 `256px` 代理试探选 `(w*, α*)` + 主体早停。
- 默认每次运行保存完整线条参数 `lines.json` 与 `result.png`（若有非均匀权重则附带 `weight_map.png`），**默认不生成 `.mp4` 视频**。

### Phase 5：原生 8K 高分辨率条带渲染 + 低显存高分精修 + 统一 CLI（已完成）
- **CUDA 条带低显存渲染与精确反向传播**（`src/renderer.py`）：
  - `hard_render_lines_striped`、`scale_lines_to_resolution` 与自动分条带无额外检查点显存的 `SoftLineRenderFn`（超出 `256 MB` 阈值自动按条带重算前向与反向）：单元测试 `max_uint8_diff=0`，条带反向余弦相似度 `1.0000000`。
- **原生 8K（`胡桃.png` `7087×4134`）实测**：
  - `512px -> 8K`：`N=21,008`，工作分辨率拟合 `11.70s`，8K 纯硬切 GPU 条带渲染仅 **0.51s**（PNG 编码写盘 `7.88s`），矢量等比缩放线宽 `22.13px`，对比 `512px` 双三次放大清晰无模糊且无条带接缝。
  - `1536px -> 8K`：`N=26,000`，`1536×896` 拟合 `66.82s`（含 `dinov3_focus` 峰值显存 `1364.4 MB`，8 GB 显卡余量充足），8K GPU 渲染 **0.62s**（PNG 保存 `6.73s`），线宽精细度翻倍（`11.07px`）。
- **统一 CLI 入口（[src/cli.py](src/cli.py)）**：提供 `fit`（支持单图与文件夹批量顺序处理、`--recursive`、`--fail-fast`、`--export-native` / `--export-long-edge`、`--video` 可选生成同目录过程回放视频）、`compare`（同样支持 `--video`）、`export-hires` 与 `list-plugins` 四个子命令。

### Phase 6：代码解耦归档、自适应背景色插件与算法上限消融（已完成）
- **工程整理与边界修复**：
  - 抽离几何编解码原语至 `src/engine/geometry.py` 切断 V2 对 V1 的反向依赖；将 `legacy_v1/` 与 Phase 1–6 历史验收脚本统一归档至 `history/`（附 `history/README.md`），在 `pyproject.toml` 注册 `string-fit` 可编辑 CLI 入口。
  - 将 `src/engine/plugins/weight_maps.py` 中的随机 `torch.pca_lowrank` 替换为确定性 `torch.linalg.svd`（重复调用 `max_abs_diff = 0.00e+00`）。
  - 补齐 `HardColorRenderFn` 条带分块（`_MAX_HARD_COLOR_BYTES`）、`scale_lines_to_resolution` 非等比线宽告警、批处理 `weight_map_model_cache` 复用，以及 `export.py` 目录/奇数补边边界修复。
- **可选 `background` 背景色插件模块（`src/engine/plugins/backgrounds.py`，默认 `fixed` 关闭）**：
  - 默认严格保持纯白底 `(1, 1, 1)`，仅在显式传入 `--auto-bg`、`--background adaptive` 或 `--bg auto` 时启用（主簇加权 K-means + L1 几何中位数兜底 + 精修期有界漂移 `±0.06` 微调）。
  - **暗调图实测（`芙芙.jpg`，均亮 `0.197`）**：
    - `N=20,000`：`All-PSNR` **25.78 -> 26.39 dB (+0.61 dB)**、`Subj-PSNR` **24.47 -> 24.68 dB (+0.21 dB)**、`SSIM` **0.7078 -> 0.7260 (+0.0182)**，消除暗背景边缘白雾；
    - 全自动选参早停：`adaptive` 收敛于 **`N=28,000` (`16.04s`)** vs `fixed_white` **`N=35,008` (`23.85s`)**，节省 **20% 线条数** 与 **33% 耗时**。
- **确定性严格白底算法消融（`history/phase_benchmarks/run_phase6_bench.py`，`流萤`/`芙宁娜`/`少偶2` 三图均值）**：
  - **`exact_mse` 留一法死线重投 + 温火精修（已合入默认 `balanced`/`quality` 配方）**：新增 CUDA 内核 `line_exact_utility_kernel`（单线删除误差测试 `max_abs_err = 2.38e-6`）替换启发式 L1 剪枝，并将重投后 `soft_joint` 退火收窄为 `tau=0.09w -> 0.035w`。三图均值：`All-PSNR` **19.81 -> 19.87 dB (+0.07 dB)**、`Subj-PSNR` **20.12 -> 20.17 dB (+0.05 dB)**、`SSIM` **0.5872 -> 0.5884**、`EdgeL1` **0.0914 -> 0.0912**、耗时 **11.03s -> 10.83s**。
  - **其余可选工程能力（`src/cli.py`，均默认不影响原有行为）**：
  - `fit --flat`：文件夹批量拟合时可选扁平输出，取消多层编号子目录并丢弃 JSON/权重图/汇总，每个输入图仅在目标文件夹保留一张 `<stem>.png`。
  - `string-fit pipe`：纯 `stdin -> stdout` 二进制帧流子命令（支持 `ppm`/`raw24`、`--export-native`、`--scene-cut` 切镜检测与帧间 `inherit` 热启动微调、静止帧复用、日志全走 `stderr`），不内置调用 `ffmpeg`，配合外部 `ffmpeg` 管道即可实现流式视频重绘。
  - **其余可选插件（按消融原则保留为可选插件、不改默认）**：
    - `dinov3_clean_bg`（+`exact_mse`）：`All-PSNR` **19.91 dB (+0.10 dB)**、`FlatBg-PSNR` **23.81 dB (+0.84 dB)**、`SSIM` **0.5925 (+0.0053)**、`Subj-PSNR` `20.15 dB`（相对 `dinov3_focus + exact_mse` `20.17 dB` 略低 `0.02 dB`，保留为 `--weight-map dinov3_clean_bg` 可选开关）。
    - `radon_fine`（自适应细网格 + 亚像素）：三图均值 `All-PSNR` `19.80 dB`、耗时 `12.75s`，保留为可选 `--initializer radon_fine`。
    - `layer_reorder`（Z-order 重排）：实测破坏已协同收敛的颜色抵消，不纳入默认配方（仅作实验插件保留）。

---

## 5. 目录结构与 `outputs/` 规范（零冗余复制）
- `src/`：纯净 V2 核心源码（`cli.py`、`export.py`、`renderer.py`、`engine/`）。
- `history/`：早期神经网络探索方案、V1 原型（`legacy_v1/`）与 Phase 1–6 历史验证脚本（`phase_benchmarks/`）。
- `example/`：本地测试参考图目录（git 忽略）。
- `models`：指向本地基础视觉模型目录的软链接（git 忽略）。
- `outputs/`：按阶段/图像/配方分层组织（git 忽略），避免散落根目录：
  - `outputs/legacy_v1/`：V1 基线实验归档
  - `outputs/phase1/` ~ `outputs/phase6/`：各阶段对比消融图
  - `outputs/runs/<image>/<001|002|...>/`、`outputs/batch/<folder>/<001|002|...>/` 与 `outputs/compare/<image>/<001|002|...>/`（默认自动递增编号防止覆盖；显式路径撞车时自动追加 `_001` 后缀，需覆盖时可传 `--overwrite`）：
    - `result.png`：最终纯硬切渲染结果
    - `lines.json`：完整有序线条参数 `[rho, theta, R, G, B]` 及画布尺寸/线宽/不透明度/指标/耗时元数据
    - `weight_map.png`：视觉焦点权重热力图（非均匀权重时保存）
    - `summary.json`：文件夹批量运行汇总（含各图指标、耗时及成功/失败状态）
    - `replay.mp4`：绘图过程回放视频（仅在传入 `--video` 时于同目录生成，默认不生成）
    - `compare.png`：多配方横向消融对比图
