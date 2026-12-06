# Fixed-Line Image Fit (V2 引擎与五阶段演进规划)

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

## 3. V2 六槽位插件化架构（`src/engine/`）

为便于独立开关、替换和定量对比消融实验，将流水线拆分为 6 个正交插件槽位，由 `Recipe` 统一编排：

| 槽位 | 职责 | 规划插件 |
|---|---|---|
| `weight_map` | 生成视觉焦点权重图 $W(H, W)$ | `uniform`、`focus_cv`、`dinov3_focus`、`radio_focus`、`dino_b8_focus`、`custom_mask` |
| `config_resolver` | 补全留空的 `(w, alpha, N)` | `fixed`、`optical_auto` |
| `initializer` | 生成初始有序线条 | `radon_exact`、`radon_batch_nms`、`radon_batch_nms_subpixel`、`random` |
| `stopper` | 控制何处自动停止 | `fixed_n`、`marginal_gain` |
| `losses` | 精修阶段可组合加权损失 | `charb_mse`、`sobel_edge`、`oklab_color`、`dinov2_perceptual` |
| `refiners` | 可串联的后段全局精修器 | `none`、`soft_joint`、`hard_color`、`dead_line_reseed` |

---

## 4. 五阶段开发路线图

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

---

## 5. 本地资产与 `outputs/` 目录规范（零冗余复制）
- `example/`：本地测试参考图目录（git 忽略）。
- `models`：指向 `/home/rhys/Desktop/other/论文组/零通异检/基础模型` 的软链接（git 忽略）。
- `outputs/`：按阶段/图像/配方分层组织（git 忽略），避免散落根目录：
  - `outputs/legacy_v1/`：V1 基线实验归档
  - `outputs/phase1/`、`outputs/phase2/`、`outputs/phase3/`：各阶段对比消融图
  - `outputs/phase4/<image>/<recipe>/`、`outputs/runs/<image>/<001|002|...>/`、`outputs/batch/<folder>/<001|002|...>/` 与 `outputs/compare/<image>/<001|002|...>/`（默认自动递增编号防止覆盖；显式路径撞车时自动追加 `_001` 后缀，需覆盖时可传 `--overwrite`）：
    - `result.png`：最终纯硬切渲染结果
    - `lines.json`：完整有序线条参数 `[rho, theta, R, G, B]` 及画布尺寸/线宽/不透明度/指标/耗时元数据
    - `weight_map.png`：视觉焦点权重热力图（非均匀权重时保存）
    - `summary.json`：文件夹批量运行汇总（含各图指标、耗时及成功/失败状态）
    - `replay.mp4`：绘图过程回放视频（仅在传入 `--video` 时于同目录生成，默认不生成）
    - `compare.png`：多配方横向消融对比图
