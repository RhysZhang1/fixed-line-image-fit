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

### Phase 1：插件化 V2 引擎骨架 + 批量选线加速（当前阶段）
- 搭建 `src/engine/` 6 槽位插件注册表、运行管线与多配方消融对比工具。
- 升级 Radon CUDA 内核：
  1. 原生支持像素权重图 $W(H, W)$（打包进 `target4.w`，零额外带宽）；
  2. GPU 内完成归约 argmax，彻底去掉逐根同步 `.item()`；
  3. 实现 Sinogram 局部 NMS 批量选线（`radon_batch_nms`，前段小批量/后段大批量 + 实时重算最优色）与 2 阶段 `11×11` 子像素精搜（`radon_batch_nms_subpixel`）。
- **验收标准**：`radon_batch_nms` 相对 `radon_exact` 提速 **2.5× 以上**，经 `soft_joint` 精修后画质无明显掉点（PSNR 差距 `<= 0.15 dB`，SSIM 差距 `<= 0.01`）。

### Phase 2：纯硬切精确颜色求解器 + 死线重投 + 色彩损失
- `hard_color` Refiner：编写 `hard_color_backward_kernel`，固定几何下按严格硬切规则对 `N` 根线 RGB 做精确线性反传，消除细线上的软硬误差，速度提升 2×+。
- `dead_line_reseed` Refiner：统计每条线在最终画布上的透射率加权贡献，淘汰最低贡献线并按加权残差重投到序列后段。
- `oklab_color` Loss：OKLab 亮色分离损失，改善肤色发灰与暗部发脏。
- **验收标准**：同图消融对照确认各插件对 PSNR / SSIM / EdgeL1 与主观观感的真实净增益。

### Phase 3：主体视觉焦点权重图（纯 CV vs 本地视觉大模型）
- 通过工作区软链接 `models/` 直接复用本地 `/home/rhys/Desktop/other/论文组/零通异检/基础模型`（绝不复制权重）：
  - `focus_cv`：纯传统算法（四边背景连通性 RBD + 多尺度 Sobel 高频 + 边缘温和衰减）。
  - `dinov3_focus`：`DINOv3 ViT-L/16 + RoPE + 4 register tokens`（跑 1 次即释放显存）。
  - `radio_focus`：`C-RADIOv4-SO400M`（SAM + DINO 融合语义边缘）。
  - `dino_b8_focus`：`DINOv1 ViT-B/8`（`patch=8` 超细网格 `[CLS]` 注意力）。
  - 可选 `dinov2_perceptual` Loss：`DINOv2 ViT-B/14 reg4` 轻量感知约束。
- **验收标准**：先输出权重热力图叠原图对照，再跑完整绘线对比全图指标与主体区 `Focus-PSNR / Focus-SSIM`，选出默认主体插件并根治后期描背景问题。

### Phase 4：三模式自动选参 + 主体加权早停
- `marginal_gain` Stopper：监控主体区加权边际收益，连续低收益自动止步于拐点 $N^*$。
- `optical_auto` ConfigResolver：支持 `w / alpha / N` 任意独立指定或留空——全留空时结合图像高频复杂度与光学深度守恒，在 `256px` 下快速试探选出最优 `(w*, α*)`，再自动完成全分辨率绘制、早停与精修。
- **验收标准**：三种参数模式统一跑通，全自动 `512px` 单图总耗时控制在 **~15–25s**。

### Phase 5：高分辨率（如 8K `胡桃.png` `7087×4134`）支持与统一 CLI
- 矢量无损高分导出：工作分辨率优化完后等比缩放 `(rho, width)`，分条带 / 纯前向 `HardLineRenderer` 在 `< 1 GB` 显存内 `1–2s` 导出原生 8K 无锯齿硬切 PNG 与可复放 JSON/MP4。
- 高分防 OOM 精修：支持随机 Tile / 稀疏网格步长采样反传，保证 `1536px–2048px` 工作分辨率峰值显存 `< 500 MB`。
- 统一 CLI 入口（`src/cli.py`）支持单图全自动、自定义参数、插件自由组合与消融对比报告。

---

## 5. 本地资产约定（零冗余复制）
- `example/`：本地测试参考图目录（git 忽略）。
- `models`：指向 `/home/rhys/Desktop/other/论文组/零通异检/基础模型` 的软链接（git 忽略）。
- `outputs/`：实验导出图像、JSON 与 MP4 视频目录（git 忽略）。
