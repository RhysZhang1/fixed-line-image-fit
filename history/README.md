# 历史文档与归档脚本说明

本目录用于归档项目早期探索设计、已淘汰的 V1 原型代码以及阶段性里程碑验证脚本，主工作目录 `src/` 仅保留当前 V2 插件化纯 CUDA 引擎与统一 CLI。

---

## 目录索引

1. **神经网络早期方案（已放弃）**
   - `神经网络线条生成方案.md`
   - `神经网络线条生成架构.svg` ~ `神经网络线条生成架构_v5.svg`
   - **说明**：项目早期曾探索通过 ConvNeXt FPN + Transformer Encoder/RouteBlock 直接端到端预测有序线条参数 `[rho, theta, R, G, B]`。后续基于数学本质（非交换 Alpha 合成的长程遮挡耦合、单图理论上限）和 V1 实测基准决定放弃神经网络路线，转向零训练、零泛化退化的纯 CUDA 单图测试时优化引擎。

2. **`legacy_v1/`（V1 单体优化原型，已由 V2 引擎替代）**
   - `radon_greedy.py`：V1 逐根 Radon 贪心选线原型。
   - `optimize.py`：V1 全局软渲染微分优化（`optimize_lines_global`）与早期损失原型；其中的几何编解码原语（`canonicalize_lines` / `encode_lines` / `decode_lines`）已抽离至 `src/engine/geometry.py`。
   - `run_experiment.py`、`run_ceiling.py`：V1 阶段在 `流萤.jpg` 与 `芙宁娜.jpg` 上的基线对比、光学深度扫描与画质上限实验脚本（结果已归档在 `outputs/legacy_v1/`）。

3. **`phase_benchmarks/`（V2 Phase 1–6 阶段性消融与验收脚本）**
   - `run_phase1_bench.py`：Phase 1 批量 NMS 选线加速（`11.4x`）与像素权重图测试。
   - `run_phase2_bench.py`：Phase 2 精确硬切颜色反传（`hard_color`）、死线重投（`dead_line_reseed`）与 OKLab 损失消融。
   - `run_phase3_bench.py`：Phase 3 主体视觉焦点权重图（`focus_cv`、`dinov3_focus`、`radio_focus`、`dino_b8_focus`）与 `dinov2_perceptual` 消融。
   - `run_phase4_bench.py`：Phase 4 `optical_auto` 三模式选参、主体边际早停与 `lines.json` 无损往返验证。
   - `run_phase5_bench.py`：Phase 5 原生 8K 条带渲染（`hard_render_lines_striped`）与低显存无检查点条带反传（`1536px -> 8K`）实测。
   - `run_phase6_bench.py`：Phase 6 确定性 SVD 修正、`exact_mse` 留一法剪枝、平坦留白权重、`radon_fine` 与可选 `adaptive` 背景色消融。
   - **说明**：各阶段的定量数据与结论已整理汇总至根目录 `PLAN.md`。
