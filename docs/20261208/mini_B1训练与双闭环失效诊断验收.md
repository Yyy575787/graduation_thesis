# nuPlan mini B1 训练与双闭环失效诊断验收

日期：2026-12-08 ~ 2026-12-09 · 运行命令见 [SIMPL 实验 README](../../experiments/nuplan_simpl/README.md#5-mini-监督缓存gpu-训练与留出集闭环)

## 核心结论

1. **缓存与隔离完成**：构建 nuPlan mini 监督缓存（51 train / 13 dev 日志，19,616 / 5,512 样本），同车时间区间跨集零重叠。
2. **单批过拟合打通**：经四轮诊断，采用 **Warmup + 末层独立学习率 + 超额 ADE 风险项** 解决了模式坍塌与特征区分度丢失，固定 16 帧过拟合达标（minADE = Top-1 ADE = **0.103 m**，16/16 胜者命中）。
3. **正式训练完成**：从头训练 B1 共 15 轮（耗时 36.8 分钟，第 14 轮最优），5,512 帧全量 `mini_dev` 开环 **minADE = 0.510 m**、**Top-1 ADE = 0.843 m**。
4. **双闭环失效定位**：在 3 个 Las Vegas dev 场景（CLS-NR / CLS-R 共 6 场）中，训练后 B1 能够正常行驶（173–188 m，0 次数值回退），但 **6 场官方总分均为 0**。根因集中在两类结构短板：**缺少显式路线条件**（S2 左转偏航）与**缺少交互/障碍物风险筛选**（S1/S3 有责碰撞与越界），而非训练轮数不足或 LQR 跟踪失效。

---

## 1. 数据缓存、采样与单测

- **单测**：`simpl-gpu` 全量 **28/28** 通过（覆盖五次 Bézier 位置/速度、SE(2) 变换、GT 缺步、梯度累积等价、解码头分组、预算采样与同车隔离等）；Planner 模态计数兼容测试 **9/9** 通过。
- **日志划分与隔离**：`seed=17`，按同车闭区间 `[min_ts − 2 s, max_ts + 4 s]` 合并重叠分量后分层划分 51/13，独立复核 51 × 13 对跨集重叠为 **0**；历史锚点 `2021.05.12.22.00.38_veh-35_01008_01518` 仅在 dev。
- **缓存提取**：固定 `stride=1.0 s`，10 进程耗时 **335.04 s**，产出 25,128 个 NPZ（**0.988 GiB**）。候选过滤中，历史不足 102/26、未来 4 s 不足 205/52、锚点无效 409/28、GT 缺步 0/0（train/dev）。注：train 中 `2021.06.23.20.43.31_veh-16_03607_04007` 无有效 `roadblock_ids`，实际非空训练日志为 **50** 个。

| 城市 | train 日志 | dev 日志 | train 样本 | dev 样本 |
| --- | ---: | ---: | ---: | ---: |
| Las Vegas | 38 | 10 | 15,322 | 4,382 |
| Boston | 4 | 1 | 1,641 | 280 |
| Pittsburgh | 4 | 1 | 1,283 | 464 |
| Singapore | 5 | 1 | 1,370 | 386 |
| 合计 | **51** | **13** | **19,616** | **5,512** |

- **预算采样**：训练每轮采 **3,200 帧**（覆盖 50 个非空日志，同库间隔中位数 6.000 s）；每轮快验 **1,024 帧**（13 个 dev 日志，间隔中位数 5.049 s）；终评使用全量 **5,512 帧**。
- 产物：[冻结清单](/home/ybw2204/nuplan/exp/cache/nuplan_simpl_mini_v2/split_manifest.json)（SHA-256 `037c6958a73a4f81b6f6d3ed395f2c2f2e27cedf22473cc6b49f5688ccf9f476`）· [提取日志](/home/ybw2204/nuplan/exp/exp/mini-b1-audit-20261208.uHW0hM/cache-build.log) · [独立核验](/home/ybw2204/nuplan/exp/exp/mini-b1-audit-20261208.uHW0hM/cache-verify.json) · [采样预核验](/home/ybw2204/nuplan/exp/exp/mini-b1-resume-20261208.5w7MFo/sampling-audit.json)

---

## 2. 真实单批过拟合与诊断演进

固定同一批 16 个 train 样本（RTX 5060 Laptop / `simpl-gpu`，B1、seed 17、微批 4、AMP FP16，关闭 dropout），验收门槛为 **minADE < 0.20 m 且 Top-1 ADE < 0.35 m**。共迭代四轮：

| 轮次与方案 | 步数 | 总损失 | minADE (m) | Top-1 ADE (m) | minFDE (m) | Top-1 FDE (m) | 胜者命中 | 结论与问题定位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 初始起点（参考） | 0 | 4.9451 | 8.8951 | 8.9473 | 15.7556 | 15.8018 | 3/16 | — |
| 1. 基线 AdamW（LR `1e-3`） | 200 | 1.2061 | 2.4762 | 3.0336 | 5.8351 | 6.7826 | 13/16 | 未通过；回归长度严重不足（4 s GT 31–43 m 的样本预测仅约 17.7 m） |
| 2. 仅回归末层 LR ×6 | 200 | 0.2821 | 0.5448 | 3.2119 | 0.9340 | 5.9591 | 12/16 | 未通过；候选回归明显改善，但概率排序反而变差 |
| 3. 统一 WTA + 整解码头高 LR（`1.5e-3 / 4.5e-3`） | 400 | 1.1920 | 1.0455 | 10.9675 | 1.7846 | 19.3300 | 5/16 | 未通过；**特征坍塌**，16 帧输出近乎相同概率并全部选模态 2（终点全为 32.28 m） |
| **4. Warmup + 末层独立 LR + 超额 ADE 风险** | **400** | **0.0185** | **0.1033** | **0.1033** | **0.2495** | **0.2495** | **16/16** | **通过**（耗时 241.76 s，峰值显存 3.01 / 3.38 GiB，起点偏移 0.016 m） |

**第 4 轮生效的关键改动**：
- **Warmup + 仅末层高 LR**：400 步中前 40 步线性预热（从 0.1× 起），随后余弦退火至 `1e-5`；仅两个末层 Linear（`reg[-1]`、`cls[-1]`）使用 `4e-3` 且不加 weight decay，其余骨干与共享投影保持 `8e-4`（weight decay `1e-2`），避免高学习率冲毁共享特征。
- **软门控 NLL + 超额 ADE 风险项**：分类损失使用 oracle ADE 软门控（0.15～1.0，detach）下的 NLL，并叠加 `0.5 × ∑ pₖ · detach(ADEₖ − min ADE)`，使高概率模态与低误差候选对齐。

**场景区分度复核**：
- 5 帧近静止样本（4 s GT < 0.2 m）全部选中模态 5，预测终点 **−0.002～0.007 m**；5 帧高速样本（GT > 20 m）全部选中模态 2，终点 **28.61～40.09 m**。
- 同口径 FP32 跨场景激活最大分量跨度大幅恢复：FusionNet 自车输出从第 3 轮的 `0.0495` 升至 **5.3899**，共享模式投影从 `0.0080` 升至 **4.8641**，概率跨度从 `9.36e-5` 升至 **0.99997**。

产物：[首轮日志](/home/ybw2204/nuplan/exp/exp/mini-b1-audit-20261208.uHW0hM/overfit.log) · [回归×6 日志](/home/ybw2204/nuplan/exp/exp/mini-b1-audit-20261208.uHW0hM/overfit-headlr6.log) · [第 3 轮激活旁查](/home/ybw2204/nuplan/exp/exp/mini-b1-resume-20261208.5w7MFo/overfit-activation-audit.json) · [Warmup 日志](/home/ybw2204/nuplan/exp/exp/mini-b1-warmup-20261208.NrSTTx/warmup400.log) · [Warmup 激活与概率](/home/ybw2204/nuplan/exp/exp/mini-b1-warmup-20261208.NrSTTx/warmup400-activations.json) · [单批权重](/home/ybw2204/nuplan/exp/checkpoints/nuplan_simpl_mini_b1_overfit_seed17_warmup400/last.pt)（SHA-256 `cd83bc9d974087cdeeeea33b399da55eaa4d439904a70251dc0d63bf1ffe2bad`）

---

## 3. 正式 B1 训练与全量 dev 开环评估

基于提交 `043445a`，从头训练（未加载单批权重）。

| 项目 | 配置与结果 |
| --- | --- |
| 环境与硬件 | RTX 5060 Laptop，`simpl-gpu`（PyTorch 2.12.0+cu130，AMP） |
| 数据与批次 | B1 / seed 17；训练 3,200 帧（50 非空日志），每轮快验 1,024 帧（13 dev 日志）；有效 batch 16（微批 4 × 累积 4） |
| 优化与调度 | AdamW，基础 LR `8e-4`，`reg[-1]`/`cls[-1]` LR `2.4e-3`，weight decay `0.01 / 0`；3,000 步（15 轮），前 300 步预热，余弦降至 `1e-5`，梯度裁剪 5.0 |
| 损失权重 | 位置 1.0 / 航向 0.2 / 分类 0.4（含软门控与超额 ADE 风险项）/ 起点 0.5 |
| 最优权重 | 按快验 Top-1 ADE 最低选第 **14** 轮（`0.8607 m`），`best.pt` SHA-256 `360b9f91153e3b595787ceb619493ad82a1abfbc03c3ecef4c8b397cebd84080` |
| 耗时与显存 | 训练+快验 2,127.80 s + 全量终评 79.21 s = **2,207.02 s（36 分 47 秒）**；CUDA 峰值 allocated **3.454 GiB** / reserved **4.305 GiB** |

### 15 轮训练与快验曲线

| 轮次 | 训练损失 | 快验 minADE (m) | 快验 Top-1 ADE (m) | 耗时 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.48876 | 3.96012 | 4.29263 | 142.86 |
| 2 | 1.50768 | 1.30774 | 2.81024 | 141.34 |
| 3 | 1.20880 | 0.98256 | 3.52276 | 141.10 |
| 4 | 1.14481 | 0.98731 | 2.48117 | 141.60 |
| 5 | 1.19477 | 0.91227 | 3.56061 | 141.68 |
| 6 | 1.04998 | 0.95295 | 2.68834 | 141.81 |
| 7 | 1.04330 | 0.82062 | 2.04779 | 141.42 |
| 8 | 0.78915 | 0.64899 | 1.10579 | 141.62 |
| 9 | 0.77392 | 0.62319 | 1.23534 | 142.04 |
| 10 | 0.74656 | 0.60216 | 1.05737 | 141.35 |
| 11 | 0.69974 | 0.60127 | 0.99698 | 141.86 |
| 12 | 0.68301 | 0.57072 | 0.93090 | 142.17 |
| 13 | 0.68172 | 0.53625 | 0.90433 | 141.40 |
| **14** | 0.67063 | 0.52907 | **0.86074** | 141.92 |
| 15 | 0.66622 | 0.52471 | 0.86107 | 141.83 |

### 全量 `mini_dev`（5,512 帧）开环终评

重载第 14 轮 `best.pt`（AMP）：

| 帧数 | minADE (m) | minFDE (m) | Top-1 ADE (m) | Top-1 FDE (m) | 胜者命中率 | Top-1 起点偏移 (m) | Top-1 模态频数（0–5） | 近重复率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 5,512 | **0.5100** | **1.0473** | **0.8427** | **2.0003** | 57.15% | 0.0188 | `[442, 683, 0, 633, 179, 3575]` | 0.11% |

Top-1 与 oracle 仍有 0.333 m 差距；模态 5 占 Top-1 的 64.86%，模态 2 未成为 Top-1，说明模态选择分布仍偏集中。

产物：[metrics_history.json](/home/ybw2204/nuplan/exp/checkpoints/nuplan_simpl_mini_b1_seed17/metrics_history.json) · [实跑配置](/home/ybw2204/nuplan/exp/checkpoints/nuplan_simpl_mini_b1_seed17/train_config.json) · [训练日志](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/train.log) · [前置核验](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/preflight.log) · [训练核验](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/train-verification.log) · [权重校验](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/checkpoint.sha256) · [执行脚本](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/run.sh)

---

## 4. 留出集双闭环评估与失效诊断

在 `nuplan12-sim`（PyTorch 1.9.0+cpu）上加载第 14 轮 `best.pt`，使用 [冻结场景清单](/home/ybw2204/nuplan/exp/checkpoints/nuplan_simpl_mini_b1_seed17/b1_dev_scenarios.json) 中的 3 个 Las Vegas dev 场景运行 CLS-NR 和 CLS-R，共 6 场仿真，总耗时 **18.48 分钟**。见 [闭环日志](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/closed-loop.log) 与 [完整精度汇总](/home/ybw2204/nuplan/exp/checkpoints/nuplan_simpl_mini_b1_seed17/b1_dev_summary.json)。

| 场景 | log_name | scenario_type | scenario_token | 窗口 (s) |
| --- | --- | --- | --- | ---: |
| S1 | `2021.05.12.22.00.38_veh-35_01008_01518` | `starting_straight_traffic_light_intersection_traversal` | `69e109f6e2a85ab4` | 15.0 |
| S2 | `2021.05.25.14.16.10_veh-35_01690_02183` | `starting_left_turn` | `2589301b3f1b5dbc` | 15.3 |
| S3 | `2021.06.23.15.56.12_veh-16_00839_01285` | `changing_lane` | `6d1811320c635e82` | 15.0 |

### 锚点 S1 对照（随机 B1 / 训练后 B1 / 官方 IDM B0）

| 方法 | 模式 | 总分 | 无有责碰撞 | 可行驶区 | 行驶方向 | 最低进度 | 路线进度 | TTC | 限速 | 舒适性 | 实际行驶 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 B1（历史） | CLS-NR | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 12.56 |
| 随机 B1（历史） | CLS-R | 0.0000 | 0.0000 | 1.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 12.55 |
| 训练后 B1 | CLS-NR | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9133 | 0.0000 | 188.19 |
| 训练后 B1 | CLS-R | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9133 | 0.0000 | 188.19 |
| IDM B0（历史） | CLS-NR | 0.9921 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9747 | 1.0000 | 1.0000 | 1.0000 | 167.56 |
| IDM B0（历史） | CLS-R | 0.9593 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8697 | 1.0000 | 1.0000 | 1.0000 | 149.51 |

### 六场官方评分

| 场景 | 模式 | 总分 | 无有责碰撞 | 可行驶区 | 行驶方向 | 最低进度 | 路线进度 | TTC | 限速 | 舒适性 | 实际行驶 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | CLS-NR | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9133 | 0.0000 | 188.19 |
| S2 | CLS-NR | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.3147 | 1.0000 | 0.8726 | 0.0000 | 177.73 |
| S3 | CLS-NR | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9736 | 0.0000 | 173.49 |
| S1 | CLS-R | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9133 | 0.0000 | 188.19 |
| S2 | CLS-R | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.3147 | 0.0000 | 0.8725 | 0.0000 | 177.74 |
| S3 | CLS-R | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9736 | 0.0000 | 173.49 |

### 跟踪误差与运行诊断

| 场景 | 模式 | 帧数 / 时长 (s) | LQR 位置 P95 (m) | 航向 P95 (rad) | 回退 | Top-1 模态频数（0–5） | 红态帧 / 几何越线 | 产物 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| S1 | CLS-NR | 149 / 14.80 | 0.4878 | 0.0047 | 0 | `[5, 0, 0, 0, 107, 37]` | 148 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_01/aggregator_metric/closed_loop_nonreactive_agents_weighted_average_metrics_2026.12.09.12.04.49.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_01/simulation_log/NuPlanSimplPlanner_B1/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz) |
| S2 | CLS-NR | 152 / 15.10 | 0.7491 | 0.0071 | 0 | `[9, 2, 0, 2, 108, 31]` | 146 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_02/aggregator_metric/closed_loop_nonreactive_agents_weighted_average_metrics_2026.12.09.12.08.06.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_02/simulation_log/NuPlanSimplPlanner_B1/starting_left_turn/2021.05.25.14.16.10_veh-35_01690_02183/2589301b3f1b5dbc/2589301b3f1b5dbc.msgpack.xz) |
| S3 | CLS-NR | 149 / 14.80 | 1.0613 | 0.0084 | 0 | `[17, 2, 0, 1, 121, 8]` | 16 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_03/aggregator_metric/closed_loop_nonreactive_agents_weighted_average_metrics_2026.12.09.12.10.54.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261209_mini_B1_warmup_seed17_NR_03/simulation_log/NuPlanSimplPlanner_B1/changing_lane/2021.06.23.15.56.12_veh-16_00839_01285/6d1811320c635e82/6d1811320c635e82.msgpack.xz) |
| S1 | CLS-R | 149 / 14.80 | 0.4878 | 0.0047 | 0 | `[5, 0, 0, 0, 107, 37]` | 148 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_01/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2026.12.09.12.13.47.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_01/simulation_log/NuPlanSimplPlanner_B1/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz) |
| S2 | CLS-R | 152 / 15.10 | 0.7494 | 0.0071 | 0 | `[9, 2, 0, 2, 108, 31]` | 146 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_02/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2026.12.09.12.17.10.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_02/simulation_log/NuPlanSimplPlanner_B1/starting_left_turn/2021.05.25.14.16.10_veh-35_01690_02183/2589301b3f1b5dbc/2589301b3f1b5dbc.msgpack.xz) |
| S3 | CLS-R | 149 / 14.80 | 1.0613 | 0.0084 | 0 | `[17, 2, 0, 1, 121, 8]` | 16 / 0 | [parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_03/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2026.12.09.12.20.00.parquet) · [日志](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261209_mini_B1_warmup_seed17_R_03/simulation_log/NuPlanSimplPlanner_B1/changing_lane/2021.06.23.15.56.12_veh-16_00839_01285/6d1811320c635e82/6d1811320c635e82.msgpack.xz) |

### 逐场景失效归因

基于 [逐场证据](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/diagnostic-evidence.json)（时刻均为相对首帧，TTC 告警取首次 ≤ 0.95 s）：

1. **S1 直行信号灯——交互与纵向控制短板**：训练后 B1 恢复了完整行驶能力（188.19 m vs 随机 B1 的 12.55 m），可行驶区、方向和路线进度均满分；但 NR 在 4.50 s 低 TTC、5.20 s 发生 1 次有责车辆碰撞，R 在 5.50 s 低 TTC 并发生 2 次有责车辆碰撞，触发碰撞乘法项归零；同时纵向加速度与 jerk 超出舒适性阈值。碰撞前 1 s，模型参考轨迹已偏离专家 12.14 m，而实车与参考仅差 0.25 m（全段 P95 0.488 m），说明主因是 Top-1 缺少交互安全筛选，而非 LQR 跟踪失效。红灯几何筛查无越线事件。
2. **S2 左转——路线意图偏离（R 额外触发交互碰撞）**：NR 无碰撞且 TTC 满分，但双模式可行驶区和方向均为 0，路线进度仅 0.315。3.8 s 时自车尚在正确路段（roadblock 60190/60192），Top-1 的 1 s 参考已指向非路线路段（roadblock 60200）；至 7.6 s 参考偏离专家达 42 m，实车紧跟错误参考（误差 0.77 m）。这直接对应 B1 缺少显式路线条件的缺陷。R 模式另在 2.00 s 低 TTC、2.80 s 发生 1 次有责前部碰撞。
3. **S3 换道——参考越出走廊与无障碍物筛选**：NR/R 均在 1.70 s 低 TTC、2.80 s 首次撞击静态护栏，全场各有 19 次有责碰撞（4 VRU、1 车辆、14 物体），可行驶区和 TTC 归零。2.8 s 时 1 s 参考已离开车道面，4.0 s 实车随后越界。虽然跟踪 P95 达 1.061 m，但参考轨迹本身已越界且无障碍物筛查，单靠调参 LQR 无法解决。

**后续实验建议**：离线 **0.843 m Top-1 ADE** 无法直接转化为闭环得分。下一步应优先设计分别验证**路线约束**与**风险筛选**的对照实验，而不是继续堆叠训练轮数或仅调整 LQR。

---

## 5. 实验边界与保护项复核

- **评估范围**：上述 3 个闭环场景均取自 Las Vegas 的 `mini_dev`（与早停快验共享划分），用于诊断闭环失效机理，不代表全量测试集泛化成绩。
- **保护项复核**：各阶段前后对比了冻结缓存、`third_party/`、Conda 环境、历史基线权重/仿真及个人记录哈希，全部一致；正式训练未修改源码，新增大文件均存于仓库外（UID 前缀 `20261209_mini_B1_warmup_seed17`）。见 [保护项审计](/home/ybw2204/nuplan/exp/exp/mini-b1-formal-20261209.nrnGHc/protection.log)。
