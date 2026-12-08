# LQR 轨迹桥接与 Planner 冒烟验收

日期：2026-12-08（北京时间）。对象：本机 nuPlan mini 单场，**B1 随机未训练权重**，不是 B1 正式结果。

## 实现与环境

- `model.py` 保持原前向接口，新增自车 Bézier 控制点抽取和 B1/B2/B3 车道通道掩码。Planner 使用概率 Top-1；只对非有限预测回退，不读专家未来。
- `trajectory.py` 直接用控制点在物理时域 4.0 s 上求值，一阶导除以 4.0 s、二阶导除以 `(4.0 s)²`，不使用上游按 0.8 s 缩放的辅助速度。输出 41 点（原样保留真实当前状态 + 40 个未来点，间隔 100,000 µs），用世界系后轴位姿、对应时刻车体系速度和加速度。局部路点用逐坐标 PCHIP 保留静止平段。
- `planner.py` 实现 `AbstractPlanner`；通过独立 Hydra 配置接入，未改上游配置或控制器。按实际解析配置，NR 使用 `TracksObservation`、R 使用 `IDMAgents`；两者均为 `TwoStageController` + `LQRTracker`（0.1 s × 10 步）+ `KinematicBicycleModel`。LQR 从姿态拟合参考速度/曲率，而非直接消费轨迹内的速度导数字段。
- 实际环境：`nuplan12-sim`，Python 3.9.23、PyTorch 1.9.0+cpu、SciPy 1.9.1、Hydra 1.1.0.rc1。devkit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`（editable 的 `nuplan/` 源码与本地锁定 checkout 一致，比较时忽略 `__pycache__`），SIMPL `2a33314c92f42feee2b1b1b863f394672cd23eca`。隔离 `PYTHONPATH`、用户 site 与外部 Hydra 配置；未安装或升级依赖。
- 复现命令见 [实验 README 第 4 节](../../experiments/nuplan_simpl/README.md#4-连续轨迹与-simpl-闭环)。

## 单测实测

`test_vectorizer.py` 与 `test_trajectory.py` 共 **20 passed**；上游 `imp` 弃用警告不影响本次结果。[最终 pytest 原始日志](/home/ybw2204/nuplan/exp/simpl-bridge-20261208.r6Zse6/pytest-final.log)

| 验证项 | 最大绝对误差 | 通过阈值 |
| --- | ---: | ---: |
| Bézier 解析速度 vs 中心差分 | 1.218×10⁻⁶ m/s | 1×10⁻⁴ m/s |
| Bézier 解析加速度 vs 中心差分 | 5.139×10⁻⁷ m/s² | 1×10⁻⁴ m/s² |
| 世界系后轴坐标往返 | 0 m（本用例） | 1×10⁻⁶ m |

LQR 用例每次通过真实 `LQRTracker.track_trajectory()` 和 `KinematicBicycleModel.propagate_state()` 推进 0.1 s，共 40 步；每步取固定世界参考曲线的未来 4 s 并转到当前后轴局部系。误差对固定世界专家参考计算，不用重置后的首帧误差冒充跟踪误差。圆弧用例的初始转角按半径 20 m 的稳态转角设置。

| 工况 | 最大横向误差（m） | 最大航向误差（rad） | 末速绝对值（m/s） | 静止平段最大相邻参考航向变化（rad） |
| --- | ---: | ---: | ---: | ---: |
| 6 m/s 直行 | 0 | 0 | 6.000000 | — |
| 5 m/s、半径 20 m 圆弧左转 | 0.177012 | 0.002427 | 4.983863 | — |
| 初速 4 m/s、2 m/s² 刹停 | 0.010505 | 0.018110 | 0.074761 | 0 |

直行通过 0.05 m / 0.02 rad，转弯通过 0.35 m / 0.08 rad，停车通过 0.05 m / 0.25 m/s 末速 / 10⁻⁶ rad 平段防抖门限。另已验证 B1/B2/B3 输入响应、三种 checkpoint 包装严格加载，注入 NaN 后触发停车回退，低速反向噪声不翻转航向，以及 Hydra 实例化和初始化前 pickle 往返。

## mini 单场 NR/R

- 固定 DB：`2021.05.12.22.00.38_veh-35_01008_01518.db`；token：`69e109f6e2a85ab4`；类型：`starting_straight_traffic_light_intersection_traversal`；地图：`us-nv-las-vegas-strip`。
- T7 已挂载；使用 SSD 上的 `nuboard_b0_maps` 软链视图，未修改 T7 数据。两个新 UID 分别限定同一 DB、token 和标签，`worker=sequential`、`gpu=false`、`seed=0`、`checkpoint_path=null`。

| 模式 | 新实验 UID | 进程退出码 | 墙钟 / runner（s） | 成功 / 场景数 | 回放帧数 | 非有限回退次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CLS-NR | `20261208_smoke_simpl_untrained_B1_NR_s0_01` | 0 | 160.21 / 145.41 | 1 / 1 | 149 | 0 |
| CLS-R | `20261208_smoke_simpl_untrained_B1_R_s0_01` | 0 | 167.00 / 153.13 | 1 / 1 | 149 | 0 |

墙钟为 `/usr/bin/time` 对全命令测量；runner 为报告的 `end_time - start_time`。两组各 1 条成功运行记录、1 条对应 token 的官方评分记录；单场聚合 `final_score` 与该场分数一致。

### 官方原始聚合指标

| 指标 | CLS-NR | CLS-R |
| --- | ---: | ---: |
| `score` | 0.000000 | 0.000000 |
| `no_ego_at_fault_collisions` | 0.000000 | 0.000000 |
| `drivable_area_compliance` | 1.000000 | 1.000000 |
| `driving_direction_compliance` | 0.500000 | 0.500000 |
| `time_to_collision_within_bound` | 0.000000 | 0.000000 |
| `ego_progress_along_expert_route` | 0.000000 | 0.000000 |
| `ego_is_making_progress` | 0.000000 | 0.000000 |
| `ego_is_comfortable` | 0.000000 | 0.000000 |
| `speed_limit_compliance` | 1.000000 | 1.000000 |

实际执行后轴累计位移：NR 12.56 m，R 12.55 m；这是回放点的折线长度，不是官方路线进度。

### 产物与验收边界

- CLS-NR：[Hydra 配置](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261208_smoke_simpl_untrained_B1_NR_s0_01/code/hydra/config.yaml) · [runner report](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261208_smoke_simpl_untrained_B1_NR_s0_01/runner_report.parquet) · [官方聚合 parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261208_smoke_simpl_untrained_B1_NR_s0_01/aggregator_metric/closed_loop_nonreactive_agents_weighted_average_metrics_2026.12.08.11.54.18.parquet) · [.nuboard](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261208_smoke_simpl_untrained_B1_NR_s0_01/nuboard_1796702058.nuboard) · [回放 .msgpack.xz](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261208_smoke_simpl_untrained_B1_NR_s0_01/simulation_log/NuPlanSimplPlanner_B1/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz) · [运行日志](/home/ybw2204/nuplan/exp/simpl-bridge-20261208.r6Zse6/NR.log) · [核验摘要](/home/ybw2204/nuplan/exp/simpl-bridge-20261208.r6Zse6/NR.json)
- CLS-R：[Hydra 配置](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261208_smoke_simpl_untrained_B1_R_s0_01/code/hydra/config.yaml) · [runner report](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261208_smoke_simpl_untrained_B1_R_s0_01/runner_report.parquet) · [官方聚合 parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261208_smoke_simpl_untrained_B1_R_s0_01/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2026.12.08.11.56.58.parquet) · [.nuboard](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261208_smoke_simpl_untrained_B1_R_s0_01/nuboard_1796702218.nuboard) · [回放 .msgpack.xz](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261208_smoke_simpl_untrained_B1_R_s0_01/simulation_log/NuPlanSimplPlanner_B1/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz) · [运行日志](/home/ybw2204/nuplan/exp/simpl-bridge-20261208.r6Zse6/R.log) · [核验摘要](/home/ybw2204/nuplan/exp/simpl-bridge-20261208.r6Zse6/R.json)

- 用官方 `NuBoardFile` 和 `SimulationLog` 成功读取这两组本地产物；核对场景、控制器与回放帧，每帧规划轨迹 41 点且微秒网格正确。未启动 NuBoard 浏览器做交互播放。
- **仿真成功退出不代表安全或任务达标。** 这两组仅证明随机模型能接入官方仿真、指标和回放链路。Top-1 不筛查有限但不连续或不可行的曲线，不做交通规则/障碍物可行性判断；直线减速回退也不是碰撞安全兜底。不能据此比较 NR/R 的方案优劣或外推正式性能。
- 个人记录、已有 B1 说明草稿、两个上游 checkout 和历史 B0 产物均未修改；历史 B0 文件与两份受保护文档已做前后 SHA-256 对比。回滚时停用自定义 Hydra planner 覆盖即可恢复原有 planner 选择；保留本次独立运行产物供核查。
