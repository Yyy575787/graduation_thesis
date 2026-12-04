# B0 验收：官方 IDMPlanner 跑通一个 nuPlan mini 场景

2026-12-04（北京时间）完成同一场景的小规模平台验收。目的为验证数据、CPU 闭环、官方指标和 nuBoard 回放，不是正式评测，也不是 SIMPL 结果。

## 环境

- 主仓库 HEAD：`7925814bcb6b527c02b1a545b9c49d3959ce3715`（工作区有未提交文档）。devkit v1.2：`ce3c323af01c0d7ec5672f7832ef53f9c679aab0`；未修改两个上游 checkout，未使用模型权重。
- 已有 Conda 环境 `nuplan12-sim`（Python 3.9.23），不使用 `plantf`；运行时清除 ROS 的 `PYTHONPATH` 并禁用 user site。仿真及 nuBoard 两个入口导入通过，隔离后的 `pip check` 无报错。
- 编辑模式从 SSD 暂存安装，Python 源码链接回原 checkout，使构建元数据不落进上游目录。仅使用 T7 上已有的单个 mini DB 和地图；地图软链接视图里的 `.maplocks` 留在 SSD。
- 兼容性调整：通用锁的 PyYAML 6.0 改用 Torch 锁的 5.4.1；TensorBoard 2.9.1 与通用锁 protobuf 3.20.2 冲突，改为 2.11.2；保留原环境中相容的 attrs、jsonschema、h11 和 typing-extensions，避免破坏已有 Jupyter 组件。原始失败、最终约束及安装报告见证据目录。

| 依赖 | 实测版本 |
| --- | --- |
| `nuplan-devkit` | `1.2.0` |
| `torch` | `1.9.0+cpu` |
| `torchvision` | `0.10.0+cpu` |
| `pytorch-lightning` | `1.3.8` |
| `hydra-core` | `1.1.0rc1` |
| `omegaconf` | `2.1.0rc1` |
| `bokeh` | `2.4.3` |
| `tornado` | `6.2` |
| `pandas` | `1.5.0` |
| `numpy` | `1.23.4` |
| `geopandas` | `0.12.2` |
| `fiona` | `1.8.21` |
| `shapely` | `2.0.1` |
| `pyogrio` | `0.4.1` |
| `PyYAML` | `5.4.1` |
| `tensorboard` | `2.11.2` |

## 固定场景与执行配置

- split：mini；seed：`0`；`worker=sequential`；`gpu=false`；显式限定同一 DB、同一 token、同一场景标签。
- log：`2021.05.12.22.00.38_veh-35_01008_01518`；token：`69e109f6e2a85ab4`；类型：`starting_straight_traffic_light_intersection_traversal`。
- 城市地图：`us-nv-las-vegas-strip`（`nuplan-maps-v1.0`）；[地图文件](/media/ybw2204/T7/nuplan/dataset/maps/us-nv-las-vegas-strip/9.15.1915/map.gpkg)；[单库与地图 SHA-256](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/scene-data-sha256.txt)。
- 官方 builder 加载成功，路由含 **21 个 roadblock/connector**。标签帧 60 m 内有 **24 辆车**、**9 条已知灯态**；[只读复核](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/displacement-within-eight-seconds.log)确认专家后轴在 **8 s 内位移 94.37 m**。回放起始帧近场灯态为 **9 绿、4 红**，场景内有两个近场连接段记录到红绿相位变化。完整路由和灯态统计见 [pair.json](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/pair.json)。
- 两组 Hydra 配置均为 `IDMPlanner` 与 `TwoStageController` + `KinematicBicycleModel` + `LQRTracker`。LQR 步长 **0.1 s**、预测 **10 步**；场景采样间隔 **0.10 s**。NR 的配置名 `box_observation` 实际类是 `TracksObservation`，回放记录的周车；R 的配置名 `idm_agents_observation` 实际类是 `IDMAgents`，模拟车辆响应。
- 精确命令、起止时间、退出码及耗时见 [NR 日志](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/run-NR.log)、[R 日志](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/run-R.log)；[配对命令脚本](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/run-b0-pair.sh) 会拒绝覆盖原运行编号。

| 模式 | 运行编号 | 启动至退出 / runner（s） | 峰值 RSS（MiB） | 计划 / 启动 / 完成 / 有效 | 回放帧 |
| --- | --- | ---: | ---: | ---: | ---: |
| CLS-NR | `20261204_smoke_B0_NR_s0_01` | 21.49 / 5.55 | 972 | 1 / 1 / 1 / 1 | 149 |
| CLS-R | `20261204_smoke_B0_R_s0_01` | 27.53 / 11.30 | 992 | 1 / 1 / 1 / 1 | 149 |

- CLS-NR：`2026-12-04T11:14:22+08:00` → `2026-12-04T11:14:44+08:00`；执行轨迹累计路程 167.56 m、149 帧含灯态记录。
- CLS-R：`2026-12-04T11:14:49+08:00` → `2026-12-04T11:15:17+08:00`；执行轨迹累计路程 149.51 m、149 帧含灯态记录。

两组 runner 均成功，上表的分母固定为 1。两组日志均有 Shapely 投影警告，反应式的汇总绘图另有 Matplotlib 的 All-NaN 警告；下表列出的分项均有有限值。数值取相同 token 的官方聚合行；本次每组只有一场，聚合的 `final_score` 与其一致。

| 官方指标 | CLS-NR | CLS-R |
| --- | ---: | ---: |
| `score` | 0.992082 | 0.959280 |
| `no_ego_at_fault_collisions` | 1.000000 | 1.000000 |
| `drivable_area_compliance` | 1.000000 | 1.000000 |
| `time_to_collision_within_bound` | 1.000000 | 1.000000 |
| `ego_progress_along_expert_route` | 0.974662 | 0.869697 |
| `driving_direction_compliance` | 1.000000 | 1.000000 |
| `ego_is_comfortable` | 1.000000 | 1.000000 |

| 指标 | 它衡量什么 | 分数怎么读 |
|---|---|---|
| `no_ego_at_fault_collisions` 自车责任碰撞 | 仿真里是否发生了按 nuPlan 规则归为自车责任的碰撞。 | **1**：无责任碰撞；**0.5**：一次物体责任碰撞；**0**：与车辆、行人等发生责任碰撞，或多次与物体发生责任碰撞。不是法律定责。 |
| `drivable_area_compliance` 可行驶区域合规 | 自车车身四角有没有越出地图标注的可行驶区域。 | **1**：全程未触发违规；**0**：有一帧越界达到 **0.3 m** 容差。它不是“有没有压车道线”的评分。 |
| `time_to_collision_within_bound` 碰撞时间裕度 | 按当时的速度和航向外推，自车与相关交通参与者多久会相撞。 | 本配置向前看 **3 s**；所有帧的估算 TTC 都 **大于 0.95 s** 才得 **1**，否则得 **0**。它衡量潜在风险，和实际有没有撞是两回事。 |
| `ego_progress_along_expert_route` 专家路线进度 | 在同一个场景时间窗内，自车沿原始人类驾驶员走过的路线推进了多少，相对原始驾驶员走了多少。 | 通常读成两者的沿线进度比，最高 **1**。不是累计里程、平均速度，也不是整条导航路线的完成比例。 |
| `driving_direction_compliance` 行驶方向合规 | 按地图车道方向，检查任意 **1 s** 窗口内逆向走了多少。 | 最坏窗口逆向位移 **小于 2 m** 得 **1**；**2 到不足 6 m** 得 **0.5**；**达到 6 m** 得 **0**。 |
| `ego_is_comfortable` 舒适性 | 急加减速、横向加速度、加速度变化率（jerk）、转向时的横摆运动是否超阈值。 | 所有检查都通过得 **1**，任一超限得 **0**。两组都得 1，只能说明都达标，不能说明一样平顺。 |

## 原始证据

- CLS-NR：[Hydra](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01/code/hydra/config.yaml) · [runner_report.parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01/runner_report.parquet) · [聚合 parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01/aggregator_metric/closed_loop_nonreactive_agents_weighted_average_metrics_2026.12.04.11.14.30.parquet) · [.nuboard](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01/nuboard_1796354070.nuboard) · [.msgpack.xz](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/20261204_smoke_B0_NR_s0_01/simulation_log/IDMPlanner/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz)
- CLS-R：[Hydra](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01/code/hydra/config.yaml) · [runner_report.parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01/runner_report.parquet) · [聚合 parquet](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2026.12.04.11.14.57.parquet) · [.nuboard](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01/nuboard_1796354097.nuboard) · [.msgpack.xz](/home/ybw2204/nuplan/exp/exp/simulation/closed_loop_reactive_agents/20261204_smoke_B0_R_s0_01/simulation_log/IDMPlanner/starting_straight_traffic_light_intersection_traversal/2021.05.12.22.00.38_veh-35_01008_01518/69e109f6e2a85ab4/69e109f6e2a85ab4.msgpack.xz)
- [本机依赖快照](/home/ybw2204/nuplan/exp/exp/nuplan12-sim_freeze_20261204.txt) · [最终约束](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/constraints-b0-final.txt) · [安装报告](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/install-report.json) · [环境与运行证据目录](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe)

## nuBoard 回放

```bash
bash /home/ybw2204/graduation_thesis/scripts/launch_nuboard_b0.sh
```

保持 T7 挂载，访问 [http://localhost:5006/](http://localhost:5006/)。选择 **Scenarios → 齿轮（Settings）→ Scenario Type → Log → Scenario Name → Query Scenario**。可分别点击两组画面的 `play`，切换前先停止当前播放；如有需要用 `PORT=5007` 修改端口。服务只监听回环地址。回放已有产物，不会重新跑仿真。

[浏览器检查日志](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/nuboard-browser-check.log)记录了 HTTP 200、两个 Bokeh 场景画面、灯态绘制和两次播放帧号递增；[回放截图](/home/ybw2204/nuplan/exp/b0-audit-20261204.yoHFTe/nuboard-b0-playback.png)可供快速核对。临时服务已终止，端口已释放。图上的 **Ego Trajectory** 是每帧规划线，动画中的自车位置与 **Ego** 时序用于查看实际执行；**Expert Trajectory** 是数据中的人工驾驶参考线，不是本次执行轨迹。

本次只验证技术链路。该场景是为了回放而定向挑选，单场分数不能估计泛化、统计显著性或 SIMPL 的效果。

[官方 mini 配置](../../third_party/nuplan-devkit/nuplan/planning/script/config/common/scenario_builder/nuplan_mini.yaml) · [实验记录规范](../实验记录规范.md)
