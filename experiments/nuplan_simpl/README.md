# nuPlan SIMPL 实验入口

第 0 节用合成自车、周车、静态障碍和灯态验证 `PlannerInput → 三流矢量化 → NuPlanSimpl 前向`；第 2–4 节为本机 mini 双闭环及轨迹适配流程，不是标准集训评命令。

## 0 矢量化与前向冒烟

在仓库根目录运行。原验收命令使用 `plantf`；请先确认该环境存在。将 [锁定版本](../../third_party/README.md) 检出到 `third_party/nuplan-devkit` 和 `third_party/SIMPL`（目录名区分大小写）。

```bash
conda activate plantf
export PYTHONPATH="$PWD/third_party/nuplan-devkit:$PWD/third_party/SIMPL"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q experiments/nuplan_simpl/test_vectorizer.py
python -m experiments.nuplan_simpl.smoke --device cpu
```

真实地图冒烟只需要地图版本 JSON 和一个城市的 `map.gpkg`。以下示例使用官方 v1.0 地图中的 Pittsburgh。`--map-root` 指向包含 `nuplan-maps-v1.0.json` 的目录，目录下保留 `us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg`。冒烟入口按需加载指定城市，绕过 devkit 初始化时的四城预加载。从有信号灯的入口及其冲突车道构造历史和灯态，输出候选形状、转换耗时、pack 耗时、平均前向耗时和 CUDA 峰值已分配显存。CPU 环境可用 `--device cpu`。 [官方地图目录](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/dataset_setup.md) · [官方公开数据分发](https://registry.opendata.aws/motional-nuplan/)

```bash
python -m experiments.nuplan_simpl.smoke \
  --map-root data/nuplan/maps --map-name us-pa-pittsburgh-hazelwood \
  --map-version nuplan-maps-v1.0 --device cuda \
  --cache-dir artifacts/nuplan_simpl/features
```

| 接口 | 第一阶段契约 |
| --- | --- |
| `scene_to_simpl(initialization, planner_input)` | 单场景 Actor `[32,20,15]`、Map `[128,10,13]`、Static `[64,6]`；另有各流掩码、场景系中心与朝向、原点及实例标识。通道顺序由 `ACTOR_CHANNELS`、`LANE_CHANNELS`、`STATIC_CHANNELS` 定义。 |
| Actor | 只含 devkit `AGENT_TYPES`：车辆、行人、自行车、自车（自车第 0 行，最多 31 个其他动态目标，即使速度为零也按类别处理）。以实例当前朝向编码 `-1.9 s` 到 `0.0 s` 的 20 槽；向左匹配容差 `50 ms`、不插值、仅相邻有效槽差分。 |
| Static | 只含 devkit `STATIC_OBJECT_TYPES`：锥桶、路障、施工标牌、通用静态物。只读当前帧，按距自车后轴的欧氏距离和检测 key 排序，最多 64 个，不占 Actor 配额。两维长宽加四维类别，中心和朝向另用于 RPE。 |
| Map、路由和灯态 | 查询半径配置为 `100 m`，按 devkit 方形查询区域裁剪，中心线分成最长 `30 m` 的折线。每条用 11 个等弧长顶点组成 10 个线段 token。按离自车的距离保留折线，通过 roadblock ID 标注路线，灯态只关联当帧的 connector ID。缺失灯态编码为 `UNKNOWN` 加有效位 `0`，显式未知的有效位为 `1`。 |
| `pack(scenes)` | 按实例掩码去 padding，给出 `ACTORS [N_a,15,20]`、`LANES [N_l,10,13]`、`STATICS [N_s,6]` 及各流的逐场景 `*_IDCS`；每场景 `[5,N,N]` 的 RPE 以 Actor → Lane → Static 排列，自车始终排首。 |
| `ego_predictions(model, batch)` | 随机权重前向返回 ego 局部 XY `[B,6,8,2]` 和 `[B,6]` 模态置信度。8 个点是曲线样本。规划时刻、航向恢复和跟踪器接入留到轨迹输出阶段。 |
| NPZ | schema v2 保存三流定长特征与静态 ID/通道元数据。文件键覆盖 schema、转换器哈希、地图标识、配置和特征内容，读取使用 `allow_pickle=False`；v1 缓存须重建。 |

本地 `NuPlanSimpl` 继承上游网络：20 帧 3 层 FPN、LaneNet 和两层单帧 StaticNet 分别编码，再进入同一个四层 SFT，只有动态 Actor 切片进入 Bézier decoder。Python 3.9+ 的 `fractions.gcd` 兼容、单实例维度修复和旧 PyTorch 空 Lane 绕过均在本地适配层；不改上游。冒烟检查路线/灯态通道、输出形状和有限性，可选做三流缓存往返；这不等于训练或闭环验收。

2026-11-27 的旧双流实测使用 Pittsburgh v1.0 的 connector `18359`、两名参与者和 73 条折线。RTX 4060 上转换耗时 39.78 ms，pack 1.04 ms，热身后 10 次前向平均 3.83 ms，CUDA 峰值已分配显存 40.98 MiB；不作为新三流性能基准。

2026-12-05 三流复测：本机未安装 `plantf`，使用现有 `nuplan12-sim` 做 CPU 验收，11 项单测通过。内存路口和 Pittsburgh 真实地图（仍为合成交通观测）分别打包 2 / 73 个车道块，两者均有 2 个 Actor、2 个 Static，输出 `ego_xy=(1,6,8,2)`。真实地图检查包含 NPZ 重载；未测 CUDA 显存、训练或闭环。

## 1 准备版本和数据

在 Ubuntu 或 WSL2 的独立 Miniconda 环境准备开发工具。数据盘准备 nuPlan v1.1 mini 的 SQLite 日志与地图。结构化试验的 `nuplan_mini` 配置关闭相机数据读取。目录中 `nuplan-v1.1/splits/mini` 置于 `NUPLAN_DATA_ROOT` 下，地图位置赋给 `NUPLAN_MAPS_ROOT`，产物位置赋给 `NUPLAN_EXP_ROOT`。先用一份文件实测下载、读取和解压占用，确认地图版本和可读权限。 [数据目录](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html) · [锁定版本](../../third_party/README.md)

| 路径 | 用途与交接 |
| --- | --- |
| 本机 mini | 接口单测、单批过拟合、LQR 误差、B1–B6 最小双闭环和 nuBoard 调试；不出正式分数 |
| T7 Val/Test + 云服务器 | Val/Test 仅准备结构化 DB，当前未下载；云端从 train 建缓存并训练，在 Val14 验证和消融，冻结后并发跑 Test14-hard / Test14-random 的 CLS-NR / CLS-R。回传产物按 SHA256 验收后用 T7 DB 离线回放 |

<a id="standard-builder-paths"></a>

标准训评的 Hydra 覆盖项（仅配置约定，不是完整启动命令）：

| 划分 | `scenario_builder` | `scenario_builder.data_root` |
| --- | --- | --- |
| Train | `nuplan` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/train` |
| Val14 / Val14-dev | `nuplan` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/val` |
| Test14-hard / Test14-random | `nuplan_challenge` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/test` |

同时显式传 `scenario_builder.db_files` 为冻结 manifest 解析出的现机绝对路径列表。只传该列表不会切换 builder，devkit 默认仍为 `nuplan_mini`；标准 builder 自带的旧目录也不会指向上述 `splits/`。启动前核对解析后的 builder、`data_root`、`db_files`、地图根、场景映射及筛选配置。

[标准训评协议](../../docs/论文方向与详细实验设计.md#实验条件与数据划分) · [T7 扩容与回放](../../docs/20261204/T7硬盘数据架构.md#val-test-expansion)

本机使用 T7 时，插好并挂载后在运行终端执行 `source "$HOME/nuplan/nuplan12-sim.env"`。若加载失败，先检查挂载和数据目录；其他机器按实际位置设置上述变量。见 [T7 硬盘数据架构](../../docs/20261204/T7硬盘数据架构.md)。

本机官方 IDMPlanner 的 CPU 闭环和 nuBoard 回放统一使用 `nuplan12-sim`，不要复用第 0 节的 `plantf`。版本、实际安装约束和产物见 [B0 单场景验收](../../docs/20261124/B0验收_跑通nuplan%20mini.md)。GPU 模型接入之前核对训练和仿真需要共享的 PyTorch、序列化及模型加载版本。 [官方安装说明](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/installation.md)

## 2 先跑非反应式闭环

以下在 Linux bash 中运行。先从待用 mini DB 只读选出一个场景，将 DB 的绝对路径、token 和标签分别设为 `PAIR_DB_FILE`、`PAIR_SCENARIO_TOKEN`、`PAIR_SCENARIO_TYPE`。两组均传入这三个值，避免扫描整套 mini，也避免同一 token 有多个标签时选错类别。每次复跑使用新编号。

```bash
source "$HOME/nuplan/nuplan12-sim.env"
unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NUPLAN_DATA_STORE=local
# 本机验收使用 SSD 上的地图软链接视图，避免 devkit 在 T7 创建 .maplocks。
export NUPLAN_MAPS_ROOT="$NUPLAN_EXP_ROOT/exp/nuboard_b0_maps"
conda run -n nuplan12-sim --no-capture-output python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_nonreactive_agents \
  planner=idm_planner scenario_builder=nuplan_mini \
  "scenario_builder.db_files=['${PAIR_DB_FILE:?set one mini DB}']" scenario_filter=all_scenarios \
  "scenario_filter.scenario_tokens=['${PAIR_SCENARIO_TOKEN:?set scenario token}']" \
  "scenario_filter.scenario_types=['${PAIR_SCENARIO_TYPE:?set scenario type}']" \
  worker=sequential gpu=false seed=0 exit_on_failure=true experiment_uid=smoke_nuplan_nr
```

检查实际场景ID、`.nuboard` 文件、Hydra 解析配置、原始和聚合指标。场景需有可读地图、有效路线和当前轨迹。按调试结果书写 first-run 记录。若配置解析失败，先检查依赖版本、`+simulation` 默认项和实际源码位置。若找不到 DB，先核对路径、文件拓扑和场景筛选。

## 3 用同一场景跑反应式闭环

保留上一节的环境和已核对的 DB、token、标签。以下命令在任一值未设置时停止。

```bash
conda run -n nuplan12-sim --no-capture-output python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_reactive_agents \
  planner=idm_planner scenario_builder=nuplan_mini \
  "scenario_builder.db_files=['${PAIR_DB_FILE:?set one mini DB}']" scenario_filter=all_scenarios \
  "scenario_filter.scenario_tokens=['${PAIR_SCENARIO_TOKEN:?set scenario token}']" \
  "scenario_filter.scenario_types=['${PAIR_SCENARIO_TYPE:?set scenario type}']" \
  worker=sequential gpu=false seed=0 exit_on_failure=true experiment_uid=smoke_nuplan_r
```

同一场景核对两组 `TwoStageController`、`LQRTracker`、车辆参数及 replay 的 route。反应式配置启用 IDM 车辆响应，其他类型按官方配置处理。运行保存不构成方法对比结论。 [反应式配置](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/nuplan/planning/script/experiments/simulation/closed_loop_reactive_agents.yaml) · [非反应式配置](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/nuplan/planning/script/experiments/simulation/closed_loop_nonreactive_agents.yaml)

本机可从仓库根目录运行 `bash scripts/launch_nuboard_b0.sh` 回放已验收的 NR/R 配对；这不会启动新仿真。页面选择 **Scenarios → Settings → Query Scenario**；场景选择值见脚本提示和验收记录。

## 4 连续轨迹与 SIMPL 闭环

| 接口 | 输入 → 输出 | 约定 |
| --- | --- | --- |
| `model.ego_bezier_predictions()` | packed batch → 控制点 `[B,6,6,2]`、概率 `[B,6]` | 不改变旧 `ego_predictions()` 的 8 点接口；不使用上游辅助速度。 |
| `trajectory.evaluate_quintic_bezier()` | 局部控制点、无量纲参数 `u` → 位置 / 速度 / 加速度 | `u=t/H`，按 `1/H`、`1/H²` 换算物理导数。 |
| `trajectory.kinematics_from_local_waypoints()` | 等时距未来局部 XY → 密采样位置 / 速度 / 加速度 | 头部拼接局部零点，逐坐标 PCHIP 保留停车平段；可选初始速度受第一段单调性约束。 |
| `trajectory.build_ego_interpolated_trajectory()` / `bezier_to_interpolated_trajectory()` | 真实当前 `EgoState` + 局部运动状态 / 单条 Bézier → `InterpolatedTrajectory` | 默认 4 s、0.1 s、41 点。首点原样保留；后续为世界系后轴姿态、对应时刻车体系速度和加速度、绝对微秒时间。速度及单步位移都低于阈值时保持上一航向。 |
| `planner.NuPlanSimplPlanner` | `PlannerInitialization` + `PlannerInput` → `InterpolatedTrajectory` | B1 屏蔽路由/灯态，B2 仅屏蔽灯态，B3 原样；取概率 Top-1。可严格加载匹配三流架构的可信 checkpoint。预测非有限时沿当前车头按 2 m/s² 减速并记录诊断；不做碰撞检查。 |

保留真实起点不代表模型曲线的 `P(0)`、切向与实际状态天然连续；此实现不筛查有限曲线的可行性，不应按安全规划器使用。未来参考状态的轮胎转角是占位零值，不是控制命令。nuPlan v1.2 LQR 根据轨迹姿态估计参考速度和曲率；车体系动力学字段用于满足状态契约，不替换控制器内部估计。

从仓库根目录执行单测（若 devkit 未以 editable 安装，将本仓库的 `third_party/nuplan-devkit` 追加到 `PYTHONPATH`）：

```bash
unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/third_party/SIMPL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
conda run -n nuplan12-sim --no-capture-output python -m pytest -q -s -p no:cacheprovider \
  experiments/nuplan_simpl/test_vectorizer.py experiments/nuplan_simpl/test_trajectory.py
```

### mini 同场景 NR/R 冒烟

在仓库根目录用 Bash 执行。复用 B0 的 mini 场景和 SSD 地图软链视图，只读取 T7 数据。**重跑请使用新的 UID 后缀**，不要覆盖已有产物。

```bash
(
  set -euo pipefail
  source "$HOME/nuplan/nuplan12-sim.env"
  unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NUPLAN_DATA_STORE=local
  export PYTHONPATH="$PWD:$PWD/third_party/SIMPL"
  export NUPLAN_MAPS_ROOT="$NUPLAN_EXP_ROOT/exp/nuboard_b0_maps"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
  PAIR_DB_FILE="$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini/2021.05.12.22.00.38_veh-35_01008_01518.db"
  PAIR_SCENARIO_TOKEN=69e109f6e2a85ab4
  PAIR_SCENARIO_TYPE=starting_straight_traffic_light_intersection_traversal
  test -r "$PAIR_DB_FILE"
  test -r "$NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json"

  for mode in NR R; do
    case "$mode" in
      NR) job=closed_loop_nonreactive_agents ;;
      R)  job=closed_loop_reactive_agents ;;
    esac
    uid="20261208_smoke_simpl_untrained_B1_${mode}_s0_01"
    test ! -e "$NUPLAN_EXP_ROOT/exp/simulation/$job/$uid" || { echo "UID 已存在：$uid" >&2; exit 1; }
    conda run -n nuplan12-sim --no-capture-output python -m nuplan.planning.script.run_simulation \
      "+simulation=$job" \
      'hydra.searchpath=[pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.experiments,pkg://experiments.nuplan_simpl.config]' \
      planner=nuplan_simpl_planner scenario_builder=nuplan_mini \
      "scenario_builder.db_files=['$PAIR_DB_FILE']" scenario_filter=all_scenarios \
      "scenario_filter.scenario_tokens=['$PAIR_SCENARIO_TOKEN']" \
      "scenario_filter.scenario_types=['$PAIR_SCENARIO_TYPE']" \
      worker=sequential gpu=false seed=0 exit_on_failure=true "experiment_uid=$uid"
  done
)
```

检查每组 `runner_report.parquet` 的单场成功行、`aggregator_metric/*.parquet` 的官方分项及总分，以及 `*.nuboard` 与对应 `simulation_log/` 下的 `*.msgpack.xz`。默认 `checkpoint_path: null`，即随机未训练权重；冒烟只验证接口、仿真、评分与回放产物链路，不证明安全性或规划能力。实测结果见 [LQR 轨迹桥接与 Planner 冒烟验收](../../docs/20261208/LQR轨迹桥接与Planner冒烟验收.md)。
