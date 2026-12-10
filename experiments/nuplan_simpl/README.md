# nuPlan SIMPL 实验入口

第 0 节用合成自车、周车、静态障碍和灯态验证 `PlannerInput → 三流矢量化 → NuPlanSimpl 前向`；第 2–4 节为本机 mini 双闭环及轨迹适配流程，不是标准集训评命令。

## 0 矢量化与前向冒烟

在仓库根目录用本机 `simpl-gpu` 运行。将 [锁定版本](../../third_party/README.md) 检出到 `third_party/nuplan-devkit` 和 `third_party/SIMPL`（目录名区分大小写）；仅通过 `PYTHONPATH` 引用，不做 editable 安装。

```bash
conda activate simpl-gpu
unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/third_party/nuplan-devkit:$PWD/third_party/SIMPL"
python -m pytest -q -p no:cacheprovider \
  experiments/nuplan_simpl/test_vectorizer.py experiments/nuplan_simpl/test_trajectory.py
python -m experiments.nuplan_simpl.smoke --device cuda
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

2026-12-05 三流 CPU 复测：使用 `nuplan12-sim`，11 项单测通过。内存路口和 Pittsburgh 真实地图（仍为合成交通观测）分别打包 2 / 73 个车道块，两者均有 2 个 Actor、2 个 Static，输出 `ego_xy=(1,6,8,2)`。真实地图检查包含 NPZ 重载；当日未测 CUDA 显存、训练或闭环。

## 1 准备版本和数据

在 Ubuntu 或 WSL2 的独立 Miniconda 环境准备开发工具。数据盘准备 nuPlan v1.1 mini 的 SQLite 日志与地图。结构化试验的 `nuplan_mini` 配置关闭相机数据读取。目录中 `nuplan-v1.1/splits/mini` 置于 `NUPLAN_DATA_ROOT` 下，地图位置赋给 `NUPLAN_MAPS_ROOT`，产物位置赋给 `NUPLAN_EXP_ROOT`。复用本机 T7 上的既有数据，先核对挂载、地图版本与可读权限，无需新增下载。 [数据目录](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html) · [锁定版本](../../third_party/README.md)

本毕设的正式训练与留出闭环均在本机运行。沿用 `nuplan_simpl_mini_v2` 监督缓存清单：51 个训练分配日志（50 个非空，19,616 帧），13 个留出开发日志（5,512 帧）。该 dev 也用于快验选权重，不是独立盲测集。正式闭环使用 `scenario_builder=nuplan_mini` 和显式留出 `db_files`，五组在同一冻结的 12 个场景运行两种闭环；S1/S2/S3 是已使用的开发锚点。

<a id="standard-builder-paths"></a>

标准数据集的 Hydra 覆盖语法（接口备查，非本毕设必跑步骤，也不是完整启动命令）：

| 划分 | `scenario_builder` | `scenario_builder.data_root` |
| --- | --- | --- |
| Train | `nuplan` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/train` |
| Val14 / Val14-dev | `nuplan` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/val` |
| Test14-hard / Test14-random | `nuplan_challenge` | `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/test` |

同时显式传 `scenario_builder.db_files` 为冻结 manifest 解析出的现机绝对路径列表。只传该列表不会切换 builder，devkit 默认仍为 `nuplan_mini`；标准 builder 自带的旧目录也不会指向上述 `splits/`。启动前核对解析后的 builder、`data_root`、`db_files`、地图根、场景映射及筛选配置。

[本毕设数据与评测协议](../../docs/论文方向与详细实验设计.md#实验条件与数据划分) · [历史 T7 扩容参考](../../docs/20261204/T7硬盘数据架构.md#val-test-expansion)

本机使用 T7 时，插好并挂载后在运行终端执行 `source "$HOME/nuplan/nuplan12-sim.env"`。若加载失败，先检查挂载和数据目录；其他机器按实际位置设置上述变量。见 [T7 硬盘数据架构](../../docs/20261204/T7硬盘数据架构.md)。

| 本机环境 | 核心版本 | 分工 |
| --- | --- | --- |
| `simpl-gpu` | Python 3.10.22，PyTorch 2.12.0+cu130 | RTX 5060 Laptop 上训练、单测、冒烟以及 CUDA 推理时延和显存基准；导出 checkpoint。 |
| `nuplan12-sim`（冻结） | Python 3.9.23，PyTorch 1.9.0+cpu | 只读 mini DB，运行官方 CLS-NR / CLS-R、指标聚合与 nuBoard；在 CPU 加载可信 checkpoint，不安装 GPU 训练依赖。 |

两环境共享匹配的三流架构和消融配置，不共享依赖。用原生 `torch.save()` 保存普通字典，例如 `{"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "ablation_mode": "B1", "epoch": 1}`。包装只用 Python 原生标量和 CPU Tensor，不保存整个模型、优化器、`Path`、NumPy 标量或 `torch.device`。仿真端显式传匹配的 `checkpoint_path`、`ablation_mode` 和 `device=cpu`；Planner 按 `strict=True` 重载。旧 PyTorch 使用 pickle，只加载可信权重。

[GPU 环境与权重互通验收](../../docs/20261208/本机RTX5060_GPU环境配置与跨环境权重验收.md) · [B0 单场景验收](../../docs/20261124/B0验收_跑通nuplan%20mini.md)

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

## 5 mini 监督缓存、GPU 训练与留出集闭环

离线训练输入沿用在线三流矢量化；自车未来 4 s 后轴 GT 只在损失和指标侧消费，模型从不接收 `EGO_GT_*`。GT 时间栅格为 0.5、1.0、…、4.0 s；与上游预测帮助函数自带的时间栅格不同，训练直接对五次 Bézier 控制点在这 8 个物理时刻求值。没有完整八步 GT 的样本不落盘。

日志按城市、扩展窗连通分组和种子 17 切为 51/13，固定把历史 B0 对比日志留在 dev；清单内记录 DB SHA-256，旁边有清单自身的校验文件。样本使用独立的训练 NPZ 版本，不改变用于单帧冒烟的特征 NPZ v2 接口。B1 的训练、验证和仿真均屏蔽路线与灯态；B2 仅屏蔽灯态，B3 不屏蔽。

以下命令从仓库根目录在 Bash 中执行。命令拒绝覆盖已有缓存、权重目录或仿真 UID；重跑时修改输出位置和 UID，保留首轮证据。需要预先挂载 T7，并已有可用的 SSD 地图视图。

```bash
set -euo pipefail
source "$HOME/nuplan/nuplan12-sim.env"
unset PYTHONPATH NUPLAN_HYDRA_CONFIG_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NUPLAN_DATA_STORE=local
export PYTHONPATH="$PWD:$PWD/third_party/nuplan-devkit:$PWD/third_party/SIMPL"
export NUPLAN_MAPS_ROOT="$NUPLAN_EXP_ROOT/exp/nuboard_b0_maps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

cache="$NUPLAN_EXP_ROOT/cache/nuplan_simpl_mini_v2"
overfit="$NUPLAN_EXP_ROOT/checkpoints/nuplan_simpl_mini_b1_overfit_seed17_warmup400"
weights="$NUPLAN_EXP_ROOT/checkpoints/nuplan_simpl_mini_b1_seed17"

conda run -n simpl-gpu --no-capture-output python -m pytest -q -p no:cacheprovider \
  experiments/nuplan_simpl/test_vectorizer.py experiments/nuplan_simpl/test_trajectory.py \
  experiments/nuplan_simpl/test_training.py

# 本机续跑只校验并复用缓存；不要再次提取。
(cd "$cache" && sha256sum -c split_manifest.sha256)

conda run -n simpl-gpu --no-capture-output python -m experiments.nuplan_simpl.train \
  --cache-root "$cache" --output-dir "$overfit" --ablation-mode B1 --seed 17 \
  --overfit-batches 1 --overfit-steps 400 --batch-size 16 --micro-batch-size 4 \
  --lr 8e-4 --output-head-lr-multiplier 5.0 --warmup-ratio 0.1 \
  --w-cls 0.4 --grad-clip 5.0 --device cuda --amp
```

确认真实单批 `metrics_history.json` 无非有限值，损失明显下降，最终 `min_ade < 0.20 m`、`top1_ade < 0.35 m`，并确认静止和高速样本的概率与选中轨迹仍可区分后再跑下段。单批模式关闭 dropout，但保留梯度和 AdamW；它不是泛化评估。单批与正式训练都按优化器更新步调度：默认前 10% 从组基准 LR 的 10% 线性预热到组基准值，然后余弦退火至 1e-5。输出头倍率只作用于 `reg[-1]` 和 `cls[-1]` 两个末层 Linear，这组不做权重衰减；不影响共享投影和内部层，并与历史的整解码头/仅回归末层倍率互斥。

分类损失是按 oracle ADE 软门控的 NLL 与超额 ADE 期望惩罚。ADE 差值和门控均 detach，分类项不直接回传控制点；共享特征仍接收分类梯度。分类权重默认 0.5，以下实跑方案显式取 0.4；位置/航向/起点默认 1.0/0.2/0.5。梯度裁剪（默认 5.0）在反缩放后执行。前向损失非有限、FP32 梯度非有限或只有范数归约非有限时熔断；AMP 识别到非有限梯度时验证安全跳步与 scale 退避，调度器只随实际更新前进。连续跳过超过 8 步或 scale < 1 时熔断。

```bash
conda run -n simpl-gpu --no-capture-output python -m experiments.nuplan_simpl.train \
  --cache-root "$cache" --output-dir "$weights" --ablation-mode B1 --seed 17 \
  --epochs 15 --max-train-samples 3200 --max-dev-samples 1024 \
  --batch-size 16 --micro-batch-size 4 --lr 8e-4 --output-head-lr-multiplier 3.0 \
  --warmup-ratio 0.1 --w-cls 0.4 --grad-clip 5.0 --device cuda --amp
sha256sum "$weights/best.pt" "$weights/last.pt"
```

`--batch-size` 是一次优化器更新的有效样本数；`--micro-batch-size` 通过累积梯度降低稠密融合的显存压力，按监督分母合并微批。训练和每轮快验分别用 3,200 / 1,024 个按日志配额等距抽出的样本，全覆盖冻结清单中 50 / 13 个非空日志和四座城市；train 清单共 51 个日志，其中 1 个没有可用路线、零帧落盘，不补造或重提。置 0 才使用全量。实际帧数与排序后的相对路径列表 SHA-256 记入 `train_config.json`。按快验的最低 Top-1 ADE 保存 CPU `best.pt`，之后仅重载这个 checkpoint，在完整 5,512 帧 dev 重评一次，写入 `metrics_history.json["best_full_dev"]`。全量 dev 复评不重选轮次。若需要重新构建缺失的缓存，应另用新路径和 `dataset --cache-root ... --seed 17 --workers 10`，不能覆盖现有证据。

```bash
manifest="$cache/split_manifest.json"
cases="$weights/b1_dev_scenarios.json"
uid="20261208_mini_B1_warmup_seed17"       # 复跑时更换前缀
conda run -n nuplan12-sim --no-capture-output python -m experiments.nuplan_simpl.diagnose freeze \
  --manifest "$manifest" --scenarios "$cases"
conda run -n nuplan12-sim --no-capture-output python -m experiments.nuplan_simpl.diagnose simulate \
  --manifest "$manifest" --scenarios "$cases" --checkpoint "$weights/best.pt" --uid-prefix "$uid"
conda run -n nuplan12-sim --no-capture-output python -m experiments.nuplan_simpl.diagnose summarize \
  --manifest "$manifest" --scenarios "$cases" --uid-prefix "$uid" --summary "$weights/b1_dev_summary.json"
```

`simulate` 对每个冻结的 (log, type, token) 分别用 Hydra `planner=nuplan_simpl_planner` 启动官方 NR/R，显式传入 `planner.nuplan_simpl_planner.checkpoint_path`、B1 与 CPU，只加载可信本地权重。汇总读取逐场官方 parquet 与仿真日志中的实际后轴折线距离、回退次数和 Top-1 模态计数（不含回退 tick）；计数不参与选轨。零回退不是安全通过，红灯停止线候选为几何诊断而非官方闯灯判定。

[历史 mini-B1 验收与诊断报告](../../docs/20261208/mini_B1训练与双闭环失效诊断验收.md)

上文 `--ablation-mode B1` 训练对应已归档的 G1（SIMPL-Raw）。G2（SIMPL-Plan）直接复用 `$NUPLAN_EXP_ROOT/cache/nuplan_simpl_mini_v2`，训练只切换至 `--ablation-mode B3` 并指定新输出目录，保持 G1 对照预算。G2 闭环使用新仿真 UID，向同一 `diagnose simulate` 入口传入已冻结的 B3 权重和显式的 `--ablation-mode B3`；上方 B1 示例不变。

[G2（B3）训练、5,512 帧终评与 S1/S2/S3 双闭环验收](../../docs/20261209/mini_G2路由灯态提议器训练与S1S2S3双闭环对照验收.md)：`metrics_history.json` 每轮记录 `amp_skipped_steps` / `grad_scale`，全程汇总 `total_amp_skipped_steps` / `final_grad_scale` 和实际更新数 `optimizer_steps_completed`。

[G2 v3（B3）反坍塌重训与双闭环验收](../../docs/20261210/mini_G2_v3反坍塌重训与S1S2S3双闭环冻结验收.md)：FP32 配置通过分化与开环门槛，六场闭环仍为 0；权重封存作固定对照，不代表 Stage 1 场景覆盖通过。
