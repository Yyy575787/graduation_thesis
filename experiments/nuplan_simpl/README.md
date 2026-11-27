# nuPlan SIMPL 实验入口

第一阶段用合成自车、周车和灯态验证 `PlannerInput → 矢量化 → SIMPL 前向`。后续用 mini 日志和地图完成同一个场景的官方规则规划双闭环，记录原始输出。

## 0 矢量化与前向冒烟

在仓库根目录运行。使用 `plantf` 环境，并将 [锁定版本](../../third_party/README.md) 检出到 `third_party/nuplan-devkit` 和 `third_party/simpl`。

```bash
conda activate plantf
export PYTHONPATH="$PWD/third_party/nuplan-devkit:$PWD/third_party/simpl${PYTHONPATH:+:$PYTHONPATH}"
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
| `scene_to_simpl(initialization, planner_input)` | 单场景 Actor `[32,20,19]`、Map `[128,10,13]`、实例掩码、RPE 所需的中心与朝向、原点和实例 ID。通道顺序由 `ACTOR_CHANNELS`、`LANE_CHANNELS` 定义。 |
| Actor | 当前后轴锚定场景系。实例轨迹以当前自身朝向编码，输入从 `-1.9 s` 到当前时刻，以 `0.1 s` 间隔取目标时间，每格匹配不晚于该时间且最多早 `50 ms` 的历史观测。缺观测不补值。相邻两格均观测到才做差分。检测速度优先，缺失时用有效差分除以实际时间差。 |
| Map、路由和灯态 | 查询半径配置为 `100 m`，按 devkit 方形查询区域裁剪，中心线分成最长 `30 m` 的折线。每条用 11 个等弧长顶点组成 10 个线段 token。按离自车的距离保留折线，通过 roadblock ID 标注路线，灯态只关联当帧的 connector ID。缺失灯态编码为 `UNKNOWN` 加有效位 `0`，显式未知的有效位为 `1`。 |
| `pack(scenes)` | 按实例掩码去 padding，输出 `[N_a,19,20]`、`[N_l,10,13]`、逐场景索引和 `[5,N,N]` 稠密 RPE。RPE 节点先 Actor 后 Map，自车始终排首。 |
| `ego_predictions(model, batch)` | 随机权重前向返回 ego 局部 XY `[B,6,8,2]` 和 `[B,6]` 模态置信度。8 个点是曲线样本。规划时刻、航向恢复和跟踪器接入留到轨迹输出阶段。 |
| NPZ | 保存 pack 前的定长特征、实例 ID、掩码和锚点。文件键覆盖 schema、转换器源码哈希、地图标识、配置和特征内容，路线或灯态通道变化会改变文件键。读取使用 `allow_pickle=False`。 |

SIMPL 模型沿用 AV1 的 20 帧和 3 层 FPN，采用 Bézier 解码。Python 3.9 的 `fractions.gcd` 兼容和单实例维度修复由适配层处理。冒烟主断言比较切换路线和灯态前后的折线特征与实际 LaneNet 输入，前向形状和有限性用于验证连通性。

2026-11-27 本地实测使用 Pittsburgh v1.0 的 connector `18359`、两名参与者和 73 条折线。RTX 4060 上转换耗时 39.78 ms，pack 1.04 ms，热身后 10 次前向平均 3.83 ms，CUDA 峰值已分配显存 40.98 MiB。转换计时从已打开地图并构造好合成状态后开始。NPZ 重载后的 Actor、Map 与原张量逐元素一致。

## 1 准备版本和数据

在 Ubuntu 或 WSL2 的独立 Miniconda 环境准备开发工具。数据盘准备 nuPlan v1.1 mini 的 SQLite 日志与地图。结构化试验的 `nuplan_mini` 配置关闭相机数据读取。目录中 `nuplan-v1.1/splits/mini` 置于 `NUPLAN_DATA_ROOT` 下，地图位置赋给 `NUPLAN_MAPS_ROOT`，产物位置赋给 `NUPLAN_EXP_ROOT`。先用一份文件实测下载、读取和解压占用，确认地图版本和可读权限。 [数据目录](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html) · [锁定版本](../../third_party/README.md)

在已检出的 nuPlan devkit 源码目录按上游安装说明建立环境。优先把官方 CPU 仿真与 GPU 训练环境隔离。开发时记录运行环境、版本和可用显存。GPU 模型接入之前核对训练和仿真需要共享的 PyTorch、序列化及模型加载版本。 [官方安装说明](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/installation.md)

## 2 先跑非反应式闭环

以下在 Linux bash 环境、官方 nuPlan 依赖配置完成后运行。先确认 `NUPLAN_DATA_ROOT`、`NUPLAN_MAPS_ROOT`、`NUPLAN_EXP_ROOT` 指向实际位置。第一次将场景限为 1，找到结果中的 log 和 scenario token 后再精确配对。

```bash
python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_nonreactive_agents \
  planner=idm_planner scenario_builder=nuplan_mini \
  scenario_filter=all_scenarios scenario_filter.limit_total_scenarios=1 \
  worker=sequential experiment_uid=smoke_nuplan_nr
```

检查实际场景ID、`.nuboard` 文件、Hydra 解析配置、原始和聚合指标。场景需有可读地图、有效路线和当前轨迹。按调试结果书写 first-run 记录。若配置解析失败，先检查依赖版本、`+simulation` 默认项和实际源码位置。若找不到 DB，先核对路径、文件拓扑和场景筛选。

## 3 用同一场景跑反应式闭环

将 `PAIR_SCENARIO_TOKEN` 设置为首轮已记录的场景 token。以下命令从环境中读取，未设置时 bash 报错并阻止开始运行。

```bash
python -m nuplan.planning.script.run_simulation \
  +simulation=closed_loop_reactive_agents \
  planner=idm_planner scenario_builder=nuplan_mini \
  scenario_filter=all_scenarios \
  "scenario_filter.scenario_tokens=[${PAIR_SCENARIO_TOKEN:?set first run scenario token}]" \
  worker=sequential experiment_uid=smoke_nuplan_r
```

同一场景核对两组 `TwoStageController`、`LQRTracker`、车辆参数及 replay 的 route。反应式配置启用 IDM 车辆响应，其他类型按官方配置处理。运行保存不构成方法对比结论。 [反应式配置](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/nuplan/planning/script/experiments/simulation/closed_loop_reactive_agents.yaml) · [非反应式配置](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/nuplan/planning/script/experiments/simulation/closed_loop_nonreactive_agents.yaml)

## 4 适配连续轨迹

1. 从 `PlannerInitialization` 获取路由及 map API，从 `PlannerInput` 获取实际历史与当前灯态，完成后轴局部输入。
2. 用专家参考轨迹先验证直行、转弯和停车三类坐标转换。返回带绝对时间的 `InterpolatedTrajectory`，验证跟踪时域、低速航向和微秒时间戳。
3. 接入 SIMPL 自车头。训练阶段以专家事实轨迹为标签，闭环规划器使用候选。核对连续曲线较密采样与 T=8 个风险推演点的位置一致。
4. 完成双闭环可重放后，再训练动作条件模型和安全门控。保存同一场景不同候选分支的树状日志，方便定位风险排序或跟踪误差。

验收需留下两个模式的版本、控制器、场景、运行时间、原始指标和回放索引，以及三类接口测试的误差。 [实验设计](../../docs/论文方向与详细实验设计.md) · [记录模板](../../templates/实验记录模板.md)
