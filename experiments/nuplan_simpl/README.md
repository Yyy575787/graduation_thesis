# nuPlan SIMPL 首轮实验入口

阶段目标是用 mini 日志和地图完成**同一个场景的官方规则规划双闭环**，记录原始输出。下列配置入口已对照 nuPlan devkit v1.2 源码。本仓库当前安排实验和接口适配，首轮仿真状态以实际运行记录为准。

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
