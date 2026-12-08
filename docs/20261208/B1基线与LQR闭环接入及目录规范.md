# B1 基线与 LQR 闭环接入及目录规范

本文是实施设计和验收清单，**不是已完成训练或闭环的记录**。实验口径以[详细实验设计](../论文方向与详细实验设计.md)、[前向架构梳理](../SIMPL矢量化与前向架构梳理.md)、[实验记录规范](../实验记录规范.md)及 [W02–W03 任务清单](../逐日任务清单.md#w03)为准；运行入口参见 [nuPlan SIMPL README](../../experiments/nuplan_simpl/README.md)。

## 1. B1 定位与技术设定

| 组别 | 输入及选轨 | 作用 |
| --- | --- | --- |
| B0 | 官方 `IDMPlanner` | 规则基线与平台自检，不依赖 SIMPL 缓存 |
| B1 | 三流几何，无路由、无灯态；概率 Top-1 | 第一个端到端模仿学习规划基线，不做周车条件推演、风险排序或安全硬门控 |
| B2 | B1 + 路由 | 与 B1 比较路线意图的作用 |
| B3 | B2 + 当前灯态 | 与 B2 比较灯态的作用；在 Val14 锁定提议器供后续组使用 |

B1、B2、B3 同训练预算和协议回答 Q1：路由和灯态能否减少走错路线及不合时宜的通行。Top-1 是研究对照，不等于安全保证；不得以该实验配置推断实车可用。

### 三流输入与零成本消融

单场景三流为 Actor `[32,20,15]`、Map `[128,10,13]`、Static `[64,6]`，批量时最前加 `B`；具体定义见 [vectorizer.py](../../experiments/nuplan_simpl/vectorizer.py)。完整特征只提取一份 NPZ schema v2，B1/B2/B3 共用同一缓存及其 schema、转换器和地图配置指纹；读取后在训练和推理的**副本**上应用一致的掩码，不修改缓存原件：

```python
# 最后一维为零基通道；pack 前后的 lanes/LANES 均须保持该顺序。
lanes[..., 7:13] = 0  # B1：7 is_on_route，8–11 灯色 one-hot，12 light_valid
# B2: lanes[..., 8:13] = 0；B3: 不屏蔽
```

确保归一化、增强与其他输入没有旁路泄漏路由/灯态；缺失灯态和显式 UNKNOWN 原本由 `light_valid` 区分，B1/B2 将两者都屏蔽。掩码测试应比较缓存内容不变和训练、在线推理一致性。

### 提议与学习

[NuPlanSimpl](../../experiments/nuplan_simpl/model.py) 将三流节点作 `t=0` 静态 RPE 的四层对称融合，仅对动态 Actor 解码。自车输出 `K=6` 条五次 Bézier 曲线，规划时域 4.0 s，概率 `[B,6]`。当前 `ego_predictions()` 返回 `[B,6,8,2]` 采样位置和概率，**不直接返回控制点、未来 GT、航向或规划轨迹**；上游 decoder 的辅助输出含控制点，后续须在本地适配层显式暴露并测试梯度、顺序与坐标，不假定现接口已经支持密采样。

训练拟采用 WTA：按有效的未来 4 s 自车后轴真值误差确定胜者，仅监督胜者轨迹与航向；用 Huber 损失并对航向使用周期角差，记录有效掩码、胜者选择口径及权重。分类输出已 Softmax，使用 `nll_loss(log(prob.clamp_min(1e-6)), winner_idx)`，不要把概率当 logits 再送 `cross_entropy`。开环保留全部 6 条候选；B1 闭环选 `argmax(prob_pred)`，不引入周车响应预测、风险排序或硬门控。非法/非有限输入须记录并按预先冻结的安全回退规则处理，不能靠忽略障碍物掩盖失败。

## 2. 连续轨迹到 LQR 的闭环接入

```mermaid
flowchart TD
    I[PlannerInitialization: map API 与 route] --> P[自定义 AbstractPlanner initialize]
    H[PlannerInput: 当前时刻 历史与灯态] --> V[三流矢量化及 B1 掩码]
    P --> V
    V --> M[NuPlanSimpl: 6 条 Bézier 与概率]
    M --> S[置信度 Top-1]
    S --> C[连续曲线 0.1 s 采样与导数校准]
    H --> E[真实当前 EgoState 锚点]
    C --> E
    E --> T[世界系后轴 EgoState 序列与绝对时间]
    T --> A[InterpolatedTrajectory]
    A --> L[LQRTracker: 纵向加速度 横向转角速率]
    L --> B[TwoStageController: 运动学自行车模型]
    B --> H
```

### 2.1 曲线时间轴和物理速度

[上游解码器](../../third_party/SIMPL/simpl/simpl.py)默认 8 点的 `u=0,1/7,...,1` 包含当前时刻；若整条曲线代表 4 s，间隔为 `4/7 s`，不能当作未来 `[0.5,1.0,...,4.0] s` 真值或风险采样点。上游辅助速度除以 `future_steps * 0.1 = 0.8 s`，在 4 s 约定下比物理速度大 5 倍，不能直接用于控制。

对选中控制点 `C_0..C_5`，以 `u=t/4.0` 求值：

```text
P(u) = Σ(i=0..5) binom(5,i) (1-u)^(5-i) u^i C_i
v_local(t) = (dP/du) / 4.0  # m/s
```

未来 0.5、1.0、…、4.0 s 为 `T=8` 的监督/后续风险评估网格；B1 本身不执行风险评估。0.0、0.1、…、4.0 s 密网格共 41 点，8 个半秒位置必须与同一曲线直接求值一致。真值也按相同物理时间对齐，缺失点带掩码，不把当前点误当首个未来点。必要时对二阶导按 `4.0²` 换算加速度，并单测单位、数值与有限性。

### 2.2 世界系后轴状态和起点连续性

1. 第 0 点**直接使用** `current_input.history.ego_states[-1]`，其 `time_us` 为 `anchor_time_us`；验证它与当前 iteration 时间及 `scene.origin` 一致。`P(0)` 不一定等于真实起点，不能假定自动连续：记录首段位置、速度和航向跳变；超出事先定义的容差时视作无效并走已记录的安全回退，不静默拼接。
2. 对 `t=0.1..4.0 s`，用 [local_to_world](../../experiments/nuplan_simpl/vectorizer.py) 将局部位置还原到世界系**后轴**。正常运动时 `heading = wrap(atan2(dy, dx) + origin[2])`；速度模长 `≤0.2 m/s` 时沿用上一有效航向，首个有效航向来自当前真实状态。此阈值是轨迹构造防抖约定，与 LQR 的停车条件不是同一个判断。倒车或零切线应单独定义并测试，不能直接假定切线即车头方向。
3. `TimePoint(anchor_time_us + t_offset_us)` 使用整数微秒且严格递增；以 `EgoState.build_from_rear_axle(...)` 传后轴世界位姿、**车辆坐标系**后轴速度和加速度、轮胎转角、车辆参数及时间。局部导数须先旋到世界，再按每个预测航向旋到车辆系；加速度、角速度和转向等字段采用明确且一致的估算策略并记录，禁止把世界向量直接当车体系。详见 [EgoState API](../../third_party/nuplan-devkit/nuplan/common/actor_state/ego_state.py)。

### 2.3 封装、查询与控制

[InterpolatedTrajectory](../../third_party/nuplan-devkit/nuplan/planning/simulation/trajectory/interpolated_trajectory.py) 需要至少两个同类型状态；线性状态用 `scipy.interpolate.interp1d`，角度用 `AngularInterpolator` 做周期插值，查询超出起止时间触发断言。构造前检查时间严格递增、姿态和动力学有限，并保证整个跟踪查询窗口被覆盖；密采样后的线性插值并不等于精确 Bézier。

自定义 [AbstractPlanner](../../third_party/nuplan-devkit/nuplan/planning/simulation/planner/abstract_planner.py) 的 `initialize` 保存地图等初始化上下文、加载与核验权重；`compute_planner_trajectory` 使用当前历史矢量化、施加 B1 掩码、前向选轨并返回 `InterpolatedTrajectory`；还须实现 `name` 和 `observation_type`。规划时不读取专家未来、未来灯态或真实未来周车。

[TwoStageController](../../third_party/nuplan-devkit/nuplan/planning/simulation/controller/two_stage_controller.py) 默认搭配 LQR 与运动学自行车模型。[LQR 配置](../../third_party/nuplan-devkit/nuplan/planning/script/config/simulation/ego_controller/tracker/lqr_tracker.yaml) 为 `discretization_time=0.1 s`、`tracking_horizon=10`（1 s 前视）、`stopping_velocity=0.2 m/s`。按 [LQR 实现](../../third_party/nuplan-devkit/nuplan/planning/simulation/controller/tracker/lqr.py)，它按时间查询当前姿态，并从轨迹姿态插值估计速度和曲率，再分别求纵向加速度及横向转角速率；**参考速度和当前速度均不大于阈值**才切停车 P 控制，输出零转角速率。控制器用仿真实际步长推进自行车模型，得到下一帧反馈。需检查实际解析配置和采样窗口，不能仅凭 4 s 输出宣称控制跟踪已通过。

## 3. 两阶段数据口径与云地分工

全程仅结构化 `.db` 与 HD Map，不下载 `sensor_blobs`。本机计划在 2027-01-31 前完成 mini 开发冒烟，正式训评在云端进行；以下是目标而非完成状态。规模与下载方案见 [T7 数据架构](../20261204/T7硬盘数据架构.md)和 [Val/Test 方案](../20261207/Val_Test数据下载与提速方案.md)。

| 阶段 / 划分 | 数据源与规模 | Builder / 路径和用途 |
| --- | --- | --- |
| 本机 mini / Train | T7 mini 的 64 个 `.db` 中按原始采集 log 分出的训练部分；不是 64 个都用于训练 | `scenario_builder=nuplan_mini`，核对 `NUPLAN_DATA_ROOT` 及解析出的 `data_root`，并明确 `db_files` 为该分组现机绝对路径列表；提取 GT、单批过拟合与冒烟训练 |
| 本机 mini / Val | 同 64 个 log 中与 train 严格隔离的 dev 部分，冻结 log、时间窗和 3–10 个调试场景 | 同一 mini builder，明确 dev 的 `db_files`；做调参与 NR/R 接口检查，不作正式 Val14 |
| 本机 mini / Test | 不设置正式盲测；仅在 mini dev 上验证流程 | mini 冒烟不产生 Test14 结论 |
| 云端 / Train | `splits/train`；项目预算约 150k → 1M 帧，规模按吞吐和覆盖确定 | `scenario_builder=nuplan`，显式覆盖 `scenario_builder.data_root` 与 manifest 解析的 `scenario_builder.db_files` 绝对路径列表；正式训练 |
| 云端 / Val | `splits/val` + Val14 的 1,118 个源 token；Val14-dev 为固定分层子集 | 同时显式覆盖 `nuplan` builder、val `data_root` 和 DB 列表；快调使用 dev，超参冻结和主消融使用完整 Val14 |
| 云端 / Test | `splits/test`；Test14-hard 272 个源 token；Test14-random 按锁定配置、DB 顺序及 seed 一次解析并冻结实际 manifest | `scenario_builder=nuplan_challenge`，同时覆盖 test `data_root` 和 DB 列表；冻结后的盲测，分别报告 NR/R |

路径与完整覆盖细节见 [builder 速查](../../experiments/nuplan_simpl/README.md#standard-builder-paths)。mini 亦应核对实际解析值，不能只改 DB 列表就假定 builder 正确；环境中的数据根与 builder 的 split 目录不是同一层。train/dev 与正式 Val/test 按原始 log、token、时间窗核查隔离，若 mini 已用日志与正式盲测重叠，暂停验收并处理污染，不静默缩减标准清单。

**权重不跨阶段混用。** mini 训练的权重只用于代码连通性和闭环冒烟，绝不直接用于正式集评分；上云携带经验证的同一套代码和配置，在正式 train 重新训练。B1/B2/B3 冻结相同训练 manifest、`seed=17` 和更新步数，记录有效 batch、预算与权重 SHA256；不能把本机冒烟成功表述为正式训练完成。

**防测试泄漏。** Q1 的 B1/B2/B3 主消融在完整 Val14，日常快调用固定 Val14-dev；在验证集锁定 B3 后再测盲集。Test14-hard 与 Test14-random 最低必交 B0、B3、B5、B6，优先补 B4、B7，B1 不作 Test14 硬性必交。两套 test 同属 test split，应报告交集及各自分母，不能依据测试结果反复选模型。

## 4. 执行四步与交付

1. **取数与标签**：冻结按 log 隔离的清单，从历史提取三流，按后轴和 0.5 s 时间网格提取未来 4 s 真值；检查可用时窗、坐标、单位、掩码与 NPZ v2 往返。未来真值只用于监督与离线评价。
2. **先让一批数据过拟合**：建立 WTA、航向周期误差及 NLL，检查有限损失和梯度，画 loss 曲线；再按固定配置训练、保存和重载权重，验证重载前后同一输入输出一致，记录 SHA256。
3. **接入双闭环**：先用专家参考轨迹分别测试直行、转弯、停车的坐标和 LQR 误差，再接 B1 选中的曲线；同一组场景、seed、控制器分别跑 `CLS-NR` 与 `CLS-R`，保存实际配置、时间、失败和轨迹。
4. **回放与归因**：nuBoard 逐帧回看候选、选中轨迹、跟踪误差及官方指标，按数据/基础设施、规划和控制故障分类。记录计划、启动、完成、有效计分四个分母，保留失败而非只统计成功场景。

### mini 冒烟四件套（W03 目标）

- 单批过拟合 loss 下降曲线及参数、有效标签数；可重载 `.pt` / `.ckpt` 权重及 SHA256。
- 成对 NR/R 闭环日志、指标、原生结构的 `.nuboard` 和可回放数据；核验实际场景 ID 及控制器。
- 至少 3 个**带场景 ID**的典型失效诊断，目标覆盖：① 路口无导航走错方向，引出 B2；② 无灯态时闯红灯或绿灯停滞，引出 B3；③ 左转/汇入交互不足而硬拐碰撞，引出 B4–B6。它们是待观察的诊断假设，不保证所选 mini 场景一定出现；未出现如实记录并扩展合规开发场景，不编造案例。
- 留下代表场景的坐标、时间、轨迹叠图、回放索引和失败原因，以及直行/转弯/停车跟踪误差。

### 云端 Val14 正式表格

开环报告 `best-of-6 ADE/FDE`、候选覆盖率、有效标签和候选数；覆盖率应冻结安全/可执行诊断标签、分子分母与代理定义，不等同官方安全指标。闭环分别报告 `CLS-NR` / `CLS-R`、Route Progress、方向合规、责任碰撞率及有效场景数，辅以 DAC、TTC、舒适性和失败数。B1 是解释路由、灯态及后续交互模块增益的基准垫脚石，不把单组提升归因为未经隔离的某一模块。

## 5. 代码、产物与备份三层目录

原则是 **1 套共用代码库 + 多份轻量组别 YAML 配置开关**，不为 B1–B7 复制代码。以下带“计划”的项尚未实现；实验产物的唯一 `run_id` 格式为 `YYYYMMDD_<smoke|formal>_<B1..B7>_<train|NR|R>_s<seed>_<seq>`，重跑用新编号并登记来源。B0 或独立诊断可按[实验记录规范](../实验记录规范.md)另命名，不强套 B1–B7 模式。

```text
仓库（Git 追踪）
├── experiments/nuplan_simpl/
│   ├── vectorizer.py, model.py, cache.py  # 已有共享模块
│   ├── configs/b1_*.yaml ... b7_*.yaml    # 计划：组别配置
│   └── dataset.py, train.py, planner.py   # 计划：共用实现
└── docs/                                  # 可分享的实验摘要

artifacts/                                 # 仓库内运行产物，整目录被忽略
├── nuplan_simpl/features/                 # 共用完整 NPZ v2 缓存
├── 20261210_smoke_B1_train_s17_01/        # 示例，非已有运行
│   ├── config/                            # 解析配置、命令、环境
│   ├── checkpoints/                       # 权重和 SHA256
│   ├── metrics/                           # loss、过拟合曲线
│   └── run.md
└── 20261212_smoke_B1_NR_s17_01/           # R 使用独立 run_id
    ├── config/
    ├── manifest/
    ├── metrics/
    ├── diagnostic/
    ├── replay/<job>/<uid>/                 # 原生目录整体保留
    │   ├── code/hydra/
    │   ├── metrics/
    │   ├── aggregator_metric/
    │   ├── simulation_log/
    │   └── *.nuboard                      # 与上述目录同级
    └── run.md

T7 冷备与云端回传（规划）
└── /media/ybw2204/T7/nuplan/run_backups/<run_id>/
    └── 保留对应 run 的配置、清单、指标、权重及选存原生回放
```

训练无需创建空的回放目录；闭环 R 示例为 `20261212_smoke_B1_R_s17_01`，与 NR 单独归档并通过 manifest 配对。`manifest/` 记录 log、token、类别、split、模式与 seed；`run.md` 记录代码版本、依赖、命令、分母、异常、重跑关系与哈希。原始 devkit 输出默认位于 `${NUPLAN_EXP_ROOT}/exp/simulation/<job>/<uid>/`，归档时复制完整原生层级，不把 `.nuboard` 与指标和 `simulation_log/` 拆开。[.gitignore](../../.gitignore) 忽略整个 `/artifacts/`、`*.ckpt`、`*.pth`，但不全局忽略 `*.pt`：所有权重仍必须留在忽略的产物目录或数据盘，不应加入 Git。

空间是动态值：[下载方案](../20261207/Val_Test数据下载与提速方案.md)记录内置盘约 69 GiB 可用，执行前重新检查；大包暂存直写 T7 staging，训练全量 DB 留云端。回传按 run ID 保留原件并核对 SHA256，核实 `.nuboard` 同级目录；序列化场景可能保留云端 DB、`data_root` 和地图根，**单改环境变量不足以重定位**。按 [T7 离线回放约定](../20261204/T7硬盘数据架构.md#val-test-expansion)建立兼容路径视图或重定位副本，将代表 DB 指到 T7、地图根映射到可写 SSD 软链接视图，先验证一个场景的 Query Scenario 和逐帧播放，再批量归档。
