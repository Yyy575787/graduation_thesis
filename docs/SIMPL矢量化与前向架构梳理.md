# SIMPL 矢量化与前向架构梳理

这份文档梳理 `experiments/nuplan_simpl/` 与上游 `third_party/SIMPL/` 的现有代码结构，帮你快速看清：**一帧 nuPlan 仿真数据是怎么变成张量喂进 SIMPL 网络的，以及自车五次 Bézier 候选如何接入 nuPlan 闭环。**

**分组口径。** `ablation_mode in ("B1", "B2", "B3")` 是代码中的车道通道掩码。G1 对应已验收的 B1；G2 使用 B3，G3/G4 共享冻结的 G2 及 B3 输入。G1 与 G2 使用同一份三流缓存，B2 仅保留为通道掩码及单测覆盖。以下正文描述现有提议和跟踪链路，G3/G4 尚待实现与验收。拟议 G3 将 G2-Full 的六条候选直接送入硬门控、风险重排序与回退模块。仅 G4 通过动态 RPE 和 GRUCell 推演近邻未来位置，供时序碰撞检查与交互代价计算使用。CV 仅作开环预测参考。

- **当前已完成**：单帧场景矢量化分成动态 Actor 历史、Map（含路由与灯态）和 Static（当帧障碍）三流 → NPZ v2 特征缓存 → 去 Padding 打包与静态相对位姿编码（RPE）→ `NuPlanSimpl` 三流融合，动态 Actor 解码，自车提取 6 条 Bézier 候选与概率 → Top-1 选轨 → `InterpolatedTrajectory` → 官方 LQR 闭环。在线推理前可应用 B1/B2/B3 掩码。
- **监督训练链路**：`dataset.py` 对 mini 日志分层隔离，复用在线矢量化，另存未来 0.5–4.0 s 自车后轴 GT；`loss.py` 对五次 Bézier 在精确物理时间栅格做 FP32 WTA 监督；`train.py` 在训练和验证侧应用相同消融并导出 CPU checkpoint。GT 不传入模型。运行结果见 [mini B1 验收](20261208/mini_B1训练与双闭环失效诊断验收.md)。
- **验证边界**：当前 Top-1 与非有限回退仅用于基线接入，不含可行性检查、风险重排或安全门控。在线桥接见 [LQR 轨迹桥接与 Planner 冒烟验收](20261208/LQR轨迹桥接与Planner冒烟验收.md)。

---

## 1. 模块分工与端到端数据流

**一句话概览**：`vectorizer.py` 把一个 nuPlan tick 转为三组**定长 NumPy 数组**；`cache.py` 可选落盘；`model.py` 去掉无效实例，用本地子类 `NuPlanSimpl` 复用上游编码、SFT 和解码模块；`planner.py` 选轨后由 `trajectory.py` 封装成控制器参考。

| 文件 | 核心函数 / 类 | 作用说明 |
| :--- | :--- | :--- |
| [vectorizer.py](../experiments/nuplan_simpl/vectorizer.py) | `scene_to_simpl()`、`SceneFeatures`、`_fill_actors()` / `_fill_lanes()` / `_fill_statics()` | 以当前自车后轴为场景原点，分别提取动态历史、车道/路由/灯态和当帧静态障碍，输出定长特征。 |
| [cache.py](../experiments/nuplan_simpl/cache.py) | `save_feature_cache()`、`load_feature_cache()` | 对三流特征及场景元数据做内容寻址，保存/读取压缩 NPZ v2。 |
| [dataset.py](../experiments/nuplan_simpl/dataset.py) | `stratified_split()`、`future_ego_gt()`、`MiniSimplDataset`、`collate_simpl_samples()` | 只读 mini DB、按日志窗隔离、提取三流特征和独立未来 GT；训练缓存单次打开，预算模式按库比例等距抽样；特征打包复用 `pack()`。 |
| [loss.py](../experiments/nuplan_simpl/loss.py) | `evaluate_quintic_bezier_torch()`、`compute_ego_proposal_loss()`、`compute_proposal_metrics()` | FP32 位置与物理切向、ADE 选胜者、起点与周期航向监督、门控 NLL + detach 的超额 ADE 期望；统计 oracle/Top-1 与多模态健康度。 |
| [train.py](../experiments/nuplan_simpl/train.py) | `train()`、`evaluate()` | 预算模式覆盖所有非空 log；快验选 best 后在全量 dev 重评；每步应用消融、Warmup + 余弦调度；可仅加快两个末层 Linear；训练与验证共用 WTA 权重。 |
| [model.py](../experiments/nuplan_simpl/model.py) | `pack()`、`scene_rpe()`、`StaticNet`、`NuPlanSimpl`、`build_model()`、`ego_predictions()`、`ego_bezier_predictions()`、`apply_lane_ablation()` | 剔除 Padding 行，计算逐场景相对位姿矩阵；三流编码与融合，只对动态 Actor 节点做未来解码。 |
| [trajectory.py](../experiments/nuplan_simpl/trajectory.py) | `evaluate_quintic_bezier()`、`kinematics_from_local_waypoints()`、`build_ego_interpolated_trajectory()` | 按物理时间采样，生成世界系后轴姿态、车体系运动状态和绝对微秒时间戳；包含停车回退构造。 |
| [planner.py](../experiments/nuplan_simpl/planner.py) | `NuPlanSimplPlanner` | 实现 nuPlan `AbstractPlanner`；按 B1/B2/B3 掩码推理，选概率 Top-1，预测非有限时回退；只读记录 Top-1 模态频数；通过独立 [Hydra 配置](../experiments/nuplan_simpl/config/planner/nuplan_simpl_planner.yaml) 接入。 |
| [test_trajectory.py](../experiments/nuplan_simpl/test_trajectory.py) | 各 `test_*` 单测用例 | 验证导数、坐标与时间契约、滚动 LQR 闭环、消融、checkpoint、非有限回退和 Hydra 实例化。 |
| [smoke.py](../experiments/nuplan_simpl/smoke.py) | `memory_inputs()`、`gpkg_inputs()`、`run_smoke()` | 用内存合成路口或本地真实地图做前向连通性、耗时与缓存读写冒烟检查。 |
| [test_vectorizer.py](../experiments/nuplan_simpl/test_vectorizer.py) | 各 `test_*` 单测用例 | 验证坐标、遮挡、路由/灯态、RPE、空和单实例；验证动静配额隔离、融合输出响应、缓存往返与拒绝旧 schema。 |
| [simpl.py](../third_party/SIMPL/simpl/simpl.py) | `ActorNet`、`LaneNet`、`FusionNet`、`MLPDecoder`、`Simpl` | 上游 SIMPL 核心网络：双流特征提取 → 4 层对称注意力融合 → 6 模态五次 Bézier 曲线解码。 |

```mermaid
flowchart TD
    A["nuPlan 单帧输入<br/>PlannerInitialization (地图、路由 ID) + PlannerInput (历史轨迹、当前红绿灯、时间戳)"]
    B["scene_to_simpl() → SceneFeatures (单场景定长 NumPy)<br/>actors [32,20,15] | lanes [128,10,13] | statics [64,6]：float32<br/>三组 mask [32]/[128]/[64]：bool；各自 centers 与 directions：float32"]
    C["save / load_feature_cache() (可选离线缓存)<br/>内容寻址压缩 NPZ v2；保持数组 shape 与 dtype"]
    D["pack(scenes) → CPU PyTorch 变长 Batch<br/>ACTORS [Na,15,20] | LANES [Nl,10,13] | STATICS [Ns,6]：float32<br/>三组逐场景 IDCS：int64；RPE：B 个 [5,Nb,Nb] float32"]
    P["NuPlanSimpl.pre_process()：搬至目标 device，形状不变"]
    E["NuPlanSimpl.forward()<br/>ActorNet [Na,128] + LaneNet [Nl,128] + StaticNet [Ns,128]<br/>复用 FusionNet 投影及四层 SFT；按 Actor / Lane / Static 融合<br/>切片动态 Actor → MLPDecoder：每场景 [a_b,6,8,2] 与 [a_b,6]"]
    F["Simpl.post_process() / ego_predictions()<br/>取出每场景第 0 号实例（自车）：traj_pred [B, 6, 8, 2]，prob_pred [B, 6]"]

    O["NuPlanSimplPlanner: 从控制点和概率选 Top-1"]
    T["trajectory.py: 0.1 s 物理时间网格<br/>真实当前锚点 + 40 个未来世界系后轴状态"]
    L["InterpolatedTrajectory → nuPlan LQRTracker"]

    A --> B
    B -->|离线训练缓存| C --> D
    B -->|在线闭环直连| D
    D -->|在线先消融，再推理| P --> E
    E --> F
    E --> O --> T --> L
```

> **符号约定**：`B` 为 batch 场景数；第 `b` 个场景有 `a_b` 个动态 Actor（含自车）、`l_b` 个车道块和 `s_b` 个静态障碍物，节点总数 `N_b = a_b + l_b + s_b`。整个 batch 的各流有效数为 `N_a = Σ a_b`、`N_l = Σ l_b`、`N_s = Σ s_b`。

---

## 2. 三级坐标系设计（写 GT 标签时最关键的一节）

SIMPL 之所以轻量高效，核心在于**“实例内部特征用各自的局部坐标系（保证旋转平移不变性），实例之间的相对位置靠 RPE 矩阵描述”**。代码里共有三级坐标系：

### 2.1 三级坐标系定义
1. **世界系（Global Frame）**
   - nuPlan 原始地图与定位坐标系（单位：米、弧度）。
   - **注意取值基准**：自车取**后轴中心** `EgoState.rear_axle`，其他动态目标和静态障碍都取**检测框几何中心** `obj.center`。
2. **自车场景系（Scene Frame）**
   - 以**当前帧自车后轴** `origin = [x_e, y_e, θ_e]` 为原点，`+x` 指向当前车头方向。
   - `vectorizer.py` 采用**行向量右乘**约定：
     ```python
     # R(θ) = [[cosθ, -sinθ], [sinθ, cosθ]]
     p_local = (p_world - origin[:2]) @ R(origin[2])      # world_to_local
     p_world = p_local @ R(origin[2]).T + origin[:2]      # local_to_world
     v_local = v_world @ R(origin[2])                     # 速度向量只旋转、不平移
     ```
   - `SceneFeatures` 的 `actor_*`、`lane_*`、`static_*` 中各自的 `centers` 与 `directions` 都表示在**自车场景系**，供 `pack()` 计算 RPE。
3. **实例局部系（Instance Frame）**
   - **每个 Actor 内部（`actors` 张量）**：以该目标**当前帧自身的位置为原点、当前帧自身朝向 `θ_i` 为 `+x` 轴**。整段 2s 历史统一向当前帧的 `θ_i` 旋转，这样目标转弯时的历史轨迹在同一组局部坐标轴下连续可比。
   - **每条车道块内部（`lanes` 张量）**：每块采样 11 个等弧长顶点 `points[0..10]`，以中间顶点 `points[5]` 为原点、中心段切线方向 `θ_l` 为 `+x` 轴，把 10 段有向折线转到车道块自身局部系。
   - **每个静态障碍物（`_fill_statics()`）**：实例局部原点是当帧检测框 `obj.center`，局部 +x 沿其 `pose.heading`；长宽已沿框轴给出，不再旋转，没有历史位移通道。场景系锚点是 `static_centers[i] = world_to_local(pose.array, origin)`，方向为 `static_directions[i] = (cos(pose.heading - θ_e), sin(pose.heading - θ_e))`。

### 2.2 训练构造 GT 标签时的直接结论
- **自车 GT（G1 用代码 B1，G2 用 B3，G3/G4 冻结复用 G2）**：自车 GT 与通道掩码无关。自车固定排在 `actor_index = 0`，它的“实例局部系”和“自车场景系”**完全重合**。因此：
  - **训练时**：用 `world_to_local(ego_future_rear_axle_xy, scene.origin)` 生成自车 GT；先按第 6 节对齐采样时刻，再与预测算 Loss。
  - **闭环时**：直接用 `local_to_world(selected_traj_xy, scene.origin)` 就能把模型选出的轨迹还原回世界系后轴坐标。
- **周车 GT（G4 动作条件动态 RPE 推演头）注意区分基准**：
  - 如果直接读取或监督上游 `MLPDecoder` 对周车的原始输出，它处于**每辆周车各自的当前实例局部系**（原点为周车当前 `obj.center`，朝向为 `θ_i`），转回场景系需做 `q_scene = q_inst @ R(θ_i - θ_e).T + actor_centers[i]`。
  - G4 计划在当前自车场景系回归周车中心二维未来坐标（0.5–4.0 s），另建按 track token 对齐的 GT 与有效掩码，不改 G2 的自车监督缓存。

---

## 3. 输入特征怎么矢量化（`vectorizer.py`）

### 3.1 历史对齐与周车筛选逻辑
1. **固定 20 帧历史网格（`-1.9s ~ 0.0s`，步长 `0.1s`）**：以当前帧时间 `anchor_time_us` 为基准向前推 20 个目标时刻。每个时刻向左寻找最近一帧历史数据，若时间差 `≤ 50ms` 则匹配成功；若超过 `50ms`（丢帧或历史刚开始）则记为空缺，**不做插值补齐**。
2. **动态目标筛选与排序（`_tracked_samples()` / `_fill_actors()`）**：只保留 `AGENT_TYPES`，ego 单独构建且排第 0 位。只在**当前帧可见**的动态检测中筛选距自车后轴 `≤100 m` 的对象，按距离、key 排序，最多保留 **31 个**非自车 Actor。历史通过同一 `track_token` 关联，无 track token 的检测只用当前帧。静止车辆仍按 VEHICLE 编码，不用速度阈值代替类别。
3. **跨遮挡安全差分**：只有当前帧和紧邻上一帧都观测到同一目标时，才计算帧间位移 `dx, dy`（`step_valid = 1`），避免目标被遮挡几帧重现后算出突变的假位移。
4. **速度提取**：优先使用传感器/跟踪器自带的速度（注意 nuPlan 中自车原始速度是车体系，代码已先转成世界系再统一旋转；周车原始速度本身就是世界系）；若缺失原生速度且上一帧有效，则用帧间位移差除以真实时间差回退计算。

### 3.2 动态 Actor 15 维特征通道表（形状：`[32, 20, 15]`）
无效实例行或缺失的历史时间步，15 个通道全部填 `0`。顺序来自 `ACTOR_CHANNELS` / `_actor_features()`：

| 通道索引 | 名称 | 单位 | 含义说明 |
| :---: | :--- | :---: | :--- |
| `0, 1` | `dx, dy` | m | 实例局部系下相对上一帧（`0.1s` 前）的位移；首帧或上一帧缺测时为 `0`。 |
| `2, 3` | `vx, vy` | m/s | 实例局部系下的速度分量。 |
| `4, 5` | `heading_cos, heading_sin` | - | 历史帧朝向相对当前帧锚点朝向夹角 `(θ_k - θ_i)` 的余弦和正弦（当前帧恒为 `1, 0`）。 |
| `6, 7` | `length, width` | m | 自车轮廓或目标 3D 框的长、宽。 |
| `8 ~ 11` | 4 类语义 One-Hot | 0/1 | 依次为：`vehicle`、`pedestrian`、`bicycle`、`ego`。 |
| `12` | `observed` | 0/1 | 该历史时刻是否有有效位姿观测。 |
| `13` | `step_valid` | 0/1 | 当前帧与上一相邻帧是否连续有效（标识 `dx, dy` 是否由真实相邻差分算出）。 |
| `14` | `velocity_valid` | 0/1 | 当前帧速度是否有效（来自原生观测或合法差分回退）。 |

### 3.3 静态障碍物 6 维单帧特征通道表（形状：`[64, 6]`）

`_fill_statics()` 只检查最后一帧 `DetectionsTracks`，按 `obj.token` 遍历并以 `(track_token is None, track_token or token)` 保留首个有效位姿；无跟踪 ID 的输出标记为 `detection:<token>`。对有限位姿，在 `100 m` 欧氏半径内按 `(distance, key)` 排序并用独立 `max_statics=64` 截断。锥桶再多也不参与动态 Actor 排序或历史关联，不会挤掉远处仍在范围内的动态对象。非有限或非正的长宽单独置零；padding 行全零且 `static_mask=False`。顺序来自 `STATIC_CHANNELS`：

| 索引 | 名称 | 单位 | 有效行含义 |
| :---: | :--- | :---: | :--- |
| `0` | `length` | m | 当前检测框长。 |
| `1` | `width` | m | 当前检测框宽。 |
| `2` | `traffic_cone` | 0/1 | 锥桶类别。 |
| `3` | `barrier` | 0/1 | 路障类别。 |
| `4` | `czone_sign` | 0/1 | 施工标牌类别。 |
| `5` | `generic_object` | 0/1 | 通用静态物类别。 |

### 3.4 地图、路由与红绿灯 13 维特征通道表（形状：`[128, 10, 13]`）
1. **裁剪与切块**：以自车为中心取 `200m × 200m`（半径 `100m` 方框）内的普通车道（`LANE`）与路口连接道（`LANE_CONNECTOR`）中心线。裁剪后按原车道行驶方向排好序，将每条长折线均匀切成每段不超过 `30m` 的块；每块等弧长采 **11 个点**，连成 **10 个有向小线段 token**。按离自车由近到远最多保留 **128 块**。
2. **路由与冲突车道保留**：所属 `roadblock_id` 在导航路线 `route_roadblock_ids` 内则标 `is_on_route = 1`。**不在路由上的车道不会被删掉**，以便保留对向直行、侧向汇入等潜在冲突车道供交互建模使用。
3. **红绿灯匹配**：只读取时间戳等于当前帧 `time_us` 的信号灯记录，通过 `lane_connector_id` 绑定到对应的路口连接道上。

| 通道索引 | 名称 | 单位 | 含义说明（索引 `5~12` 在同一车道块的 10 个线段上取值相同） |
| :---: | :--- | :---: | :--- |
| `0, 1` | `mid_x, mid_y` | m | 小线段中点在该车道块局部系下的坐标。 |
| `2, 3` | `unit_dx, unit_dy` | - | 小线段在该车道块局部系下的单位方向向量。 |
| `4` | `length` | m | 小线段的实际弦长。 |
| `5, 6` | `lane, lane_connector` | 0/1 | 道路类型 One-Hot：普通车道 `[1, 0]`，路口连接道 `[0, 1]`。 |
| `7` | `is_on_route` | 0/1 | 是否位于自车导航路由上。 |
| `8 ~ 11` | `red, yellow, green, unknown` | 0/1 | 灯色 One-Hot（普通车道或无灯态记录时默认标在 `unknown=1`）。 |
| `12` | `light_valid` | 0/1 | 当帧是否有信号灯记录绑定到该连接道（用它区分“无红绿灯 `[0,0,0,1,0]`”与“有灯但状态未知 `[0,0,0,1,1]`”）。 |

---

## 4. 离线缓存、去 Padding 打包与静态 RPE

### 4.1 内容寻址缓存（`cache.py`）
- `SCHEMA_VERSION = 2`，元数据新增 `static_channels` 和 `static_ids`（ID 是元数据，不是数组）；`statics`、`static_mask`、`static_centers` 和 `static_directions` 由 `_ARRAY_FIELDS` 纳入。文件键覆盖确定性 JSON 元数据，以及各数组名称、dtype、shape 和字节流；元数据包括转换器源码哈希、地图标识、配置、三流通道和有效实例 ID。有效特征的路由、灯态或静态物变动都会改变文件键。
- 先写同目录临时文件再原子替换目标路径；读取使用 `allow_pickle=False`，核对版本和三套通道名。**v1 缓存会被拒绝，须重新矢量化**；不能靠补空 `STATICS` 将旧 Actor 的 19 通道恢复成新契约。

### 4.2 去 Padding 打包（`model.py: pack`）
`pack(scenes)` 分别用 `actor_mask`、`lane_mask` 与 `static_mask` 去掉实例 padding；历史时间槽不会被裁剪：
- **Actor 拼接**：取出各场景有效行并转置通道维，拼成 `ACTORS [N_a, 15, 20]`（适配 PyTorch `Conv1d` 的 `[Batch, Channel, Time]` 格式），用 `ACTOR_IDCS`（长度 `B` 的索引列表）记录每个场景在 `N_a` 中占哪几行，且每个场景的 `ACTOR_IDCS[b][0]` 必为自车。
- **Lane 拼接**：取出各场景有效车道块拼成 `LANES [N_l, 10, 13]`，用 `LANE_IDCS` 记录边界。
- **Static 拼接**：取出各场景有效静态行拼成 `STATICS [N_s, 6]`，用独立偏移维护 `STATIC_IDCS`。无静态节点的场景保留空索引；全 batch 无静态物时张量是 `[0,6]`。

### 4.3 静态相对位姿编码（`model.py: scene_rpe`）
同一场景的有效节点严格按 **Actor → Lane → Static** 排成 `N_b` 个节点。无静态物时 Actor/Lane 的 RPE 与原公式逐元素一致。对任意一对“目标节点 `t` ← 源节点 `s`”，设场景系中心位移 `r = c_s - c_t`、距离 `d = ‖r‖`、单位连线方向 `w = r / (d + 1e-10)`，构造 `[5, N_b, N_b]` 的相对几何特征：
- **通道 0, 1**：源节点朝向 `u_s` 与目标节点朝向 `u_t` 夹角的 `cos` 和 `sin`；
- **通道 2, 3**：源节点朝向 `u_s` 与节点连线方向 `w` 夹角的 `cos` 和 `sin`；
- **通道 4**：缩放距离 `d * (2.0 / 100.0)`（100 米对应数值 2.0）。

RPE 和 SFT 的点对张量随有效节点数平方增长。默认满配额时场景节点上限由旧双流的 160 增到 224；这不是显存实测，密集施工区延迟和峰值占用仍须在目标设备评估。

---

## 5. SIMPL 网络结构与三处本地兼容补丁

### 5.1 网络内部怎么跑
`build_model()` 基于上游 `AdvCfg` 实例化本地子类 `NuPlanSimpl(Simpl)`，设 `in_actor=15`、`in_lane=13`、`in_static=6`、`d_static=d_lane=128`，预测步数默认 `8`，保留五次 Bézier。初始化与训练前需检查 checkpoint 的输入层形状与新增静态分支；旧 checkpoint 不可直接严格加载。

1. **`ActorNet`（时序特征提取）**：`[N_a, 15, 20]` 经过 3 尺度一维残差金字塔（FPN，时间维 `20 → 10 → 5` 再上采样融合回 `20`），取最后一帧特征得到每个参与者的向量 `[N_a, 128]`。
2. **`LaneNet`（车道折线聚合）**：`[N_l, 10, 13]` 经两层 PointNet 风格的逐段 MLP + 最大池化聚合，得到每条车道块的向量 `[N_l, 128]`。
3. **`StaticNet`（单帧编码）**：两次 Linear → LayerNorm → ReLU，`[N_s,6] → [N_s,128] → [N_s,128]`；空输入返回 `[0,128]`，随后 `proj_static` 投影到融合宽度。
4. **`NuPlanSimpl.forward()`（4 层 SFT）**：复用上游 `FusionNet` 的 Actor/Lane/RPE 投影与 `fuse_scene`，但在本地造三流节点序列。每个场景拼出 `[N_b,128]`，将 `[5,N_b,N_b]` 变为 `[N_b,N_b,5]` 投影为边，按 8 头做 4 层多头注意力（前三层更新边）。仅将融合结果的 `out[:len(a_idcs)]` 拼回，Map 与 Static 不进入 decoder 或规划中的动态 Top-M。
5. **`MLPDecoder`（多模态 Bézier 解码）**：只把融合后的 Actor 特征 `[N_a,128]` 送入解码头，得到六模态概率、各模态的六个二维控制点及八点 XY 回归。按场景拆回后，`res_cls[b]` 为 `[a_b,6]`，`res_reg[b]` 为 `[a_b,6,8,2]`，辅助速度和控制点分别为 `[a_b,6,8,2]` 和 `[a_b,6,6,2]`。
6. **`post_process` / `ego_predictions`**：每个场景取第 0 个 Actor 并堆叠成 `traj_pred [B,6,8,2]`、`prob_pred [B,6]`。全 Actor 预测可从 `post_process` 的 `out_raw` 取到，`ego_predictions` 不返回它。

`pre_process()` 复用上游五字段搬运后再搬 `STATICS` 和 `STATIC_IDCS`；未提供静态字段时兜底为空。该兜底只适用于已经符合 **15 通道 Actor** 及无静态 RPE 的 packed 输入，不是 schema 或权重迁移。

### 5.2 `model.py` 里那三个小补丁是干嘛的？
为了不动 `third_party/SIMPL` 上游源码就能在 Python 3.9+ 和极端边缘场景下稳定运行，`model.py` 加了三处轻量包装：
1. **`_legacy_gcd()`**：上游老代码写了 `from fractions import gcd`（Python 3.9 已移除），导入时临时挂载 `math.gcd` 解决报错。
2. **`_keep_lane_axis` Hook**：上游 `LaneNet` 用了无参 `.squeeze()`，当整个 batch 恰好只有 1 条车道块时，会把 `[1, 1, 128]` 压成一维 `[128]` 导致维度崩溃，Hook 自动将其恢复为 `[1, 128]`。
3. **`_keep_scene_axis` Hook**：场景只有自车、无其他 Actor、Lane 或 Static（`N_b=1`）时，给每层 SFT 的 `.squeeze()` 结果恢复节点维。

无 Lane 的整个 batch 另在本地跳过 LaneNet，直接构造 `[0,128]` 的融合特征，规避旧版 PyTorch 的零批次池化限制。

---

## 6. 训练与闭环的 5 个接口约定

以下区分上游默认设置与本地训练及 Planner 已实现的物理时间适配。

### 注意点 1：Bézier 默认 8 个采样点的时间轴对齐
- **上游现状**：`MLPDecoder` 生成采样矩阵时写的是 `ts = np.linspace(0.0, 1.0, 8, endpoint=True)`，即无量纲参数为 `[0, 1/7, 2/7, ..., 1]`（**第 0 个点对应 `t=0` 当前时刻，间隔是 `4.0/7 ≈ 0.571s`，而不是 `[0.5s, 1.0s, ..., 4.0s]`！**）。
- **推荐做法**：我们在写训练和规划器包装层时，直接取解码器输出的五次 Bézier 控制点 `param [..., 6, 2]`（或者把采样参数改成 `u = [1/8, 2/8, ..., 8/8]`，也可设 `future_steps=9` 对应 `0.0s ~ 4.0s` 并取后 8 个点），让模型输出点严格对齐物理时刻 **`[0.5s, 1.0s, 1.5s, ..., 4.0s]`**，并可以用更密的 `0.1s` 网格平滑采样喂给 LQR 跟踪器。

### 注意点 2：上游自带的速度辅助输出差了 5 倍缩放
- **上游现状**：`MLPDecoder.forward` 第 542 行计算解析导数速度时硬编码除以了 `(self.future_steps * 0.1)`（源自 Argoverse 数据集 `0.1s` 步长假设）。当 `future_steps=8` 代表 `4.0s` 时域时，它除以的是 `0.8s` 而不是 `4.0s`，算出来的速度数值偏大 **5 倍**。
- **推荐做法**：求物理速度时，统一对 Bézier 一阶导 `dp/du` 显式除以真实预测总时长 **`4.0s`**（`v = (dp/du) / 4.0`）。

### 注意点 3：分类头输出的已经是 Softmax 概率，不是 Logits
- **上游现状**：`MLPDecoder.forward` 第 536 行已经执行了 `cls = F.softmax(cls, dim=1)`，所以 `prob_pred` 是归一化后的概率（和为 1）。
- **推荐做法**：写 Winner-Take-All 模态分类损失时，**不要再用 `F.cross_entropy`**（否则相当于做了两次 Softmax 导致梯度衰减），应直接使用负对数似然：`F.nll_loss(torch.log(prob_pred.clamp_min(1e-6)), winner_idx)`。

### 注意点 4：G1–G4 底层通道掩码与缓存
- `SceneFeatures` 的车道特征已经把路由放在通道 `7`，红绿灯放在通道 `8~12`。
- 离线只需提取**一份完整缓存**，在训练 DataLoader 打包出 `batch["LANES"]` 副本后按代码枚举屏蔽输入通道，无需按组重提三流特征：
  - **B1（G1，无路由、无灯态）**：`lanes[..., 7:13] = 0`
  - **B2（仅保留单测覆盖，仅路由）**：`lanes[..., 8:13] = 0`
  - **B3（G2/G3/G4，路由与灯态）**：保持原样不置零。

### 注意点 5：封装 `InterpolatedTrajectory` 接入 LQR 闭环的顺序
nuPlan 的 `LQRTracker` 需要一条**带绝对微秒时间戳、包含当前帧真实起点、且带航向角与车体系速度**的世界系后轴轨迹：
1. 选出最高概率候选曲线，在默认 `0.1s` 网格上采样自车局部系位置 `(x, y)` 与切向导数 `(vx, vy)`；
2. 用 `local_to_world` 把位置转回世界系后轴坐标；运动平稳时用曲线切线 `atan2(dy, dx) + origin[2]` 恢复世界航向角，低速/停车时保持上一有效航向防止抖动；
3. 第 0 个点直接放 `planner_input.history.ego_states[-1]`（当前真实自车状态，时间 `anchor_time_us`），后续点按 `anchor_time_us + t_offset_us` 构造 `EgoState.build_from_rear_axle(...)`，最后包进 `InterpolatedTrajectory` 返回即可。

这里的 41 点指默认轨迹输出（含真实首帧）。预测非有限只走约定的直线减速参考；有限预测即使起点不连续或不可行也不会被该规则拦截。闭环冒烟不能替代训练、可行性约束或安全验收。
