# SIMPL 矢量化与前向架构梳理

这份文档梳理 `experiments/nuplan_simpl/` 与上游 `third_party/SIMPL/` 的现有代码结构，帮你快速看清：**一帧 nuPlan 仿真数据是怎么变成张量喂进 SIMPL 网络的，以及下一步写训练脚本和闭环规划器时怎么无缝对接。**

- **当前已完成**：单帧输入矢量化（Actor + Map + 路由 + 红绿灯）→ NPZ 特征缓存 → 去 Padding 打包与静态相对位姿编码（RPE）→ SIMPL 前向输出自车 6 条候选轨迹与概率。
- **下一步待开发**：离线提取未来 4s 真值标签（GT）、训练损失函数、轨迹选优及封装 `InterpolatedTrajectory` 接入 LQR 闭环跟踪。

---

## 1. 模块分工与端到端数据流

**一句话概览**：`vectorizer.py` 负责把一帧 nuPlan 数据转成**定长 NumPy 数组**；`cache.py` 负责落盘缓存；`model.py` 负责去掉无效空行、拼成 batch 并调用上游 `SIMPL` 网络算出自车轨迹。

| 文件 | 核心函数 / 类 | 作用说明 |
| :--- | :--- | :--- |
| [vectorizer.py](../experiments/nuplan_simpl/vectorizer.py) | `scene_to_simpl()`、`SceneFeatures`、`world_to_local()` / `local_to_world()` | 以当前自车后轴为原点，提取周围目标 2s 历史与周围 100m 车道、路由、红绿灯，输出定长 NumPy 特征。 |
| [cache.py](../experiments/nuplan_simpl/cache.py) | `save_feature_cache()`、`load_feature_cache()` | 按特征内容与配置生成 SHA256 文件名，将单帧 `SceneFeatures` 存为压缩 `.npz` 文件。 |
| [model.py](../experiments/nuplan_simpl/model.py) | `pack()`、`scene_rpe()`、`build_model()`、`ego_predictions()` | 剔除无效 Padding 行，计算节点间 `[5, N, N]` 相对位姿矩阵，加载适配后的 `Simpl` 模型并输出自车预测。 |
| [smoke.py](../experiments/nuplan_simpl/smoke.py) | `memory_inputs()`、`gpkg_inputs()`、`run_smoke()` | 用内存合成路口或本地真实地图做前向连通性、耗时与缓存读写冒烟检查。 |
| [test_vectorizer.py](../experiments/nuplan_simpl/test_vectorizer.py) | 各 `test_*` 单测用例 | 验证坐标正逆变换、遮挡差分、灯态与路由编码、RPE 计算及极端单实例前向。 |
| [simpl.py](../third_party/SIMPL/simpl/simpl.py) | `ActorNet`、`LaneNet`、`FusionNet`、`MLPDecoder`、`Simpl` | 上游 SIMPL 核心网络：双流特征提取 → 4 层对称注意力融合 → 6 模态五次 Bézier 曲线解码。 |

```mermaid
flowchart TD
    A["nuPlan 单帧输入<br/>PlannerInitialization (地图、路由 ID) + PlannerInput (历史轨迹、当前红绿灯、时间戳)"]
    B["scene_to_simpl() → SceneFeatures (单场景定长 NumPy)<br/>actors: [32, 20, 19] | lanes: [128, 10, 13]<br/>actor_mask: [32] | lane_mask: [128] | centers & directions"]
    C["save / load_feature_cache() (可选离线缓存)<br/>内容寻址压缩 .npz"]
    D["pack(scenes) → 变长紧凑 Batch (PyTorch Tensor)<br/>ACTORS: [Na, 19, 20] | LANES: [Nl, 10, 13]<br/>ACTOR_IDCS / LANE_IDCS (记录每场景切片范围) | RPE: B 个 [5, Nb, Nb]"]
    E["Simpl.forward() → 全场景预测<br/>ActorNet + LaneNet → FusionNet (4层交互融合) → MLPDecoder (6模态 Bézier)"]
    F["Simpl.post_process() / ego_predictions()<br/>取出每场景第 0 号实例（自车）：traj_pred [B, 6, 8, 2]，prob_pred [B, 6]"]

    A --> B
    B -->|离线训练缓存| C --> D
    B -->|在线闭环直连| D
    D --> E --> F
```

> **符号约定**：`B` 为 batch 内的场景数；第 `b` 个场景有 `a_b` 个有效交通参与者（含自车）和 `l_b` 条有效车道块，节点总数 `N_b = a_b + l_b`；整个 batch 拼接后的有效目标总数为 `N_a = Σ a_b`，有效车道块总数为 `N_l = Σ l_b`。

---

## 2. 三级坐标系设计（写 GT 标签时最关键的一节）

SIMPL 之所以轻量高效，核心在于**“实例内部特征用各自的局部坐标系（保证旋转平移不变性），实例之间的相对位置靠 RPE 矩阵描述”**。代码里共有三级坐标系：

### 2.1 三级坐标系定义
1. **世界系（Global Frame）**
   - nuPlan 原始地图与定位坐标系（单位：米、弧度）。
   - **注意取值基准**：自车取**后轴中心** `EgoState.rear_axle`，周车取**检测框几何中心** `obj.center`。
2. **自车场景系（Scene Frame）**
   - 以**当前帧自车后轴** `origin = [x_e, y_e, θ_e]` 为原点，`+x` 指向当前车头方向。
   - `vectorizer.py` 采用**行向量右乘**约定：
     ```python
     # R(θ) = [[cosθ, -sinθ], [sinθ, cosθ]]
     p_local = (p_world - origin[:2]) @ R(origin[2])      # world_to_local
     p_world = p_local @ R(origin[2]).T + origin[:2]      # local_to_world
     v_local = v_world @ R(origin[2])                     # 速度向量只旋转、不平移
     ```
   - `SceneFeatures` 里的 `actor_centers`、`actor_directions`、`lane_centers`、`lane_directions` 全部存放在这个**自车场景系**下，专门用来计算 `RPE`。
3. **实例局部系（Instance Frame）**
   - **每个 Actor 内部（`actors` 张量）**：以该目标**当前帧自身的位置为原点、当前帧自身朝向 `θ_i` 为 `+x` 轴**。整段 2s 历史统一向当前帧的 `θ_i` 旋转，这样目标转弯时的历史轨迹在同一组局部坐标轴下连续可比。
   - **每条车道块内部（`lanes` 张量）**：每块采样 11 个等弧长顶点 `points[0..10]`，以中间顶点 `points[5]` 为原点、中心段切线方向 `θ_l` 为 `+x` 轴，把 10 段有向折线转到车道块自身局部系。

### 2.2 训练构造 GT 标签时的直接结论
- **自车 GT（B1–B3）非常简单**：自车固定排在 `actor_index = 0`，它的“实例局部系”和“自车场景系”**完全重合**。因此：
  - **训练时**：直接用 `world_to_local(ego_future_rear_axle_xy, scene.origin)` 生成自车 GT 标签，即可与 `traj_pred [B, 6, 8, 2]` 直接算 Loss。
  - **闭环时**：直接用 `local_to_world(selected_traj_xy, scene.origin)` 就能把模型选出的轨迹还原回世界系后轴坐标。
- **周车 GT（B4–B6）注意区分基准**：
  - 如果直接读取或监督上游 `MLPDecoder` 对周车的原始输出，它处于**每辆周车各自的当前实例局部系**（原点为周车当前 `obj.center`，朝向为 `θ_i`），转回场景系需做 `q_scene = q_inst @ R(θ_i - θ_e).T + actor_centers[i]`。
  - 如果我们后续新建的 B4–B6 动作条件推演头统一在自车场景系下工作，只需在 DataLoader 里约定好坐标系即可。

---

## 3. 输入特征怎么矢量化（`vectorizer.py`）

### 3.1 历史对齐与周车筛选逻辑
1. **固定 20 帧历史网格（`-1.9s ~ 0.0s`，步长 `0.1s`）**：以当前帧时间 `anchor_time_us` 为基准向前推 20 个目标时刻。每个时刻向左寻找最近一帧历史数据，若时间差 `≤ 50ms` 则匹配成功；若超过 `50ms`（丢帧或历史刚开始）则记为空缺，**不做插值补齐**。
2. **周车筛选与排序**：只在**当前帧可见**的目标中筛选距自车后轴 `≤ 100m` 的对象，按距离从近到远排序，最多保留 **31 个**周围目标（加上排第 0 位的自车，凑满 `max_actors = 32`）。历史帧通过 `track_token` 跨帧串联同一目标。
3. **跨遮挡安全差分**：只有当前帧和紧邻上一帧都观测到同一目标时，才计算帧间位移 `dx, dy`（`step_valid = 1`），避免目标被遮挡几帧重现后算出突变的假位移。
4. **速度提取**：优先使用传感器/跟踪器自带的速度（注意 nuPlan 中自车原始速度是车体系，代码已先转成世界系再统一旋转；周车原始速度本身就是世界系）；若缺失原生速度且上一帧有效，则用帧间位移差除以真实时间差回退计算。

### 3.2 Actor 19 维特征通道表（形状：`[32, 20, 19]`）
无效实例行或缺失的历史时间步，19 个通道全部填 `0`。有效时间步的通道定义如下：

| 通道索引 | 名称 | 单位 | 含义说明 |
| :---: | :--- | :---: | :--- |
| `0, 1` | `dx, dy` | m | 实例局部系下相对上一帧（`0.1s` 前）的位移；首帧或上一帧缺测时为 `0`。 |
| `2, 3` | `vx, vy` | m/s | 实例局部系下的速度分量。 |
| `4, 5` | `heading_cos, heading_sin` | - | 历史帧朝向相对当前帧锚点朝向夹角 `(θ_k - θ_i)` 的余弦和正弦（当前帧恒为 `1, 0`）。 |
| `6, 7` | `length, width` | m | 自车轮廓或目标 3D 框的长、宽。 |
| `8 ~ 15` | 8 类语义 One-Hot | 0/1 | 依次为：`vehicle`, `pedestrian`, `bicycle`, `traffic_cone`, `barrier`, `czone_sign`, `generic_object`, `ego`。 |
| `16` | `observed` | 0/1 | 该历史时刻是否有有效位姿观测。 |
| `17` | `step_valid` | 0/1 | 当前帧与上一相邻帧是否连续有效（标识 `dx, dy` 是否由真实相邻差分算出）。 |
| `18` | `velocity_valid` | 0/1 | 当前帧速度是否有效（来自原生观测或合法差分回退）。 |

### 3.3 地图、路由与红绿灯 13 维特征通道表（形状：`[128, 10, 13]`）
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
- `save_feature_cache()` 把 `vectorizer.py` 源码哈希、地图名与版本号、配置参数以及所有特征数组的字节流一起做 SHA256，生成 `<hash>.npz` 文件名。只要改了转换逻辑、路由或灯态，哈希自动变化，不会误读旧缓存。
- 先写同目录临时文件再原子替换目标路径，避免中断留下半截损坏文件；读取强制 `allow_pickle=False`，安全且速度快。

### 4.2 去 Padding 打包（`model.py: pack`）
单个场景里可能只有 8 辆车、60 条车道，直接用 `[B, 32, ...]` 和 `[B, 128, ...]` 会浪费大量空算力。`pack(scenes)` 只保留 `actor_mask` 和 `lane_mask` 为 `True` 的有效实例：
- **Actor 拼接**：取出各场景有效行并转置通道维，拼成 `ACTORS [N_a, 19, 20]`（适配 PyTorch `Conv1d` 的 `[Batch, Channel, Time]` 格式），用 `ACTOR_IDCS`（长度 `B` 的索引列表）记录每个场景在 `N_a` 中占哪几行，且每个场景的 `ACTOR_IDCS[b][0]` 必为自车。
- **Lane 拼接**：取出各场景有效车道块拼成 `LANES [N_l, 10, 13]`，用 `LANE_IDCS` 记录边界。

### 4.3 静态相对位姿编码（`model.py: scene_rpe`）
同一场景内所有有效 Actor（在前）和有效 Lane（在后）排成 `N_b` 个节点。对任意一对“目标节点 `t` ← 源节点 `s`”，设场景系中心位移 `r = c_s - c_t`、距离 `d = ‖r‖`、单位连线方向 `w = r / (d + 1e-10)`，构造 `[5, N_b, N_b]` 的相对几何特征：
- **通道 0, 1**：源节点朝向 `u_s` 与目标节点朝向 `u_t` 夹角的 `cos` 和 `sin`；
- **通道 2, 3**：源节点朝向 `u_s` 与节点连线方向 `w` 夹角的 `cos` 和 `sin`；
- **通道 4**：缩放距离 `d * (2.0 / 100.0)`（100 米对应数值 2.0）。

---

## 5. SIMPL 网络结构与三处本地兼容补丁

### 5.1 网络内部怎么跑
`build_model()` 基于上游 `AdvCfg` 构建模型，仅将输入通道改为 `in_actor=19`、`in_lane=13`，预测步数设为 `future_steps=8`，输出参数化设为五次 Bézier 曲线（`param_out="bezier"`）：
1. **`ActorNet`（时序特征提取）**：`[N_a, 19, 20]` 经过 3 尺度一维残差金字塔（FPN，时间维 `20 → 10 → 5` 再上采样融合回 `20`），取最后一帧特征得到每个参与者的向量 `[N_a, 128]`。
2. **`LaneNet`（车道折线聚合）**：`[N_l, 10, 13]` 经两层 PointNet 风格的逐段 MLP + 最大池化聚合，得到每条车道块的向量 `[N_l, 128]`。
3. **`FusionNet`（4 层对称交互注意力）**：按场景把参与者与车道拼成 `N_b` 个节点，结合 `[N_b, N_b, 5]` 投影出的边特征，做 4 层带边更新的多头注意力（8 头，隐藏维 128），让车与路、车与车充分交换上下文。
4. **`MLPDecoder`（多模态 Bézier 解码）**：只把融合后的 Actor 特征 `[N_a, 128]` 送入解码头，每个目标并行预测 `K=6` 个模态的概率 `cls [N_a, 6]` 和五次 Bézier 曲线的 6 个二维控制点 `param [N_a, 6, 6, 2]`，再乘 Bernstein 基矩阵采样成 8 个轨迹点 `reg [N_a, 6, 8, 2]`。
5. **`post_process` / `ego_predictions`**：从每个场景取出第 0 个目标（自车），堆叠成 `traj_pred [B, 6, 8, 2]` 和 `prob_pred [B, 6]` 返回（全部周车的预测仍保留在 `post_process` 的 `out_raw` 字段里）。

### 5.2 `model.py` 里那三个小补丁是干嘛的？
为了不动 `third_party/SIMPL` 上游源码就能在 Python 3.9+ 和极端边缘场景下稳定运行，`model.py` 加了三处轻量包装：
1. **`_legacy_gcd()`**：上游老代码写了 `from fractions import gcd`（Python 3.9 已移除），导入时临时挂载 `math.gcd` 解决报错。
2. **`_keep_lane_axis` Hook**：上游 `LaneNet` 用了无参 `.squeeze()`，当整个 batch 恰好只有 1 条车道块时，会把 `[1, 1, 128]` 压成一维 `[128]` 导致维度崩溃，Hook 自动将其恢复为 `[1, 128]`。
3. **`_keep_scene_axis` Hook**：同理，当某个极端场景只有自车、周围既无车也无车道（`N_b=1`）时，防止融合层 `.squeeze()` 把节点维压丢。

---

## 6. 下一步写训练与闭环代码时的 5 个关键注意点

在动手写 GT 标签提取、Loss 和 `AbstractPlanner` 之前，有 5 个上游 `SIMPL` 的细节需要提前对齐，避免踩隐蔽 Bug：

### 注意点 1：Bézier 默认 8 个采样点的时间轴对齐
- **上游现状**：`MLPDecoder` 生成采样矩阵时写的是 `ts = np.linspace(0.0, 1.0, 8, endpoint=True)`，即无量纲参数为 `[0, 1/7, 2/7, ..., 1]`（**第 0 个点对应 `t=0` 当前时刻，间隔是 `4.0/7 ≈ 0.571s`，而不是 `[0.5s, 1.0s, ..., 4.0s]`！**）。
- **推荐做法**：我们在写训练和规划器包装层时，直接取解码器输出的五次 Bézier 控制点 `param [..., 6, 2]`（或者把采样参数改成 `u = [1/8, 2/8, ..., 8/8]`，也可设 `future_steps=9` 对应 `0.0s ~ 4.0s` 并取后 8 个点），让模型输出点严格对齐物理时刻 **`[0.5s, 1.0s, 1.5s, ..., 4.0s]`**，并可以用更密的 `0.1s` 网格平滑采样喂给 LQR 跟踪器。

### 注意点 2：上游自带的速度辅助输出差了 5 倍缩放
- **上游现状**：`MLPDecoder.forward` 第 542 行计算解析导数速度时硬编码除以了 `(self.future_steps * 0.1)`（源自 Argoverse 数据集 `0.1s` 步长假设）。当 `future_steps=8` 代表 `4.0s` 时域时，它除以的是 `0.8s` 而不是 `4.0s`，算出来的速度数值偏大 **5 倍**。
- **推荐做法**：求物理速度时，统一对 Bézier 一阶导 `dp/du` 显式除以真实预测总时长 **`4.0s`**（`v = (dp/du) / 4.0`）。

### 注意点 3：分类头输出的已经是 Softmax 概率，不是 Logits
- **上游现状**：`MLPDecoder.forward` 第 536 行已经执行了 `cls = F.softmax(cls, dim=1)`，所以 `prob_pred` 是归一化后的概率（和为 1）。
- **推荐做法**：写 Winner-Take-All 模态分类损失时，**不要再用 `F.cross_entropy`**（否则相当于做了两次 Softmax 导致梯度衰减），应直接使用负对数似然：`F.nll_loss(torch.log(prob_pred.clamp_min(1e-6)), winner_idx)`。

### 注意点 4：B1 / B2 / B3 消融无需重跑特征缓存
- `SceneFeatures` 的车道特征已经把路由放在通道 `7`，红绿灯放在通道 `8~12`。
- 离线只需提取**一份完整缓存**，在训练 DataLoader 打包出 `batch["LANES"]` 副本后按切片置零即可严格对比三组基线：
  - **B1（无路由、无灯态）**：`lanes[..., 7:13] = 0`
  - **B2（仅路由、无灯态）**：`lanes[..., 8:13] = 0`
  - **B3（路由 + 灯态完整版）**：保持原样不置零。

### 注意点 5：封装 `InterpolatedTrajectory` 接入 LQR 闭环的顺序
nuPlan 的 `LQRTracker` 需要一条**带绝对微秒时间戳、包含当前帧真实起点、且带航向角与车体系速度**的世界系后轴轨迹：
1. 选出最优候选曲线，在 `0.1s`（或 `0.5s`）网格上采样自车局部系位置 `(x, y)` 与切向导数 `(vx, vy)`；
2. 用 `local_to_world` 把位置转回世界系后轴坐标；运动平稳时用曲线切线 `atan2(dy, dx) + origin[2]` 恢复世界航向角，低速/停车时保持上一有效航向防止抖动；
3. 第 0 个点直接放 `planner_input.history.ego_states[-1]`（当前真实自车状态，时间 `anchor_time_us`），后续点按 `anchor_time_us + t_offset_us` 构造 `EgoState.build_from_rear_axle(...)`，最后包进 `InterpolatedTrajectory` 返回即可。
