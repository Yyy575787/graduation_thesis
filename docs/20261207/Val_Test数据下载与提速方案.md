# Val / Test 结构化数据下载与提速方案记录

> [!NOTE]
> **2026-12-09 方案收敛说明。** 课题聚焦本科毕业设计，正式训练和闭环评测仅使用本机 T7 既有的 `nuplan_mini`（64 个 `.db`，训练与留出日志隔离）。下文保留原下载排雷与扩容记录，只作可选历史参考；其中的云端扩容、大包下载与旧组号不再是毕设任务或前置条件。现行口径见[实验设计](../论文方向与详细实验设计.md)。


记录日期：2026-12-07。本机尝试直接拉取 `nuplan-v1.1` 标准评测集压缩包时，受限于跨国单连接吞吐，下载速度过慢，当前暂缓本地整包下载。本文归档待下载清单、排雷结论及三种后续提速执行方案，与 [T7 硬盘数据架构](../20261204/T7硬盘数据架构.md) 和 [详细实验设计](../论文方向与详细实验设计.md#实验条件与数据划分) 配套使用。

## 1. 当前状态与工程影响评估

- **对近期开发零阻塞**：T7 已备齐 `nuplan-v1.1/splits/mini/`（64 个 `.db`，14.35 GB）与四城 HD 地图（1.4 GiB），SQLite 表结构及 `nuplan-devkit` 读取接口与 `val` / `test` / `train` 完全一致。2027-01-31 前的本机轨迹跟踪桥接、GT 标签提取及 B1–B6 双闭环冒烟均直接在 `mini` 上离线推进。
- **本机磁盘红线**：内置系统盘当前可用空间仅约 **69 GiB**，装不下单个 `val` 或 `test` 压缩包；后续无论采用何种方式落盘，下载暂存与解压目录必须直写 `/media/ybw2204/T7/nuplan/archives/staging/`，严禁经过内置盘或 `/tmp`。
- **国内镜像排雷**：经核查，OpenDataLab 平台上托管的 `nuPlan-v1.1` 包（约 14.1 GB）实为 `mini` 子集，不包含完整 `val` 与 `test` 日志，无需重复拉取。

---

## 2. 待获取数据清单速查（纯结构化路线）

本课题只使用结构化 SQLite `.db` 日志与矢量高精地图，**不下载任何相机/激光雷达 `sensor_blobs`**。

| 类别 | 文件 / 上游来源 | 规模与体量 | 目标路径（以 `/media/ybw2204/T7/nuplan/` 为根） | 用途与优先级 |
| :--- | :--- | :--- | :--- | :--- |
| **标准筛选清单** | `tuplan_garage` (`b51d5d0`) `val14_split.yaml`<br>`planTF` (`f540608`) `test14-hard.yaml`<br>`planTF` (`f540608`) `test14-random.yaml` | 合计 **< 1 MB**（分别含 1,118 个 token、272 个 token、14 类分层配置） | `manifests/upstream/` | 冻结标准评测场景清单与 SHA256，随时可秒拉 |
| **验证集日志** | `nuplan-v1.1_val.zip` | **1,381** 个 `.db`<br>压缩包 ~90.3 GiB，解压 ~150–170 GiB | `dataset/nuplan-v1.1/splits/val/` | 支撑 `Val14` 与 `Val14-dev`（训练期验证、门控阈值锁定、切片规则开发，**优先于 Test**） |
| **测试集日志** | `nuplan-v1.1_test.zip` | **1,349** 个 `.db`<br>压缩包 ~89.3 GiB，解压 ~145–160 GiB | `dataset/nuplan-v1.1/splits/test/` | 支撑 `Test14-hard` 与 `Test14-random` 最终冻结盲测及本地 nuBoard 回放 |
| **训练集日志** | `nuplan-v1.1_train_*.zip`（共 9 个城市分包） | **13,180** 个 `.db`<br>压缩包 ~947 GiB，解压 ~1.65 TB | **不全量进 T7**（留云端或仅回传 30–80 GiB `.npz` 特征缓存） | 云端 GPU 训练 B1–B3 提议器与 B4–B6 响应模型 |

---

## 3. 三种下载与提速方案

### 方案 C（首选推荐）：云端主力拉取 / 挂载公共盘 + 本地仅回传代表 `.db`

最省时间与本地带宽的云地协同路径：
1. **云端零等待获取全量数据**：待本机 `mini` 跑通 B1–B6 最小闭环、租用国内算力云服务器（如 AutoDL 等）时，优先直接只读挂载平台内置公共数据集目录；若平台无内置镜像，利用云服务器机房带宽配合多线程下载，10～20 分钟即可拉完 `val` / `test` 及所需 `train` 分包。
2. **本地按需轻量回传**：云端并发跑完 `Val14`、`Test14-hard`、`Test14-random` 后，回传模型权重、Hydra 配置、`.parquet` 指标与 `.nuboard` / `.msgpack.xz` 回放日志；本地只需从云端同步 **nuBoard 离线回放要查看的那十几个代表案例对应的 `.db` 文件（合计仅约 1–2 GiB）** 到 T7 对应 `splits/<split>/` 目录，即可完成本地可视化复核。

### 方案 A：本地 16～32 线程 `HTTP Range` 并发分块续传（适合夜间挂机整包冷备至 T7）

单线程 `wget` / `curl` 跨洋连接易受单流 TCP 窗口和丢包限速，而 nuPlan 官方 AWS S3（`s3://motional-nuplan`）与 CloudFront（`https://d1qinkmu0ju04f.cloudfront.net`）及官网签名直链均支持 `HTTP Range` 多连接并发，通常可提速 **8～16 倍**：
1. **并发工具选择**：
   - 安装 `aria2`（或桌面端 **Motrix**）：
     ```bash
     aria2c -c -x 16 -s 16 -k 10M --file-allocation=none \
       -d /media/ybw2204/T7/nuplan/archives/staging \
       -o nuplan-v1.1_val.zip "<直链或官网登录获取的签名URL>"
     ```
   - 无 `sudo` 权限时：直接用 Python `concurrent.futures` + `Range: bytes=start-end` 编写 16 线程分块断点续传脚本直写 T7。
2. **直连 vs 代理择优**：大体积下载前先用前 10 秒实测绕过系统代理直连（`--no-proxy` / `--noproxy '*'`）与走代理节点的真实吞吐；AWS CloudFront / S3 在国内许多网络环境下直连多线程更快，且避免耗尽代理套餐流量。

### 方案 B：远端 ZIP 尾部索引 + `HTTP Range` 按需抽取指定 `.db`（体积直降 85%～95%）

利用 ZIP 归档尾部 Central Directory 索引与 S3/CloudFront 的 `HTTP Range` 随机读取（如 Python `remotezip` 机制），**无需下载 90 GiB 整包**即可按文件名精准拉取内部部分 `.db`：
1. **操作流程**：先请求远端 `.zip` 末尾数百 KB 解析出内部各 `<log_name>.db` 的字节偏移与压缩长度，再仅对目标 log 发起 `Range` 请求并在本地解压校验。
2. **适用场景**：
   - 本地希望提前构建几十个场景的 **`Val14-dev`** 快调子集（仅需拉取几十个 `.db`，约 3–6 GiB）；
   - 本地希望单独复现 **`Test14-hard`**（272 个场景仅覆盖 `test` split 中约 15% 的 log，约 10–15 GiB）。
3. **口径约束**：正式论文主表的完整 `Val14` 与 `Test14-random`（需在完整 `test` split 1,349 个 `.db` 上按锁定顺序一次性解析冻结）不得用残缺 DB 子集替代，完整跑表仍交由方案 C 云端全量环境或方案 A 完整包执行。

---

## 4. 后续落盘验收清单（执行任一方案入库时必查）

1. **下载前预检**：确认响应为 HTTP `200`/`206` 且 `Content-Length` 符合预期，防止将 `403` 鉴权网页误存为 `.zip`。
2. **完整性与目录平铺**：整包入库须记录字节数与 `SHA256`、通过 ZIP CRC 检查，并将 `.db` 单层平铺到 `dataset/nuplan-v1.1/splits/<val|test>/`（去除压缩包内多余嵌套目录），对照 `third_party/nuplan-devkit/nuplan/planning/script/config/common/splitter/nuplan.yaml` 核对期望文件数（`val` 1,381 个、`test` 1,349 个）。
3. **SQLite 只读检查**：以只读模式（`?mode=ro`）核验 `log`、`ego_pose`、`lidar_box`、`traffic_light_status`、`lidar_pc`、`scenario_tag` 表可读，确认 `log.map_version` 均命中 T7 既有四城地图索引，并在 [T7 硬盘数据架构](../20261204/T7硬盘数据架构.md#验证记录) 登记验收摘要。
