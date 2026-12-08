# 本机 RTX 5060 GPU 环境配置与跨环境权重验收

日期：2026-12-08（北京时间）。**四项验收均通过**：三流 CUDA 前反向、20 项单测、两城真实地图 CUDA 冒烟、GPU → CPU 的 B1 权重互通。

## 1. 双环境与版本

本机 NVIDIA GeForce RTX 5060 Laptop GPU（标称 8 GB，`nvidia-smi` 显示 8151 MiB），驱动 `595.112.07`，compute capability `(12, 0)`。驱动报告的 CUDA 上限为 13.2；实装 PyTorch wheel 使用 CUDA **13.0**，没有升级驱动或安装系统 CUDA Toolkit。

| Conda 环境 | 实装版本 | 分工 |
| --- | --- | --- |
| `simpl-gpu`（新建） | Python 3.10.22；`torch==2.12.0`，导入显示 `2.12.0+cu130`；cuDNN 9.20.0、Triton 3.7.0 | GPU 训练与 AMP、单元/冒烟测试、推理时延和显存基准，导出 CPU 权重。 |
| `nuplan12-sim`（冻结） | Python 3.9.23；PyTorch 1.9.0+cpu | 只读 SQLite，运行官方 CLS-NR / CLS-R、指标聚合和 nuBoard；CPU 加载兼容权重。本次调用 Planner 验收，不启动新闭环。 |

`cu128` 初始下载约 280 kB/s，因速度慢中止，未安装。改用 [PyTorch 2.12 官方 CUDA 13.0 路线](https://pytorch.org/blog/pytorch-2-12-release-blog/)的 [PyPI Linux x86-64 正式 wheel](https://pypi.org/project/torch/2.12.0/#files)，安装前将本机已有 wheel 同 PyPI 发布 SHA-256 逐个核对。安装命令均用 `pip install --no-cache-dir`。首轮导入确认 devkit 的 `observation_type → database.utils.image` 与 LQR 的 Box3D 路径都需 `cv2`，随后仅在 GPU 环境补装 headless 版 OpenCV；未装 `torchvision`、`torchaudio`、`bokeh`、`tornado` 或 `pytorch-lightning`。最终 `pip check` 无缺失或冲突依赖，六个实验模块均可导入。

| 依赖组 | `simpl-gpu` 精确版本 |
| --- | --- |
| 数值 / 地图 | NumPy 1.26.4、SciPy 1.15.3、Shapely 2.1.2、pandas 2.3.3、GeoPandas 1.1.4、Pyogrio 0.13.0、PyProj 3.7.1、Rasterio 1.4.4、PyQuaternion 0.9.9 |
| 配置 / 测试 | Hydra Core 1.3.8、OmegaConf 2.3.1、pytest 9.2.0、tqdm 4.70.1 |
| 图像 / IO | Pillow 12.3.0、Matplotlib 3.10.9、opencv-python-headless 4.11.0.86、requests 2.34.2、urllib3 2.8.0、boto3 1.40.61、aioboto3 15.5.0、retry 0.9.2 |

全量 94 项 [pip 依赖快照](/home/ybw2204/nuplan/exp/exp/simpl-gpu_freeze_20261208.txt)位于 `$NUPLAN_EXP_ROOT/exp/simpl-gpu_freeze_20261208.txt`，不入库。验收时取消继承的 `PYTHONPATH` / `NUPLAN_HYDRA_CONFIG_PATH`，设置 `PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1`，然后按需显式指定项目和两个锁定 checkout。devkit：`ce3c323af01c0d7ec5672f7832ef53f9c679aab0`；SIMPL：`2a33314c92f42feee2b1b1b863f394672cd23eca`。

## 2. CUDA 自检与单测

- `torch.cuda.is_available() == True`，架构列表含原生 `sm_120`。在 `cuda:0` 实跑 Conv1d、LayerNorm、MultiheadAttention、matmul 及 backward，梯度均有限，无 `no kernel image`。
- 固定 `memory_inputs(with_static=True)`，B1 打包输入为 Actor `[2,15,20]`、Lane `[2,10,13]`、Static `[2,6]`。先跑 1 步 FP32，再跑 1 步 FP16 `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`。用固定合成目标构造回归/分类损失，每步检查所有可训练参数的梯度，并核验 AdamW 后每个子模块确有参数改变。

| 精度 | 损失（仅自检） | 梯度与 AdamW |
| --- | ---: | --- |
| FP32 | 2.03211045 | 六个子模块全部梯度非空且有限，六者均有更新 |
| AMP FP16 | 1.38811493 | unscale 后同样全部通过，未跳过更新 |

六个子模块按 `actor_net / lane_net / static_net / proj_static / fusion_net / pred_net` 顺序分别覆盖 424256 / 169472 / 17920 / 16768 / 813696 / 416269 个梯度元素。两步只是执行链路自检，损失不作为过拟合或收敛证据。

`test_vectorizer.py`、`test_trajectory.py`：**20/20 通过（2.43 s）**。114 条弃用警告来自上游 `imp` 和 LQR 的 NumPy 数组转标量；无测试失败。

## 3. 真实地图 CUDA 冒烟

地图采用 nuPlan v1.0，读取 `$NUPLAN_EXP_ROOT/exp/nuboard_b0_maps` 指向的本地 GPKG。临时目录二次链接到已有地图，将 devkit 可能创建的 `.maplocks` 与 NPZ 隔离。**道路几何为真实地图，交通参与者、灯态和历史是构造输入**，没有回放 SQLite 场景。

| 地图 | connector | 有效 Actor / Lane / Static | 矢量化（ms） | pack（ms） | 10 次平均前向（ms） | CUDA 峰值已分配（MiB） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Pittsburgh Hazelwood | 18359 | 2 / 73 / 2 | 39.85 | 1.29 | **3.02** | **65.47** |
| Las Vegas Strip | 63908 | 2 / 128 / 2 | 103.86 | 1.50 | **7.62** | **117.86** |

两城定长 Actor `[32,20,15]`、Lane `[128,10,13]`、Static `[64,6]`，输出 `ego_xy=[1,6,8,2]`、`modes=[1,6]`；NPZ 往返和路线/灯态检查均通过。上游地图层转换发出 `invalid value encountered in cast` 警告，未导致失败。前向口径为热身后、输入已上卡、CUDA 同步测得的模型均值；峰值含计时段中的 PyTorch 已分配张量，不等于整卡驻留、训练显存或端到端时延。

## 4. B1 权重跨环境互通

两步真实更新后，使用原生 `torch.save()` 默认格式写入临时 `.pt`。顶层普通字典含 `model_state_dict`、`ablation_mode="B1"`、`epoch=1`；权重为 `{k: v.detach().cpu() for k, v in model.state_dict().items()}`，不含完整模型、优化器、`Path`、NumPy 标量或 `torch.device`。

GPU 使用 FP32 eval（禁用 TF32）；旧 CPU 环境调用 `NuPlanSimplPlanner(checkpoint_path=..., ablation_mode="B1", device="cpu")`、`initialize()`、`compute_planner_trajectory()`。两侧打包张量摘要一致，CPU 对实际 Planner 消费的预测做逐元素比较：

| 验收项 | 实测 | 判据 |
| --- | ---: | --- |
| `load_state_dict(strict=True)` | 成功；234 个已载张量和 checkpoint 逐元素相同 | 零缺失、零多余、零形状冲突 |
| `control_points` `[1,6,6,2]` 最大绝对误差 | **6.55651092529e-7 m** | < 1e-5 m |
| `probs` `[1,6]` 最大绝对误差 | **8.94069671631e-8** | < 1e-5 |
| 轨迹 | 同选 Top-1 模态 0；41 点 / 4.0 s；无 fallback | 正常生成，不回退 |

原生格式已互通，未增加 `save_checkpoint()` 封装，未修改 `model.py` 或 `planner.py`。只使用可信 checkpoint；Torch 1.9 的 `torch.load()` 会用 pickle 反序列化。此处不是 B1 正式训练、训练权重的完整闭环评分或安全性验收。

## 5. 复现、磁盘与只读核验

本机保留[验收汇总](/home/ybw2204/nuplan/exp/exp/simpl-gpu-acceptance-20261208.gujdpP/acceptance.log)、[CUDA 训练与导出](/home/ybw2204/nuplan/exp/exp/simpl-gpu-acceptance-20261208.gujdpP/gpu-train-export.log)、[CPU 重载](/home/ybw2204/nuplan/exp/exp/simpl-gpu-acceptance-20261208.gujdpP/cpu-checkpoint-reload.log)及[最终只读核验](/home/ybw2204/nuplan/exp/exp/simpl-gpu-acceptance-20261208.gujdpP/final-audit-verified.log)；同目录有单测、两城地图、安装与 SHA-256 日志。T7 挂载后，可在不覆盖原始日志的情况下重跑：

```bash
source "$HOME/nuplan/nuplan12-sim.env"
audit="$NUPLAN_EXP_ROOT/exp/simpl-gpu-acceptance-20261208.gujdpP"
replay=$(mktemp -d "$NUPLAN_EXP_ROOT/exp/simpl-gpu-replay.XXXXXX")
SIMPL_ACCEPTANCE_LOG_DIR="$replay" bash "$audit/run_acceptance.sh"
```

系统盘 `/dev/nvme0n1p7` 的 `df -h` 可用空间由 **70G** 降至 **64G**；按字节快照约 **69.309 → 63.734 GiB**（减少约 **5.575 GiB**），新环境 `du -sh` 为 **5.6G**。验收后删除了本次 Conda 下载缓存、临时 wheel、NPZ 和临时 checkpoint；保留既有共享缓存，只清理本次构建新增的 pip 下载文件。

已比对 `nuplan12-sim` 安装前后 pip 与 Conda 包清单、Conda 历史哈希；个人记录文件哈希和元数据一致。两个上游仓库 `git status -s` 均为空，目录文件 SHA-256 清单未变；既有 B0 及 20261208 仿真目录文件清单与 SHA-256 未变。版本与复现入口另见 [SIMPL 实验 README](../../experiments/nuplan_simpl/README.md)。
