# 外部依赖与版本

此目录用于记录第三方依赖并可放置本地检出的源码。2026-11-23 已核对以下提交指向。实际实验还需登记依赖安装、系统、地图版本、数据和权重指纹。

| 项目 | 计划版本与提交 | 用途 |
| --- | --- | --- |
| nuPlan devkit | `nuplan-devkit-v1.2` · `ce3c323af01c0d7ec5672f7832ef53f9c679aab0` | 官方仿真、指标、场景、LQR 和 nuBoard |
| SIMPL | `2a33314c92f42feee2b1b1b863f394672cd23eca` | 架构和曲线实现参考，依据项目许可证保留归属 |
| nuPlan 数据 | v1.1 日志。mini builder 默认使用 `nuplan-maps-v1.0` | 初期只用日志数据库和高清地图。记录所用分片、目录和实际发布版本 |

[nuPlan devkit](https://github.com/motional/nuplan-devkit/tree/nuplan-devkit-v1.2) · [SIMPL 固定提交](https://github.com/HKUST-Aerial-Robotics/SIMPL/tree/2a33314c92f42feee2b1b1b863f394672cd23eca) · [nuPlan 数据下载](https://nuplan.org/)

先用已装的 Miniconda 搭建隔离环境。官方仿真环境以 devkit 的版本为基线。训练环境在目标 GPU 上单独测可用的 PyTorch 和 CUDA 组合，记录显卡、驱动、PyTorch、CUDA 版本及用于验证的前向、反向。避免直接采用 SIMPL 旧版安装示例的 CUDA/PyTorch 组合。将实际包清单随实验归档。 [nuPlan 安装说明](https://github.com/motional/nuplan-devkit/blob/nuplan-devkit-v1.2/docs/installation.md)
