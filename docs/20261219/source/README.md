# 开题报告制图说明

[初稿](../开题报告初稿.md) 使用 `../figures/` 中的 PNG。图 2、图 3 以本目录的 [研究流程 SVG](svg/02-workflow.svg) 和 [系统架构 SVG](svg/03-architecture.svg) 为准。G3 从候选生成直接进入风险选轨，G4 经过动态 RPE 推演。CV 仅用于开环预测评价。图宽 2,400 px，字体为 Noto Sans CJK SC。

## 从 SVG 导出图 2 和图 3

从仓库根目录执行下列命令。导出后如需更新 Word 版，请同步替换正文中的对应图片。

```bash
for name in 02-workflow 03-architecture; do
  gdk-pixbuf-thumbnailer -s 2400 "docs/20261219/source/svg/$name.svg" "docs/20261219/figures/$name.png"
done
```

[draw.py](draw.py) 仍含旧版图 2、图 3 的布局和文字。直接运行会覆盖新版 PNG，加 `--svg` 还会覆盖新版矢量图。如需重绘其余图，请在临时副本中运行，仅取回需要的图。

```bash
workdir=$(mktemp -d)
cp -R docs/20261219/source "$workdir/source"
mkdir -p "$workdir/figures"
/usr/bin/python3 -I "$workdir/source/draw.py" --svg
```

## 从本机原始记录复核数据

下列可选命令会重新生成本目录的 `data.json`。依赖已有 nuplan12-sim、原始训练与闭环运行目录、评分文件和只读的 S2 日志。路径根可由 `NUPLAN_EXP_ROOT` 和 `NUPLAN_DATA_ROOT` 指定。数据提取不调用模型，不改动已有记录。

```bash
"$HOME/anaconda3/envs/nuplan12-sim/bin/python" -I docs/20261219/source/extract.py
```

| 图 | 数据来源与处理 |
| --- | --- |
| 1 | S2（`2589301b3f1b5dbc`）反应式闭环。两组 `diagnostic/R_S2/cycles.jsonl` 按微秒时间戳与 mini 日志的 `lidar_pc`、`ego_pose` 联表。以初始后轴位姿转换为局部坐标，约每 0.5 s 取一个点，绘前 10 s。右图使用 G2 同目录 `candidates.jsonl` 首帧 0–5 号候选，排除独立减速探针 |
| 2–4 | 研究流程、系统架构和条件推演示意，手工编排。图 3 按 [交互原图](../../code_artifact.html) 的四阶段、基线旁路与反馈回路改绘，图 4 仅说明相对几何更新原理 |
| 5 | 两份 `weights/metrics_history.json` 的 `epochs`，逐轮训练损失及快验 Top-1 ADE。表 4 使用 `best_full_dev` |
| 6 | 两份 `manifest/planned.json` 与 `metrics/pairs.json` 确定配对。逐场核对执行报告、原生回放文件、聚合评分中的场景行和有责碰撞指标文件。表 5 用未舍入的逐场总分等权平均 |
| 7 | G1 的 `diagnostic/` 与 G2 的 `paired/` 下同一场景的 `cycles.jsonl`，按标识、时间、输入快照匹配。`pass4` 为缺失值时记为缺测，空列表为六条候选均未通过。错选仅在两组均有候选通过的窗口内计算 |

[数据摘要](data.json) 的 `training` 和 `closed_runs` 保存运行编号，`cases` 保存场景标识与窗口。每组 3 场、2 种模式，NR 表示非反应式，R 表示反应式。输入来源及预先约定的筛查阈值见[配对验收记录](../../20261218/G1_G2全量配对训练与双闭环验收.md)。
