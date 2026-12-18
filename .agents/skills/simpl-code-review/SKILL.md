---
name: simpl-code-review
description: 在本毕设中追踪 SIMPL 三流特征、B1/B3 掩码、Bézier 时间轴、训练损失或 Planner 接口。用于讲解、审查和修改后的验证，不用于推断闭环成绩。
---

从 experiments/nuplan_simpl/ 中最接近问题的消费点反向查证，只追相关分支。解释时给出一条带文件与函数的短调用链；审查时优先报告可复现的错误、影响及最小验证。

- **输入与缓存**：查 vectorizer.py 的 scene_to_simpl、通道常量与坐标变换，对照 cache.py、dataset.py 和 model.py 的 pack。标明主体、原点、轴向、单位、时间戳、有效掩码、变长维；区分动态体、静态物和车道。核对训练缓存与在线可见信息的边界，排查未来标签或跨集泄漏。
- **网络与监督**：对照 model.py 的 apply_lane_ablation、ego_predictions 和 ego_bezier_predictions，再查 train.py 实际入口和 loss.py。核对 B1 屏蔽路由和灯态、B2 仅屏蔽灯态、B3 保留两者的实现及训练/仿真一致性。不要把控制点个数当作模式数，把概率当 logits，或把上游采样点当作监督时刻。
- **执行接口**：从 planner.py 的 compute_planner_trajectory 追到 trajectory.py，再查 LQR 所取的物理时刻。分别标注当前状态、未来 GT、插值步长、参考系和后轴位姿；检查非有限输出、低速航向与回退分支。说明是参考本身偏离，还是跟踪产生偏差。
- **验证**：按影响选 test_vectorizer.py、test_training.py、test_trajectory.py；环境和调用见 experiments/nuplan_simpl/README.md。只读请求不启动测试。区分源码推导、合成用例与实测张量；若改接口，核对缓存版本和历史权重兼容性，不自行重建。
