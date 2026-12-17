# AS2W-DR-1 | MuJoCo 鲁棒性评估

[扩展结果](../results/dr1/extended.md) · [标准结果](../results/dr1/standard.md)

固定官方动力学 B、5 ms 子步、50 Hz 控制。要求 v449 同接口 ONNX。准备环境见 [MuJoCo 指南](mujoco.md)。从仓库根目录启动，输出文件必须尚不存在。

```bash
export PYTHONPATH="../as2w-fsm:../as2w-mujoco:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
python3 as2w_robogauge/mj_matrix.py ../as2w-fsm/policies/v449.onnx baseline.jsonl --size extended
python3 as2w_robogauge/mj_matrix.py candidate.onnx trial.jsonl --size extended
python3 as2w_robogauge/mj_score.py trial.jsonl --base baseline.jsonl --json-out metrics.json > report.md
python3 as2w_robogauge/mj_matrix.py candidate.onnx replay.jsonl --size extended --replay search 110000 up16 0.45
```

## 抽样与复现

|预算|搜索|质量|压力|每模型运行次数|
|---|---:|---:|---:|---:|
|smoke|1|1|1|72|
|standard|2|5|2|216|
|extended|10|30|10|1200|

种子从 110000、220000、330000 分别连续生成。搜索集用于找失败案例，质量集用于汇报，压力集用于观察边界。扩展集包含标准集，不能把两份报告合并当作独立样本。禁止反复按质量集挑选 checkpoint 后再声称盲测。每个种子在八种场景和三档摩擦下复用同一组扰动。重放文件只作诊断，无法单独计分。

每个种子改变基座质量与惯量（同步 ±8%）、初始偏航（±4°）、横向偏移（±4 cm）。第 40–100 个控制帧随机开始施加 120 ms 世界横向推力，随机左右，幅值 15–40 N。压力组将上述幅度翻倍。滑动摩擦 0.45、0.75、1.00 对所有几何体统一设置，包含自碰撞。站稳后采样实际地面接触摩擦。非本体信息仅用于初始化、扰动和评分。未随机化传感器延迟或执行器增益。

## 计分

倾倒终止得零分。其他工况的任务完成占 55 分，速度跟踪占 35 分，机械功率占 10 分。任务条件如下。

- 平地混合命令及 ±10° 坡面要求末态 x > 0.7 m 且平均归一化线速度误差 < 0.75。
- 停车要求前进超过 0.5 m，最后一秒平均速度向量的模 ≤ 0.05 m/s，平均偏航角速度绝对值 ≤ 0.10 rad/s。
- 6 cm 障碍要求通过障碍，四级 16 cm 上下楼和实验室 +10° 斜入沿用 [基座判据](mujoco.md)。登顶不意味着四轮都抬过了每一级。

跟踪项取线、角速度各自 1/(1+归一化误差) 的平均。机械功率用关节力矩乘速度的绝对值之和，按 26 kg 名义质量归一，4–30 W/kg 线性降至零。每个种子等权平均 24 格。总分为质量种子均分的 80% 加最差 20% 种子均分的 20%（向上取整）。权重为本项目约定，未经硬件标定。这个分数只适用于相同预算和协议的行走策略，不能与 Isaac Lab 八指标或 AnyMotion strict 混算。

报告对整组种子进行 2000 次有放回重采样，给出种子均值及配对均值差的百分位区间。区间不针对加权总分。标准版样本较少，建议发布结果时使用扩展版。缺失、重复、接触摩擦不符或环境身份不一致时拒绝比较。
