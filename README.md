# AS2-W RoboGauge

AS2-W 轮足机器人的仿真评估工具。用同一组速度指令和地形比较策略与动力学配置，检查 FSM 技能切换，并复核 AnyMotion 动作是否完整执行。

[示例报告](results/v449-l40/summary.md) · [MuJoCo 评测说明](docs/mujoco.md) · [原始数据](results/v449-l40) · [MIT License](LICENSE)

## 快速开始

只需 Python 3.10 或更新版本，即可用仓库自带的数据生成报告。此步骤无需 GPU、仿真器或模型权重。

```bash
git clone https://github.com/YuTaoV5/as2w-RoboGauge.git
cd as2w-RoboGauge
python3 as2w_robogauge/mj_report.py results/v449-l40
```

报告会检查工况覆盖、重复记录、台阶高度和坡面初始化，再列出各配置的跟踪分数、登顶结果、下行结果和倾倒终止工况。

示例包含 217 个行走工况、23 项原生技能诊断和 104 条 AnyMotion 动作。104 条动作均完成并通过严格判据。原生技能中有 6 项触发诊断标记，可在 [native.jsonl](results/v449-l40/native.jsonl) 查看具体状态。

## 选择回归预算

[AS2W-DR-2 使用指南](docs/dr2.md) · [自定义工况示例](as2w_robogauge/core.json)

|模式|能力项|回合数|适用场景|
|---|---:|---:|---|
|light|12|48|提交前快速检查|
|regular|32|288|候选权重比较|
|max|32|608|覆盖 13 档摩擦，检查最差种子|

新版在地形、横向推力和质量扰动上增加执行器增益、IMU 与编码器噪声及动作延迟。主分采用加权几何平均，报告同时给出单项失败、最差种子、峰值与重放参数。Max 记录可以直接生成两个较小档位的报告。本地标定工具只读原始日志，派生文件应留在 Git 仓库外。

## 复核历史 DR1 评分

[评估协议与复现命令](docs/domain-randomization.md) · [扩展版对照报告](results/dr1/extended.md)

AS2W-DR-1 对八种行走场景分别测试三档滑动摩擦。每对模型使用相同的质量、惯量、起始姿态和侧向推力扰动。搜索种子定位失败案例，质量种子决定百分制总分，压力种子单独报告。扩展版每个模型运行 1,200 次。

```bash
python3 as2w_robogauge/mj_score.py results/dr1/candidate_ext.jsonl --base results/dr1/base_ext.jsonl --json-out metrics.json
```

## 选择评估入口

| 评估对象 | 输入与输出 | 入口 |
| --- | --- | --- |
| MuJoCo · v449 | 342 维观测和 4 维记忆，输出 16 维动作和下一帧记忆 | [mj_rollout.py](as2w_robogauge/mj_rollout.py) |
| MuJoCo · FSM 与 AnyMotion | 状态请求、动作编号 | [fsm_suite.py](as2w_robogauge/fsm_suite.py) |
| Isaac Lab · HIM | 58 维观测，12 维腿部动作，轮速由命令生成 | [evaluator.py](as2w_robogauge/evaluator.py) · [域随机化](as2w_robogauge/dr.py) |
| Isaac Lab · FlatStep v9 | 57 维观测，16 维腿轮动作 | [flat.py](as2w_robogauge/flat.py) |

各入口的观测布局、轮速控制和评分范围不同。比较两个模型时，请固定评估入口、机器人参数、地形、指令和测试时长。

## 运行 MuJoCo 回归

以下命令适用于 Linux 和 Python 3.12，从本仓库根目录执行。模型和场景分别来自 [as2w-fsm](https://github.com/YuTaoV5/as2w-fsm) 和 [as2w-mujoco](https://github.com/YuTaoV5/as2w-mujoco)。示例将两个依赖仓库克隆到相邻目录，并固定到报告使用的版本。

```bash
git clone https://github.com/YuTaoV5/as2w-fsm.git ../as2w-fsm
git -C ../as2w-fsm checkout --detach f38ea780c1f3a96fa57c7a4e39020db02e3515fc
git clone https://github.com/YuTaoV5/as2w-mujoco.git ../as2w-mujoco
git -C ../as2w-mujoco checkout --detach ffebff33084e7e49047f322ad5516cfce9ea7686

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../as2w-mujoco/requirements.txt
bash as2w_robogauge/mj_suite.sh ../as2w-fsm ../as2w-mujoco results/my-run
```

脚本会覆盖输出目录中的同名报告。每次实验建议使用新目录。行走入口校验固定的 v449 ONNX 哈希，替换模型前需同步更新模型身份与评测基线。

| 输出文件 | 用途 |
| --- | --- |
| `final.jsonl` | 每个行走工况的地形、步长、跟踪误差、功率和终止状态 |
| `native.jsonl` | FSM 技能进入、持续时间、退出状态和意外 PASSIVE |
| `clips.jsonl` | 每条 AnyMotion 动作的完成情况、姿态误差和位移 |
| `summary.md` | 汇总表及需复查的技能 |

### 如何解读结果

行走测试比较三套配置。A 使用原始 Y23，B 使用官方机器人和 PMSM 电机模型并保留原增益，C 使用官方机器人和官方增益。B、C 各测试三个物理步长。原生技能和 AnyMotion 使用各自在 FSM 中的执行环境。

- **跟踪**分数越高，实际速度越接近指令。提前终止的工况只统计已执行帧，需同时查看倾倒记录。
- **登顶**按基座位置和高度判定。逐轮落足、抬升余量和关节贴限仍需单独检查。
- **技能诊断**记录状态机行为。进入目标状态后仍可能失稳，最终恢复站立也会保留中途保护记录。

示例采用单次确定性仿真。分数用于同条件对照，不能换算成真机成功率。

## Isaac Lab

已有的 Isaac Lab 结果可直接汇总。

```bash
python3 as2w_robogauge/report.py results/robogauge_cells.jsonl
```

该入口读取含 `AS2W_GCELL` 的记录，按跟踪、安全、动作质量和参考姿态分组。MuJoCo 报告只提供其中部分指标，两类总分不可直接比较。重新采集 Isaac Lab 数据需要对应的训练工程、环境和 checkpoint。仓库中的网格脚本保留了原训练机路径，移植前请先检查路径和输出文件。

## 贡献与许可

提交问题时，请附上仓库提交号、模型 SHA256、仿真器版本、运行命令和可复现的工况记录。新增工况时请同步更新报告中的覆盖检查。

评估方法参考 [RoboGauge](https://github.com/wty-yy/RoboGauge) 和论文 *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*。本仓库代码采用 [MIT 许可证](LICENSE)。外部模型和资产遵循各自项目的许可条款。
