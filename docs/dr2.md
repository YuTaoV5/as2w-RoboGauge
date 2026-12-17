# AS2W-DR-2 · 分档鲁棒性回归

使用 [MuJoCo 环境](mujoco.md) 的 B 配置，5 ms 子步、50 Hz 控制。默认运行合成参数。各档共享基础工况与种子，比较版本时固定档位、环境、标定和工况清单。

|档位|使用时机|能力数|搜索 / 质量 / 压力种子|总回合|
|---|---|---:|---|---:|
|light 轻盈|开发和快速排退化|12|1 / 2 / 1|48|
|regular 常规|候选对比，默认|32|2 / 5 / 2|288|
|max 完整|里程碑和最差情况复核|32|3 / 13 / 3|608|

## 使用

从本仓库根目录执行。安装 as2w-mujoco/requirements.txt。输出目录应为新目录。每个进程只加载一次 ONNX，默认 3 个工作进程。共享主机建议先试 2 个。

```bash
export PYTHONPATH="../as2w-fsm:../as2w-mujoco:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
D=as2w_robogauge
P=../as2w-fsm/policies/v449.onnx
OUT="$HOME/AS2W-private/dr2-runs"
mkdir -p "$OUT"
python3 "$D/dr2.py" "$P" "$OUT/base.jsonl" --size light --workers 2
python3 "$D/dr2_report.py" "$OUT/base.jsonl" "$OUT/light-report"
```

已经做过 Max 时，无需再次仿真。传入同档候选和基线，报告器会按种子、工况、摩擦精确取子集。去掉 --tier 则使用全部记录。

```bash
python3 "$D/dr2_report.py" "$OUT/new-max.jsonl" "$OUT/comparison" --base "$OUT/base-max.jsonl" --tier regular
```

使用 --replay 加报告中的组、种子、名称和摩擦可重跑一格，需使用原档位和相同标定。单格结果不能计总分。

## 测什么

轻盈版覆盖平地组合、制停、倒退、正负 10° 坡、6 cm 障碍、16 cm 上下楼、斜入、高速、偏航和楼梯停走。常规与 Max 加入零命令、高速直行、横移、旋转、连续换向、正负 5/15° 坡、3/10 cm 障碍、12–20 cm 上楼、反向斜入、正负横移和偏航、阶上倒退。原生技能与 AnyMotion 仍走独立的 mj_suite.sh，不重复运行昂贵的动作库。

用 --suite 指向自定义 JSON。见 [精简示例](../as2w_robogauge/core.json)。每个工况定义唯一 name、地形 case、判据 kind、ticks 和分段 commands。每段为结束帧（不含）与 [vx,vy,wz]。可增加 grade±角度、up厘米、block厘米等工况，正角直接写 grade10。自定义清单取代内置能力列表，档位决定种子预算。高度与角度为正整数绝对值，最大 30。新增任务判据同时更新 dr2_report.py。

## 扰动与校验

- 默认滑动摩擦 0.2–1.4，间隔 0.1，同时设置双方几何体并采样接触验证。每种子每工况只跑一档，Max 的 13 个质量种子轮换遍历全部摩擦。不同摩擦同时伴随其他参数变化，不能据此估计单因素因果效应。
- 腿 KP、腿 KD、轮 KD 分别随机缩放 ±15%，压力组 ±30%。同步更新 affine 和 PMSM 参数。传感器只向策略注入白噪声，同一控制帧共享重力读数。合成标准差依次为陀螺仪 0.01 rad/s、投影重力 0.002、腿角 0.001 rad、腿速 0.03 rad/s、轮速 0.08 rad/s，幅度再乘 0.5–1.5，压力组翻倍。
- 动作 FIFO 延迟为 0、20、40 ms，压力组 40、60、80 ms。沿用 DR1 质量、惯量、初始偏航、侧偏和横向推搡。初始接触穿透超过 2 mm 时抬高后复查。策略没有世界位置或地形输入。
- 诊断记录最大倾角、线速度与偏航峰值误差、峰值机械功率、任一腿关节距离限位 0.03 rad 内的帧比例、四轮相对基座世界竖直方向的行程。行程不代表轮缘离地间隙。

## 评分和最差情况

单格倾倒终止记零。其余按任务、跟踪、姿态与限位、功率的加权几何平均打分，权重为 50/30/12/8。任务满足取 1，未满足取 0.05，保留失败间差异。跟踪按 DR1 线角误差各自 1/(1+误差) 的几何平均。姿态项为最小竖直度乘未贴限比例，每因子下限 0.01。功率 4 W/kg 以下满分，以上为 1/(1+(P-4)/26)，按名义质量计算。

各工况和种子等权算术汇总。总分为质量集均分与最差 20% 种子均分按 80/20 的加权几何平均。搜索与压力结果只列示。报告另列最差 10% 回合、分组最低种子、失败清单与五个极值的重放参数。CI 对种子均分重采样，不代表真机成功率。轻盈版种子少，仅用于初筛。各版本分值不能与 DR1 直接比较。

## 可选的本地真机参考

```bash
python3 "$D/local_reference.py" /path/to/log_ori "$OUT"
python3 "$D/dr2.py" "$P" "$OUT/private.jsonl" --calibration "$OUT/calibration.json" --size regular
python3 "$D/dr2_report.py" "$OUT/private.jsonl" "$OUT/private-report"
```

读取本地 LowState 与 CRC 有效的 LowCmd，按 FR、FL、RR、RL 转成模型顺序。用静止连续窗口的一阶差分 RMS 除以 √2 估计短时波动，在独立会话核验。所有地形共用平地命令增益中位数。包龄只用于诊断，动作延迟仍为设计的压力范围。原厂混合楼梯段和平地段的关节 p5–p95 覆盖及中位数误差只作为非倾倒轨迹的描述性参考，没有逐帧同步或真机动力学等价证明。

标定、原始记录和派生报告仅保存在 Git 仓库外。不要将这些文件放进 issue、提交或 CI 产物。
