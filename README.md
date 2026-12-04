# AS2-W RoboGauge

**一个面向 AS2-W 轮足四足机器人（12 腿关节 + 4 轮）的 sim-to-sim 策略测评器，结构参考
[RoboGauge](https://github.com/wty-yy/RoboGauge)。**

> RoboGauge（论文 *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal
> Locomotion*）用**地形 × 难度 × 域随机化**网格上的八项指标、分 **Tracking / Safety / Quality**
> 三组、以**几何平均**合成一个 sim-to-sim 预测分数，并明确声明该分数是 proxy，不可换算为
> 真机成功率、训练 reward 或地形等级。
>
> 本项目把该结构移植到 AS2-W，并**额外增加一个 `reference` 组**：AS2-W 有一条同课程的官方
> 运控运行数据，因此姿态可以直接与官方 p5–p95 姿态带对照，而不只与手工阈值比。
> 这是与 RoboGauge 的一处**有意差异**，不是对原方法的复刻。

---

## 1. 为什么需要它

本项目此前用「11 项验收判据」判策略，出现过两次严重的口径失效：

1. **训练 reward 与验收反向**：`best.pt` 按回报选出的权重（86.03）恰好不合格；
2. **「17 cm 楼梯验收」实际在 0 cm 平板上测**：地形 `max_init_terrain_level=0`，而晋升代码
   包在 `if cfg.rough:` 里，导致 `step_height` 恒为 0。

第 2 点让此前所有楼梯结论作废。因此本测评器的**硬性设计**是：

> **每个 cell 必须记录 `terrain` / `level` / `step_height`。没有这三个数字的分数一概无效。**

## 2. 指标与分组

| # | 指标 | 定义 | 组 | best → worse |
|---|---|---|---|---|
| 1 | `track_lin` | `|v_xy − cmd_xy| / max(|cmd_xy|, 0.10)` | Tracking | 0.02 → 0.25 |
| 2 | `track_ang` | 相对误差；`cmd_wz=0` 时改用 `|wz| / 0.20` 绝对阈值 | Tracking | 0.05 → 0.40 |
| 3 | `power` | `mean |tau·dq| / 26 kg` [W/kg] | Quality | 4 → 30 |
| 4 | `joint_limit` | 每关节按实际 range 归一到中点的平方均值 | Safety | 0 → 0.25 |
| 5 | `attitude` | `1 − ‖proj_gravity_xy‖` | Safety | 1 → 0.80 |
| 6 | `torque_smooth` | `mean |Δtau| / 60 Nm` | Quality | 0.01 → 0.20 |
| 7 | `zmp_margin` | CoM 到四轮支撑多边形边界的距离 [m] | Safety | 0.06 → 0.0 |
| 8 | `friction` | 加载样本（`F_n > 20 N`）上 `‖F_t‖/(μF_n)` 的 **p95**，μ=0.25 | Safety | 0.2 → 1.0 |
| — | `reference` | 逐腿 hip/thigh/calf 落在官方 p5–p95 带内的比例 | Reference | — |

```
total = geomean( tracking, safety, quality, reference )     # 组内算术平均、组间几何平均
```

几何平均的作用与 RoboGauge 相同：**防止单项满分掩盖短板**。

## 3. 已跑通的结果（smoke 预算 12 env × 150 步）

```
terrain  lvl  step_h  TOTAL  track   safe   qual    ref |  v_err  w_err  P W/kg  jlim   att  tau_j    zmp  fric
flat       0   0.000  0.705  0.446  0.566  0.997  0.981 |  0.164  0.218     2.4 0.086 0.922  0.011  0.106  1.80
stairs     0   0.000  0.635  0.294  0.569  0.994  0.979 |  0.205  0.262     2.5 0.094 0.930  0.012  0.104  1.79
stairs     2   0.085  0.476  0.094  0.562  0.987  0.982 |  0.347  0.334     2.8 0.093 0.924  0.015  0.097  1.80
stairs     4   0.170  0.452  0.076  0.564  0.985  0.982 |  0.360  0.347     2.9 0.092 0.925  0.016  0.103  1.79

官方基准对齐：flat hip=1.000/thigh=0.961/calf=0.982 ; stairs lvl4 hip=0.990/thigh=0.975/calf=0.979
AGGREGATE (geomean over cells) = 0.557   worst cell: stairs lvl4 (step_h 0.170)
```

### 读法

1. **分数随台阶高度单调下降**（0.705 → 0.452），且**完全由 tracking 驱动**（0.446 → 0.076）。
   `v_err` 0.164 → 0.360：17 cm 上跟不上 0.30 m/s。
2. **姿态贴近官方**（`reference` 四格均 ≈0.98 且不随难度变化）。
3. **quality 近满分**（2.4–2.9 W/kg、力矩平滑 0.011–0.016）——不是靠抖/靠蛮力，是**推不动**。

结论：这套策略的问题不在姿态、不在能耗，而在 **17 cm 条件下速度跟踪崩溃**。

## 4. 运行

单个 cell（Isaac Lab 一个进程只能建一个 env，故按 cell 拆进程）：

```bash
cd /root/as2w
./preflight/isaac-python him_official/robogauge_as2w.py \
  --snapshot <run_dir> --weight model_7200.pt \
  --terrain stairs --level 4 --envs 24 --steps 700 --stair-height 0.17
```

整个网格 + 汇总：

```bash
bash him_official/robogauge_grid.sh <run_dir> model_7200.pt 24 700
```

## 5. 已知限制（不要过度解读）

- **knee 阈值是手设的**，按 AS2-W 量级估计，**不是 RoboGauge 的标定曲线**。
  因此本分数只能**在同一测评器内部横向比较**，**不可与 RoboGauge 论文分数换算或横比**。
- **ZMP**：RoboGauge 面向点足四足，用四点支撑多边形；AS2-W 是四轮**面接触**，这里用轮心投影
  近似、忽略轮印宽度 —— 保守近似，不等价实现。
- **friction**：同上为面接触近似；且当前四格几乎同值（≈1.80，>1 表示所需摩擦超过 μ=0.25，
  即打滑），**怀疑存在标定问题**，尚需校准。
- **域随机化维度未加**（RoboGauge 把 DR 作为网格一维）。
- 结果来自 **smoke 预算**（12 env × 150 步），非正式预算。
- 评分对象是 Isaac Lab 中的 16 维动作契约（12 腿位置 + 4 轮速度），官方 kp40/kd1.0。

## 6. 与 RoboGauge 的差异汇总

| 项 | RoboGauge | 本项目 |
|---|---|---|
| 机器人 | Go2 类点足四足 | AS2-W 轮足（面接触） |
| 组数 | 3（Tracking/Safety/Quality） | **4**（+ Reference，因有官方基准可用） |
| ZMP | 四点支撑多边形 | 轮心投影多边形（近似） |
| 域随机化 | 网格一维 | 暂未加 |
| 阈值标定 | 论文标定 | 手设，仅内部可比 |
| 策略 | MoE | HIM（估计器 + latent PPO） |

## 7. 引用

- RoboGauge: <https://github.com/wty-yy/RoboGauge>
  论文 *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*
- 官方姿态带数值：来自本仓库 AS2-W 项目的官方运控采集分析（p5–p95 逐腿带）

## 8. 许可

本仓库代码为 MIT。RoboGauge 本身亦为 MIT；本仓库**未复制其源码**，仅依据论文结构独立实现。
