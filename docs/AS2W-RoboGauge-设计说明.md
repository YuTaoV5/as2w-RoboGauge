# AS2-W 轮足测评器（参考 RoboGauge）· 现状 2026-12-04

> 参考：[wty-yy/RoboGauge](https://github.com/wty-yy/RoboGauge)（论文 *Toward Reliable Sim-to-Real
> Predictability for MoE-based Robust Quadrupedal Locomotion*）。
> 本机无法直连 GitHub（443 不通），以下结构取自论文摘要与二次资料，**不是逐行复刻仓库代码**。

## 1. RoboGauge 的可迁移结构（我照着做的部分）

| RoboGauge 要素 | AS2-W 版实现 |
|---|---|
| sim-to-sim 预测性评估，不做真机 | 全部在 IsaacLab 里跑，无真机 |
| 网格：地形 × 难度 × 域随机化 | 地形 {flat, stairs} × terrain level {0,2,4}；DR 暂未开 |
| 8 项指标 | 见 §2 |
| 分三组：Tracking / Safety / Quality | 同 |
| **几何平均**合成，防单项满分掩盖短板 | 组内均值、组间几何平均、跨 cell 也几何平均 |
| 明确声明分数是 proxy，不可换算真机成功率/reward/难度 | 已写进本文件与脚本注释 |

## 2. 八项指标与阈值（AS2-W 映射）

| # | 指标 | 定义 | 组 | 阈值 best→worse |
|---|---|---|---|---|
| 1 | `track_lin` | `|v_xy − cmd_xy| / max(|cmd_xy|, 0.10)` | Tracking | 0.02 → 0.25 |
| 2 | `track_ang` | `|wz − cmd_wz| / max(|cmd_wz|, 0.10)` | Tracking | 0.05 → 0.40 |
| 3 | `power` | `mean |tau·dq| / 26 kg`  [W/kg] | Quality | 4 → 30 |
| 4 | `joint_limit` | 关节占限位比例平方均值 | Safety | 0 → 0.25 |
| 5 | `attitude` | `1 − ‖proj_gravity_xy‖` | Safety | 1 → 0.80 |
| 6 | `torque_smooth` | `mean |Δtau| / 60 Nm` | Quality | 0.01 → 0.20 |
| 7 | `zmp_margin` | CoM 到四轮支撑多边形边界的最小距离 [m] | Safety | 0.06 → 0.0 |
| 8 | `friction` | `max |F_t| / (μ F_n)`，μ=0.25 | Safety | 0.2 → 1.0 |

## 3. 已验证输入纪律（这是本项目的硬要求）

**每个 cell 都记录 `terrain` / `level` / `step_height`。**
原因：本会话曾因 `max_init_terrain_level=0` 且晋升代码包在 `if cfg.rough:` 里，
导致**所有「17 cm 楼梯验收」实际在 0 cm 平板上测**（见
`06-分析与根因/重大口径作废-IsaacLab验收在平地-20261204.md`）。测评器现在强制设置
terrain level 并把实际台阶高度写进结果，没有这两个数字的分数一概无效。

## 4. 已跑通（smoke 预算：12 env × 150 步）

三个指标 bug 已修（friction 只取加载样本的 p95、joint_limit 按每关节实际 range、
`sub_score` 方向、零指令角速度改绝对阈值、`track_*` 归入 lower-is-better），
并新增**第四组 `reference`**：逐腿 hip/thigh/calf 落在官方 p5–p95 带内的比例。

```
terrain  lvl  step_h  TOTAL  track   safe   qual    ref |  v_err  w_err  P W/kg  jlim   att  tau_j    zmp  fric
flat       0   0.000  0.705  0.446  0.566  0.997  0.981 |  0.164  0.218     2.4 0.086 0.922  0.011  0.106  1.80
stairs     0   0.000  0.635  0.294  0.569  0.994  0.979 |  0.205  0.262     2.5 0.094 0.930  0.012  0.104  1.79
stairs     2   0.085  0.476  0.094  0.562  0.987  0.982 |  0.347  0.334     2.8 0.093 0.924  0.015  0.097  1.80
stairs     4   0.170  0.452  0.076  0.564  0.985  0.982 |  0.360  0.347     2.9 0.092 0.925  0.016  0.103  1.79

official-reference agreement (fraction inside per-leg p5-p95 bands):
  flat    lvl0  hip=1.000  thigh=0.961  calf=0.982
  stairs  lvl4  hip=0.990  thigh=0.975  calf=0.979

AGGREGATE (geomean) = 0.557   tracking 0.175 / safety 0.565 / quality 0.991 / reference 0.982
worst cell: stairs lvl4 (step_h 0.170) total=0.452
```

### 这批数字说明什么（这是它第一次能用于判断）

1. **分数随台阶高度单调下降**（0.705 → 0.452），而且**完全由 tracking 驱动**（0.446 → 0.076）。
   `v_err` 从 0.164 涨到 0.360 —— 在 17 cm 上它**跟不上 0.30 m/s 的指令**。
2. **姿态其实很贴近官方**：`reference` 在四个 cell 都在 **0.98** 且基本不随难度变化
   （hip 1.000 → 0.990、thigh 0.961 → 0.975、calf 0.982 → 0.979）。
   这与我此前「姿态带不合格」的结论**相反** —— 因为那些测量是在 difficulty 0 的平板上做的，
   而真正在 17 cm 上跑时，姿态反而落在官方带内。
3. **quality 几乎满分**（0.99，功耗 2.4–2.9 W/kg、力矩平滑 0.011–0.016），
   说明它不是靠抖/靠蛮力，而是**推不动**。
4. `safety` 被两点压低：`friction ≈ 1.80`（>1 表示所需摩擦超过 μ=0.25，即轮子在打滑）与
   `attitude 0.925`（小幅倾斜）。friction 在四个 cell 几乎相同，怀疑是**指标标定问题而非真实差异**
   （见 §7），需再校准。

**结论：这套策略的问题不是姿态也不是能耗，而是 17 cm 条件下速度跟踪崩溃** ——
这与 MuJoCo 里「站得住但走不动、停在立沿前」是同一个现象。

## 5. 已修的指标 bug（本轮完成）

1. **`friction`** 曾达 6×10⁴：`net_normal_forces_w` 只有法向分量、且 `F_n` 下界夹到 1e-3 N。
   改为 `net_forces_w` 全 3D、只取 `F_n > 20 N` 的加载样本、取 **p95** 而非 max。
2. **`joint_limit`** 曾对所有关节除以 2.5。改为按每关节实际 range 归一到中点的平方。
3. **`track_ang`** 在 `cmd_wz = 0` 时用相对误差会退化。零指令改绝对阈值（`|wz|/0.20`）。
4. **`sub_score` 方向**：对「越大越好」的指标（attitude、zmp_margin）公式写反，
   导致 0.106 m 的 ZMP margin 得 0 分。已按方向分别处理。
5. **`track_lin`/`track_ang` 漏进 lower-is-better 集合**，导致 0.307 的误差得满分。

另：`flat` 只有 level 0（平面无难度行），所以 6 个 cell 实际得到 4 个，设计如此。

## 6. 文件

| 文件 | 作用 |
|---|---|
| `him_official/robogauge_as2w.py` | 单 cell 评估器（IsaacLab 一个进程只能建一个 env，故按 cell 拆进程） |
| `him_official/robogauge_grid.sh` | 网格驱动：flat/stairs × level 0,2,4 |
| `him_official/robogauge_report.py` | 汇总 + 几何平均 + 最差 cell |

复现：

```bash
cd /root/as2w && bash him_official/robogauge_grid.sh \
  /root/gpufree-data/as2w-him-official-20261204/train-v5 model_7200.pt 24 700
```

## 7. 与 RoboGauge 的差异（必须声明）

- **ZMP**：RoboGauge 面向点足四足，用四点支撑多边形；AS2-W 是四轮**面接触**，
  我用轮心投影多边形近似，未考虑轮印宽度 —— 这是一个保守近似，不是等价实现。
- **friction margin**：同样是面接触，我校验的是净接触力的切/法比，未做逐接触点分解。
- **域随机化**：RoboGauge 把 DR 作为网格一维；本版先固定 `randomize=False`，DR 维度待加。
- **未复刻**：论文里的 MoE 策略、训练侧、打分标定曲线（knee 点是我按 AS2-W 量级设的，
  不是 RoboGauge 的标定值）。
