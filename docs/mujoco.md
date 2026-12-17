# AS2-W RoboGauge · MuJoCo / FSM

[首轮 L40 报告](../results/v449-l40/summary.md) · [动力学仓库](https://github.com/YuTaoV5/as2w-mujoco) · [FSM](https://github.com/YuTaoV5/as2w-fsm)

Linux Python 3.12，安装 as2w-mujoco/requirements.txt。FSM f38ea780，基准 ffebff3。使用独立输出目录。

    bash as2w_robogauge/mj_suite.sh ../as2w-fsm ../as2w-mujoco results/new
    python3 as2w_robogauge/mj_report.py results/v449-l40

- final.jsonl 为 7 种配置 × 31 工况。单次确定性 CPU 回归，L40 主机，MuJoCo 3.3.7。直接运行 FlatWalkY23，零记忆起步，站姿稳定一秒，关闭地图和外部航向，无 FSM 过渡混合。世界位置和速度仅用于初始化和统计。A 为 Y23，B 为官方模型和 PMSM 配 55/2/1，C 为官方增益。B、C 都测 1.25、2.5、5 ms。A 到 B 同时改变动力学与执行器。正坡角为上坡。
- tracking 沿用 evaluator.py 的速度误差归一化和阈值，去前 25 帧，线速度分母下限 0.1，零偏航分母 0.2。两项按 0.02–0.25 和 0.05–0.40 反向裁剪后平均。提前终止仅统计已走帧，必须同时看 tilt_stop。未合成八项总分。
- lab 阶高 17/15/15/13 cm，正常 0.55、高速 1.2 m/s，左右斜入 ±10°，转向 ±0.2 rad/s，横移 ±0.12 m/s。crest 为基座越过 x=2.2、在梯宽内且高度超过平台 25 cm。下行 16 cm 四级，指令 0.3，末态 x<0.7、横向绝对值<1 且无倾倒终止。未检查四轮逐级落足。pause 按固定时刻停车 3 秒，结合 pause_x 看是否在阶上。
- native.jsonl 为原生双机器人场景 23 项诊断。记录请求进入、意外 PASSIVE、末态和姿态。GETUP 侧倒初始化。进入状态不证明动作质量。clips.jsonl 通过 AnyMotionWorld 执行 104 项，采用官方 strict/full；world_origin 为世界平地标签，实际由播放器选 pad。未将特技改接 B/C。
- 原生技能权重取自冻结交付包。旧 IsaacLab CLI 继续独立运行。未做域随机化、同步真机标定或真机放行。
