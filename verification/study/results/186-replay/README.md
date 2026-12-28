# 在 GPU 上把同一个状态恢复一百万次以上

连续训练第三轮开始前，公开观察的逐项相等断言失败，程序在任何 PPO 更新前停下。保留该次失败的日志，没有将中断目录当作一项训练结果。随后以相同设置在新目录 relay3a 中重建前缀并通过逐项核对。为了诊断间歇性差异，另建 [check_handoff.py](../../gpu/check_handoff.py)，反复从同样的模拟器状态重建可见输入和合法动作。检查程序中原始输入、估计高度修正后的输入、策略首选、合法集合、模拟器状态和返回码均分别核对。

在提交 `f4a534f` 的 GPU 程序上，65,536 局中有 65,063 局走完 48 步仍可继续。每局重放 16 次。[1,041,008 次比较](audit48a.json)出现两次单精度末位差异，均在第 49 列，最大差为 4.77×10⁻⁷。修正后的输入同列有差异，但两次都没有选中不同的牌。此前触发断言那次没有保留逐列差异，不能断定完全同因。

原来按 GPU 线程原子追加的先后次序枚举待揭开的暗牌。第 49 列依次累加这些牌的估计高度乘以 0.05，求和次序可能改变舍入。现在用各线程组的有效位数及组内序号形成稳定的前缀计数，按内部行号写入。行号仍只用于枚举和模拟器记账，不作模型输入。这也固定了若超过六项时保留的顺序。

| 改后重建位置 | 逐次比较 | 任一项不一致 |
| --- | ---: | ---: |
| [48 步](audit48b.json) | 1,041,008 | 0 |
| [96 步](audit96b.json) | 495,616 | 0 |
| [144 步](audit144b.json) | 395,088 | 0 |

这些是恢复检查，不是额外独立牌局。早期权重在修改前训练，后续对比统一用修改后的 GPU 程序。这项修正只涉及 GPU 训练和模拟，Windows CPU 与 Mac 客户端的打分路径未被更动。

~~~powershell
python -B verification/study/gpu/check_handoff.py out/study/check48.json
python -B verification/study/gpu/check_handoff.py out/study/check96.json --turn 96 --repeat 8
python -B verification/study/gpu/check_handoff.py out/study/check144.json --turn 144 --repeat 8
~~~
