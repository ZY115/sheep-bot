# 能辨认图案，却辨认不了次序时

假设每张牌有 8×8 的正方形表面。两张牌重叠，若它们的交集被比这两张都高的牌完全覆盖，就算图案都认对，比较露出面积也没有直接证据说明谁压住谁。若除此之外还有一条从上到下的路径连接两牌，仍能用传递关系定序。对单条边，若两者都不能定序，翻转它不会产生环，也不改变任何一张牌的可见格。厚度、边框、圆角和历史上的镜像结构可能另有信息。这个结论只针对方形正面模型。

## 只标出少数关系

按[之前的随机移除方法](../101-pixels/README.md)采集两批画面。先用最少翻转修复明显矛盾的遮挡顺序，再做[可区分性检查](../../order2.py)。实际渲染层级只供事后计分。表中数字均为能与真值对齐的暗牌重叠对，未将同一局内不同帧当成独立试验。

| 抽样范围 | 画面 | 重叠对 | 原始错误 | 修正后 | 顺序不确定 | 其中错误 | 其余关系错误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发 320 局 | 3,761 | 32,284 | 114 | 60 | 331 | 54 | 6 |
| 复筛前 320 局 | 3,751 | 32,555 | 122 | 71 | 298 | 67 | 4 |

合计 64,839 对关系中，标出 629 对，占 0.97%。覆盖剩余 131 个错误中的 121 个。标出的 629 对里多数原判断正确，直接把它们全部倒过来会更差。[明细](directions.csv)里的 rank-difference 按识别程序给的层数差分组，大于等于 4 合并作 4。这种层数不是真实牌面高度。[抽样摘要](stats.json)记录两份匿名几何缓存的指纹。原缓存不共享。

## 区分假设之前只能有一套动作

[小型策略树](../../gpu/ambiguity.hpp)穷举最多四条待定关系的所有翻转组合，去掉有环或任一可见格发生变化的结果。用同一已取集合和仍可能的排列集合做记忆。给定已经知道的图案，每种牌在槽内的数量由已取集合唯一决定。目标是保证至少完成给定次数的三消。先按下一帧能点的位置分组，各组都必须有解。同组必须选择一个共同动作。之后可以分支。用已亮牌就够用时提前成功。计算超限、牌太多或输入已矛盾时不覆盖原选择。这里只比较已有公开图，未来可能遇到未识别的阻挡，不承诺整局通关。

[六张牌的算例](../../check_order_gap.py)从 720 种排列得到 6 种不同的遮挡图，初始每一张牌露出的格子完全一样。在预先知道图的情况下，各图从位置 0 开始都能消两组。若每步只能更新可点位置，则只能保证消一组。若每步能精确辨别新露出的所有格子，又能保证两组。因而当前只按可点位置分支的做法可能过于保守。这个例子专门检验区分信息的价值。

- [判定单条边](../../check_order2.py)独立计算每格的归属。12,000 个小图、11,866,368 种排列中，37,816 条待检查的重叠边有 5,812 条可单独翻转。逐一核对一致。
- [穷举整棵树](../../check_ambiguity.cpp)生成 250,000 个小图，在 202,561,650 个排列中比较遮挡图集合。进入完整动作核对的 249,374 个不确定局面有 611,350 种几何假设。442,986 个指定起手，各检查一到四组三消。1,771,944 次核对均一致。有 19 个起手会被逐个假设分开求解高估。这是刻意构造的遮挡压力测试，不能用来估算游戏里出现的比例。

~~~powershell
python -B verification/study/check_order2.py
python -B verification/study/check_order_gap.py
python -B verification/study/layer_log.py out/study/layers1.local --build dev --stride 20 --count 320
python -B verification/study/layer_log.py out/study/layers2.local --build pilot --stride 20 --count 320
python -B verification/study/order_report.py out/study/directions1 out/study/layers1.local out/study/layers2.local
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -fno-sanitize=all -s -Isolver -Iverification/blind -Iverification/study verification/study/check_ambiguity.cpp -o out/study/check-ambiguity.exe
.\out\study\check-ambiguity.exe 250000
~~~

需要先生成开发和复筛牌组。输出均另选空路径。
