# 遮挡试验的三种信息条件

[先前的计算](../106-order/README.md)用同一可见格集合枚举多个合法遮挡图。现在比较三个信息条件。

1. 每步只观察当前哪些位置亮起。
2. 还能准确区别每一张牌都露出了哪些格子。
3. 预先知道真实遮挡图，只作上界对照。

条件越往后可得到的信息越多。给定已经选过的牌集和仍可能的遮挡图集合，先按当前观察分组。组内信息还相同，就必须共同选一张。不同组可以分别选择。记一次选择能保证的消除数为最不利情况下的消除数，用各组最小值和组内合法首步最大值交替递归。若原图有矛盾、超过计算预算或可能变动的关系超过四条，就保留原先方案。

[持续检查](../../check_ambiguity.cpp)在 442,986 个指定动作上分别检查一到四组三消。对照独立的逐动作搜索，1,771,944 次均吻合。只看亮牌比预知布局少保住至少一组三消的有 19 个。增加精确可见格后 18 个恢复到预知上界，仍有 1 个做不到。这个小图试验只枚举已知牌的上下次序，没有假装新图案必能猜中。另见[经简化的十二张完整反例](../../TWINS.md)，从空槽出发，连每张牌的图案都可以事先给定。

## 没有必胜选择时怎么办

[按概率比较](../../gpu/cover_odds.hpp)的策略从可能的遮挡图中计算期望。每个与识别结果方向相同的未决关系给这张图的质量乘以 k。k 为 1 时各图相同，取 4 时偏好更接近识别结果的图。这只是用于比较的假设，不保证校准。收益为到达目标上限之前完成的三消组数。在不同观察之间相加，同一观察的动作之间取最大，保留整数直到最后一步。所有分支用同一份公开画面计算。测试时禁止用每个分支的隐藏标签直接决定初始选择。

[独立穷举](../../check_cover_odds.cpp)在 120,000 个小图中有 119,694 个满足进入条件，共 212,603 个指定动作。分支收益逐项核对 425,206 次，没有差异。23 个动作在只看亮牌时劣于预知真值，其中 21 个在看到精确格子后弥补，2 个仍低于上界。对上述十二张牌的两种布局单独指定等概率假设，左右动作期望都是两次三消，能保证的三消数均为零。每局通关需四组三消。[测试摘要](checks.json)和[全解枚举](twins.json)均附在这里。上述机理尚不足以断言整局胜率会提升。

~~~powershell
python -B verification/study/twins.py
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -fno-sanitize=all -s -ffast-math -Isolver -Iverification/blind -Iverification/study verification/study/check_ambiguity.cpp -o out/study/check-visibility-tree.exe
.\out\study\check-visibility-tree.exe 250000
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -fno-sanitize=all -s -ffast-math -Isolver -Iverification/blind -Iverification/study verification/study/check_cover_odds.cpp -o out/study/check-cover-odds.exe
.\out\study\check-cover-odds.exe 120000
~~~
