# 把首次改选规则交给相邻的模型

在 `9705eba` 固定的[规则和判断标准](../168-rules/README.md)下，按原次序运行全部 12 项，不重新选择阈值。新模拟牌来自连续且不重叠的两个 32,768 局切片。切片编号、策略、环境、程序及输入摘要见[执行记录](plan.json)。采用 duet2 第 4,000 轮的两个模型，全过程仍只把公开信息交给策略。

主要规则在 65,536 局里有 62,487 局触发。救回 1,083 局，丢掉 1,052 局，净增 31 局。提升为 0.047 个百分点，近似 95% 区间从 −0.091 到 +0.185 个百分点，双侧精确 p 为 0.516。[逐项结果](pairs.csv)不支持首项能可靠提升胜率。探索项中也没有区间下界为正的结果。这个比较同时改变了牌局和被修正的策略，不能区分训练筛选偏差与换模型的影响。未加入主要策略。

~~~powershell
python -B verification/study/gpu/first_cut.py out/study/cut2 --inputs out/study/rival4 out/study/rival5b --rules out/study/cut1/plan.json --digest ad36d53531b85e4ff96d5f56d4a34405811a40cd31676a2d20c8a306bd18cdfb
~~~
