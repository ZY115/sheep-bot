# 当两个策略对下一手意见不同时

## 数据怎么来

把容量模型和较早的亮暗牌模型冻结。候选为两者各自的首选，以及分数按 2 比 1 混合后的首选，合并重复项。对两个或三个不同选择，[先把公开特征写入候选表](gpu/proposals.hpp)，再交给[独立模拟器](gpu/pivots.cpp)试走。当前视野、已取牌及局部图案编号可以入表，编号不能和训练集的暗牌表关联。完整张数、未见图案、牌局标识和未来结果都不交给排序器。

每个分支只允许改第一手，之后继续同一个混合策略直到终局。若之后已经取走的牌、可见图案编号、累计三消、已取张数、上一次点击和手牌完全相同，则可复用原路线确定的结局。抽取训练集前 16 局、验证集前 48 局，所有分支另用不提前合并的全程模拟核对，结果一致。

| 项目 | 训练 | 验证 |
| --- | ---: | ---: |
| 独立牌局 | 16,384 | 4,096 |
| 原策略胜局 | 8,236 | 2,041 |
| 不同首选的局面 | 1,168,482 | 290,301 |
| 额外模拟分支 | 1,258,349 | 312,426 |
| 重新汇合 | 1,036,431 | 256,139 |
| 消除组数不同的局面 | 93,378 | 23,723 |
| 至少两条分支胜负不同的局面 | 27,930 | 7,208 |
| 有机会挽回的失败局 | 2,485 | 641 |
| 可能因误改选而丢掉的成功局 | 2,733 | 685 |

一个失败局可能有许多能够挽回的时刻，只能计为一局。上表的可挽回机会由可以复看完整结果的裁判判定，实际在同一局连改两步可能走到原表没有记录的观察上。因此需要另做整局配对。

## 排序目标

[模型](gpu/pivots.py)为每个候选编码 256 个公开特征，利用候选的均值与逐维最大值形成比较环境。四个训练目标分别为胜负、消除组数、胜负或至少四组差距、胜负或至少十二组差距。每个目标只给有差异的有序候选对计损失。先在同一局面内部平均，再在本批的有效局面之间平均。另比较两个打分组合。第一批取训练前 8,192 局，第二批用全部训练局并要求比较对中含原选择。

导出只需四组小矩阵。对比已有的混合策略，只有新选项分数严格超过指定门槛才改选。这些分差没有经过概率校准。CPU [实现](gpu/pivot_net.hpp)在实际决策时读单精度特征。用同一批存储的半精度观察检验两套打分实现见[结果](results/82-forks/README.md)。运行时可能产生不同于半精度记录的输入，整局仍单独测试。

## 复验入口

在 Windows 项目根目录使用 study 工具链，按 [build.py](build.py) 的编译选项增加 solver、verification/blind 和 verification/study 三个 include 目录。生成训练数据、训练和验证的程序分别在 gpu 目录的 pivots.cpp、pivots.py、audit_pivot.cpp、audit_pivot.py。示例假设输出目录尚不存在，已按归档的摘要备妥两个策略与估深权重。

~~~powershell
$env:STUDY_AGENT='out/study/room2/player-6500.bin'
$env:STUDY_HEIGHT='out/study/hs1/height-24.bin'
$env:STUDY_RESTORE='1'
$env:STUDY_TEMP='130'
$env:STUDY_FRONT='0'
$env:STUDY_OTHER='out/study/vision1/player-16000.bin'
$env:STUDY_RATIO='50'
$env:STUDY_CORRECT_ALL='1'
$env:STUDY_MERGE='0'
& out/study/pivots57.exe out/study/pivot-valid 4096 2183096981 2 48
& out/study/pivots57.exe out/study/pivot-train 16384 3221765903 5 16
python -B verification/study/gpu/pivots.py out/study/judge1 --limit 8192 --epochs 8
python -B verification/study/gpu/pivots.py out/study/judge2 --anchor --epochs 10 --seed 85010387
python -B verification/study/gpu/audit_pivot.py out/study/judge1/pivot-8.pt out/study/judge1/full-8.json
~~~

原生成程序在引入纠错开关之前编译。后续版本额外拒绝已启用新开关的输入。列与标签文件较大，只在本机保存，训练与验证输入的摘要见两个 args.json 文件。
