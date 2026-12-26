# 盲打求解的独立复核

后续试验、训练和离线求解都在 Windows，入口见[开发计划](../../DEVELOPMENT.md)。下文保留原始实验的复现方法和历史目录格式。Windows 的 Python 命令可用 `python` 代替 `python3`。纯数字证据核验只需要 Python 3.11 或更新版本。实机复盘见[从第 174 步往回找](../../隐藏牌与救场.md)，跨平台速度见[基准说明](../../benchmark/README.md)。

## 这副 234 张的牌能不能过

```sh
python3 -B verification/blind/check.py
python3 -B verification/blind/branches.py
python3 -B verification/blind/verify_results.py
```

- [round234.json](round234.json) 中每张牌依次记录实际点击编号、横坐标、纵坐标、当局图案编号和层。数字小的层在上。取回移出区的三次点击不作为新牌。order 是一条已逐步验算的完整路线。
- [逐步路线](results/route234.csv) 中 turn 是新走法的步数，card 是实战中该牌的点击编号，tray 是消除后的槽内图案。第 157 步开始两条路线分开。
- [witness.py](witness.py) 按首次三消可能需要的挡牌搜索。[check.py](check.py) 独立按点击顺序和空间重叠确定遮挡，逐张走，不依赖层号。单步枚举证实沿用实战第 157 步最多只能走到第 204 步。branches.py 对第 156 步后的 12 个候选分别搜索。碰到预算上限会保留为未知。
- 原始实机日志不在仓库内。recover.py 能在采集机从两段已确认事件还原 cards。实机截图的准确度复核使用 recognition.py，分别加或不加 `--previous`，只比较亮牌与原计划能对齐的相同帧。旧截图中有同一步复用文件名的情况，无法对齐的帧排除。
- 旧局中第 106、108、109、111、141、155、165、167 步的关键局面都在 positions。测试见 [test_projection.py](../../tests/test_projection.py)。局面中的图案编号是本局局部编号，不能跨局直接比较。

## 从同一条公开前缀继续走

```sh
.venv/bin/python -B verification/blind/continue_round.py --most 12 --repeat 24
.venv/bin/python -B verification/blind/continue_round.py --most 1 --repeat 24
```

默认基础预算 240，单线程，无时间截断。随机序列为 1 加 104729 的整数倍，每步再加已走步数。输入是第 156 步的可见状态，后续只给出露出面积达到 40% 的图案和几何线索。输出分别对应 [正常连点](results/final_most12.log) 和 [强制重看](results/final_most1.log)。这是一局的多次重放，用于诊断，不能估计总体通关率。

从开局反复投影两副完整牌的结果见 [修改前](results/real-before.csv) 与 [修改后](results/real-after.csv)。每盘 12 次，按坐标排序，每种图案第一次能辨认时才分配编号。重建这两副原始布局需要本机通关记录，whole.py 会先检查记录完整性。

## 核验合成牌和全明牌路线

```sh
python3 -B verification/blind/rebuild.py --out out/unpacked
python3 -B verification/blind/verify_results.py --levels out/unpacked/hold
```

第一条展开随项目提供的牌，逐局比对 [manifest.csv](results/manifest.csv) 的 SHA-256。第二条逐张核对 [1,010 条完整路线](results/paths.json.gz)，要求每张牌只能用一次、没有上层压住、落槽后还能继续或当场消除。oracle.cpp 采用完整牌面下的启发式搜索，oracle_beam.cpp 用多档束宽补搜。prove.py 和 certify.py 记录预算。搜不到的牌不能视为无解。证据文件不会进入求解器。

## 重建选择实验

以下为早期 Unix 环境的复现记录，依赖支持 C++20 的 clang++。后续在 Windows 验证原生工具链，或在 Windows 的 WSL 环境使用这些命令，分别记录构建环境。不要把两个环境的逐局数据拼在一起。输出目录必须新建，避免覆盖已有实验。

```sh
.venv/bin/python -B verification/blind/rebuild.py --out out/smoke --from-seed --smoke --jobs 2
.venv/bin/python -B verification/blind/rebuild.py --out out/full --full --jobs 8
```

第一条从种子重建并检查三套数据，在每种测试布局上各走一局并核对两种预测。第二条使用同一组 1,280 局，分别运行前版和新版，再独立选择动作检验预测。两者都只在 `out/` 写新数据。使用 `--actual` 并在后面附两份完整通关日志的目录，可以在采集机重建从开局的配对实验。

- 训练集为 2,560 局，起始种子 574160283。验证集为 320 局，起始种子 275931482。对照集为 1,280 局，起始种子 872004821。十类布局各占十分之一。出牌策略不读生成器的种子和分组。按同一组牌和同一搜索预算比较，未使用道具、重试或完整牌面。
- 历史基线在 [current.hold.csv](results/current.hold.csv)。previous 版本从 verification/pre-prediction/solver 恢复变更前的头文件。在线新版的入口为 solver/decide.cpp。跨平台指令分支只影响网格计算实现。合成局的固定预算与手机限时不同。
- [race.cpp](race.cpp) 给每局一个工作线程。固定基础预算 240，困难系数 10，复核预算 4 倍。每局一次。胜负差用同牌配对，报告增加和失去的胜局。区间按每局胜负差的样本标准误乘 1.96 估计，双侧检验使用只考虑不一致对的精确二项法。逐局 ms 受并行负载影响，速度只比较独立跑分。旧表的 rollouts 列没有计入复核访问，专用跑分的 visits 包含复核。
- [reveal.cpp](reveal.cpp) 每三步在同一公开局面上计算两版概率，选牌规则固定，不由预测模型决定。前景亮牌和盲堆下出现的图案会重叠。尚未见过的图案合为一类。previous.hpp 复用原抽样器。actual.cpp 只接收实机公开局面和点击，actual.py 用后一帧对照，并要求新见暗牌以后在相同位置变亮时得到确认。
- [模型训练](training/calibrate.py) 可用 `--train` 重跑，额外需要 NumPy 和 PyTorch。输入为每个图案的 48 维可见特征，使用两层宽度 32 和 16 的隐藏层。训练数据 220,168 条，验证数据 6,826 条。按验证损失保存权重。训练产物只写新目录，不自动替换线上模型。直接运行无需安装 PyTorch。
- 历史选择实验曾经用于诊断和比较方案。同一批合成牌、同局不同随机序列都不能当作独立的真机通关率样本。

## 交接状态

新增[实战留出样本 live-174](holdout/live-174/README.md)。这局第二关在第 174 步无道具通关，与 234 张牌案例中的第 174 步是两局。样本只供 Windows 独立核验，保留一次布局冲突，排除训练、调参和汇总胜率。

[隐藏牌预测明细](results/paired-reveal.csv) 已完成。Mac 的整局对照按要求中途停止，没有完整的 ordered.hold.csv。默认的证据核验不需要它。只有同环境、同批 1,280 局的新旧完整表都已具备时，才使用 `--paired`。Windows 的首次全量跑分是当前版本的独立基线，不与 Mac 的 current.hold.csv 直接作新旧算法比较。
