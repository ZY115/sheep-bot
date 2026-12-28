# 15 个图案、完全打乱的布局能否受益于分支训练

2026-12-27 UTC，Windows，训练和检验前固定本方案。比较的是[分段补位算法](BRANCHING.md)。只处理合成练习局，不读取历史真机数据。入选总体检验及 480 局验证的配置不受任何结果影响。

## 固定实验

用 [decks.cpp](gpu/decks.cpp) 的 uniform 选项。只采用 15 类图案、各类总组数尽可能相近且均匀打乱的位置。Windows 现有的 decks53.exe SHA-256 为 cbf77ea6bab375c821859b9a97683b9cbcddbbdf108cdc0884ffec238997b36d。每个位置独立按起始种子加行号生成。形状允许被模拟器原有的尺寸限制拒绝并继续采样。检查三批物理布局和图案的原始记录摘要，跨数据集不得重复。

| 数据 | 起始种子 | 盘数 |
| --- | ---: | ---: |
| isotropic-train | 828293211311 | 65,536 |
| isotropic-dev | 828294211311 | 4,096 |
| isotropic-check | 828295211311 | 65,536 |

从 duet2 第 4,000 次的两个网络开始，固定在 600 轮检查，起点和终点都保存两套权重。每批 32 个起始局，每局八个副本。每 36 手检查一次。branches1 允许补位，branches2 使用 --plain。其余参数、牌局池与种子相同。不同分支带来不同数量的有效训练样本。相同轮数不等价于相同的有效梯度样本数。训练中采用同一张显卡进行顺序实验并验证全局样本，不把复制的路径当作胜局统计。零轮的两套权重都必须逐局重现初始策略。调试阶段允许用另外的数据进行小样本检查。若实现出错，先修复再在新目录重新执行同一方案。

## 评价方式

固定这组全新的 isotropic-check 开局，调用 [panel.py](gpu/panel.py) 的普通受限观察，不切换初中期模型，不加其他手工干预，不使用弱光识图或道具。只记录贪心策略每局首次尝试的结果。手机整局流程需要单独检查。

主比较为 branches1 第 600 轮相对 branches2 第 600 轮的通关率差。另对未增加训练的 duet2 第 4,000 轮作比较。对每个起点将两个通关指示量相减，报告均值和按逐局标准误乘以 1.96 的近似 95% 区间，胜负翻转另作双侧精确配对检验。只有两个对照均满足区间下界大于零、双侧 p 小于 0.05，才称这次分支训练有明确收益。其他时间点只作探索。固定一个训练种子不能推断所有初始化都能得到相同的训练效果。

```powershell
python -B verification/study/gpu/split_training.py out/study/branches1 --batch 256 --group 8 --span 36 --epochs 1 --chunk 2048 --temperature 0.85 --progress 0.25 --anchor 0.02 --entropy 0.001 --iterations 600 --save 100 --check 4096 --lr 0.000055 --seed 748651097 --tune both --test out/study/isotropic-dev.bin
python -B verification/study/gpu/split_training.py out/study/branches2 --batch 256 --group 8 --span 36 --epochs 1 --chunk 2048 --temperature 0.85 --progress 0.25 --anchor 0.02 --entropy 0.001 --iterations 600 --save 100 --check 4096 --lr 0.000055 --seed 748651097 --tune both --test out/study/isotropic-dev.bin --plain
python -B verification/study/gpu/panel.py out/study/panel10 duet2/4000 branches1/600 branches2/600 branches1/0 branches2/0 --count 65536 --phase 0 --decks out/study/isotropic-check.bin
```
