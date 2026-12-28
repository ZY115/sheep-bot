# 同局替换首步能否教会模型避开死路

Windows 研究分支的开发记录。所有输入均为独立生成的模拟牌局，显卡只参与训练。每局同样的策略、图案、遮挡、历史、槽位和第一次出现时的图案编号规则。开发筛选不能代替封存验证。

## 分叉实验

[after.cpp](../../gpu/after.cpp) 用 `vs16000n3` 走完一局。槽内至少有两张、在场已识别牌不超过 64 张、可见图短程搜索至多能确定两组三消，且有并列选择时，先保存所有候选的公开特征，之后才贴标签。每个并列候选都强制走一步，再由同一策略逐步重新观察，直到失败或通关。另一个离线裁判用完整图案判断有没有可行路线。超出判断预算保留未知。只在所有并列候选都已判定时训练这一项。原动作属于并列集合时，程序逐步检查回放与实际路径是否一致。

| 数据 | 局数 | 观察 | 分叉到终局 | 结果有胜有负的观察 | 全部并列项有可解性判定 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮训练 | 4,096 | 33,657 | 239,583 | 3,517 | 30,009 |
| 扩大训练，包含上行 | 16,384 | 136,615 | 978,107 | 14,338 | 121,589 |
| 同一份开发验证 | 4,096 | 35,154 | 250,379 | 3,826 | 31,363 |

开发验证中有 1,484 个观察可以把这次实际失败改成胜利，来自 376 个不同的牌局。不能将这些观察相加当成净胜局。并列集合按神经网络打分挑出的第一名与实际动作在 226 处不同，其中 165 处原动作甚至不在该集合内。原因包括保护逻辑的触发条件和分数修正幅度。旧的 `flips` 和 `repairable` 统计以集合内首选为准，得到 1,482 次。实际基准要与原始整局结果比较，用 `actual_repairable`、`actual_games` 和 `actual_flips`。下面前两列的离线评估始终在同一组并列项内比较。

## 从局部到整局

[preference.py](../../gpu/preference.py) 训练两个短程存活目标、终局胜负、已知可解性和同局候选的相对优势。GPU 验证分数使用半精度保存的公开输入。整局由 C++ 使用原精度输入执行。一个动作改变后，后续画面可以完全不同。

| 设置 | 局部改对 | 局部改错 | 1,600 局通关 | 同局新过 | 同局失守 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原策略 | 0 | 0 | 866 | 0 | 0 |
| 首轮第 6 轮相对优势 ×45 | 34 | 29 | 862 | 9 | 13 |
| 扩大后第 10 轮终局概率 ×240 | 85 | 72 | 857 | 10 | 19 |
| 扩大后第 10 轮相对优势 ×100 | 73 | 75 | 866 | 13 | 13 |

阶段结果不足以支持替换。早先短程判定头的一个版本为 867 胜，翻回 9 局、丢失 8 局，也未形成稳健优势。45 行含 1 个基准和 44 个开发配置，参看 [汇总](summary.csv) 和 [分组](groups.csv)。这些不同模型与运行方式用于探索，不对选优之后的微小差异做确认性推断。

## 复现

生成器源自 `b72b254`。后续 `77e6d2f` 增加实际基准统计，保留原特征与标签口径。v33 构建将训练头接入候选排序，源文件摘要见 [构建记录](v33-agent.json)。按 [权重索引](coefficients.json) 恢复每个相对路径。基础策略和学习器使用相同的 1,600 个 case。对局之间并发，单局单线程，随批次记录的耗时只用于追溯。训练轨迹与两组标签摘要见本目录两个 args 和 report 文件。

~~~powershell
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -Isolver -fno-sanitize=all -s verification/study/gpu/after.cpp -o out/study/after.exe
$env:STUDY_AGENT='out/study/vision1/player-16000.bin'
$env:STUDY_HEIGHT='out/study/hs1/height-24.bin'
$env:STUDY_RESTORE='1'
$env:STUDY_FRONT='3'
$env:STUDY_RULE='1'
$env:STUDY_BONUS='3000'
& out/study/after.exe out/study/alt-val 4096 2897105175 5 100 0 1200 0
& out/study/after.exe out/study/alt-train 65536 2673791173 8 100 0 1200 0
python -B verification/study/gpu/preference.py out/study/choice1 out/study/alt-train out/study/alt-val --games 4096 --epochs 6 --batch 512
python -B verification/study/gpu/preference.py out/study/choice2 out/study/alt-train out/study/alt-val --games 16384 --epochs 10 --batch 768 --seed 5725109
~~~

训练与验证脚本只读取指定前缀。已保存的权重可直接执行，无需重训。
