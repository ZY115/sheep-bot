# 独立验证的候选与核验文件

2026-12-27 UTC，尚未运行三组对照。按[原方案](../../PROTOCOL.md)预先选定唯一候选 `planf1e14p500r0`。由 [confirm.py](../../confirm.py) 生成的原始选择文件逐字节保存为下表对应的文件。仅 lock 用于主要推断。任何后续的筛选、诊断或训练都不能影响本次选择。另有独立图像对照遵循 [NOISE.md](../../NOISE.md)，其 selected 和 sparse 使用同一候选。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| dev.json | 开发集运行检查 | be79c5b41ef4962326c8fb4958f7e4f63d5d166d1adff0c889cf0d7ee10561f8 |
| hold.json | 历史版本复现 | 8e1f728fc06740a6c735857e5ee31fbfc8a70d530a7c51b8f8438a70d0e72204 |
| lock.json | 6,400 局的唯一对照 | 6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323 |

选择兼顾盲打和识图容错。在 1,600 局复筛中通关 893 局。固定更大的筛选集上为 8,556/16,000，另有胜局更多的策略。选择的理由是这份配置在 234 张重建局的开局及存档重放都通过，正常、模拟掉点、横向偏移及慢动画四种识图条件均能走完，并较逐步决策减少了求解请求。该局已经参与研发，涉及该局的结果仅作回归检查。

## 版本

- 两组使用同一个 Windows v82 程序。原始构建清单是 [v82-agent.json](v82-agent.json)。构建时 HEAD 为 888ba48，工作区含新增的连续消除代码。实质源码可用 `135dee2` 复原。已用原始构建步骤重新生成全部 19 份临时源文件，并逐个比对摘要。旧清单以短文件名作为键，有两个同名头文件。补充的 [inputs.json](inputs.json) 用完整相对路径记录 115 个输入。另行测试的 v83 含附加开关，不用于验证。
- [weights.json](weights.json) 将运行时模型路径映射到已有的完全相同的归档文件。duet2 仅训练了第二个模型，故其 player-4000 与 room2/player-12500 哈希相同。
- 先运行 dev、hold 检查，再运行 lock。每组先 stock 后候选，16 局并发，单局 1 个线程。不在同一时间跑额外的批量任务。无道具、无重新开局、无墙钟截断。计时仅用于已确定的回归门槛。固定运行参数、输入清单、模型、编译器和可执行文件摘要见选择文件。

```powershell
python -B verification/study/confirm.py setup lock --build v82 --policy planf1e14p500r0
python -B verification/study/confirm.py run lock --expect 6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323
python -B verification/study/confirm.py report lock --expect 6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323
```

setup 只用于目标目录尚不存在时。复核已有结果时只运行 report。更换编译环境若导致摘要不同，不得作为本次确认的延续。
