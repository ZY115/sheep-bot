# 实战留出样本 live-174

本包是一局游戏。第二关计为 **1 个独立样本**，第一关仅作上下文。第二关盲打通关，成绩记录为 174 步、197 秒，无道具。记录分三段，最后一段有一次布局冲突，等待 Windows 核验。训练、调参、选择模型和汇总胜率均排除整包及其衍生数据。

## Windows 先核对记录

在仓库根目录使用 Python 3.11 或更新版本。只依赖标准库。

```powershell
git pull --ff-only
git rev-parse HEAD
python -B verification/blind/holdout/live-174/verify.py
```

脚本核对文件摘要、步号、恢复处的历史长度和槽位、各步消除及终局空槽。随后按记录的点击顺序，逐步从终局布局移除当时应在最上层的牌。若失败，保存首处差异及其前后两次决策。槽位核验通过而布局不一致时，仍可单独检查实机决策和耗时，暂停整盘遮牌测试。不要静默修正原始样本。

| 段 | 已确认步号 | 发出点击 | 决策 | 段末状态 | 冲突记录 |
|---|---:|---:|---:|---|---:|
| 1 | 1–87 | 88 | 56 | blocked，槽内 [10, 7, 13] | 0 |
| 2 | 88–134 | 47 | 38 | blocked，槽内 [11, 13, 10, 0, 14] | 0 |
| 3 | 135–174 | 40 | 29 | won，空槽 | 1 |

- 只按 `accepted` 计步。第 1 段末尾有一次待确认点击，保留在 `pending` 中。第 87 和 134 步前后各有不同段的决策，不能按步号去重。`blocked` 表示当段执行中断，不能据此判定死局。
- 三段 `used` 和本关成绩 `items` 均为空。[记录器](../../../../matchlog.py) 的 `no_item_win` 要求同段从第 0 步开始并通关。末段从第 134 步恢复，因此保留原值 false。
- `complete` 是实机记录器的终局标记。即使路线核验通过，也只能说明这份重建与已知点击相容。[布局更新](../../../../world.py) 只在段末记录累计冲突数，无准确冲突步号。对照第 3 段亮牌、暗牌、历史和布局变化排查，不把首次差异直接认作冲突发生时刻。

## 文件和使用边界

| 文件 | 内容 |
|---|---|
| [manifest.json](manifest.json) | 分组限制、关卡成绩、各段摘要、采集程序和数据文件 SHA-256 |
| [observations.json](observations.json) | 123 次实机决策的 `situation`，含当时可见的牌、槽位、历史、暗牌线索和求解器当时的推断缓存 |
| [reference.json](reference.json) | 决策结果、识别到的亮暗牌、点击尝试、发出、观察、确认和复核等事件。`answer.line` 为建议的连点序列 |
| [protocol.json](protocol.json) | 筛选过的[求解协议](../../../../solver/__init__.py)请求、回答、复核和原预算，包含未采用的请求 |
| [layouts.json](layouts.json) | 各段末的重建局面，按坐标排序，`level` 越小越靠上，仅供裁判与复核 |
| [timing.json](timing.json) | 每行依次为段号、收录区间的事件序号、环节、段内开始与结束毫秒。区间可重叠，不能直接相加得到墙钟耗时 |
| [tutorial.json](tutorial.json) | 第一关 18 步，同一结构，段号为 0，单独存放 |

`segment + seq` 是段内事件的联合标识，`decision` 在每段重新编号。`plan.step` 是决策时已确认的总步数，`accepted.step` 含本次点击。坐标按 [Eye.cell](../../../../vision.py) 转成棋盘单位，每张牌宽 8。图案编号只在同一关内有效。197 秒来自关卡成绩，包含中断和恢复，分段时间分别从零计起。

**盲测时隔离裁判。** 固定轨迹评估只向求解器提供当前 `situation`，先保存预测，再读取后续结果打分。决策间可能连点多张，单步揭牌评分只用同段相邻决策间恰有一次确认的样本。若改变动作，后面的实机观察随即失效。整盘重放从空历史开始，按模拟画面重新生成可见状态，不能注入终局牌数、牌序、真实布局、后续观察或原局推断缓存。

## 可选的整盘遮牌测试

先复核冲突，再用固定版本单独做诊断。以下为 Windows 待执行命令，使用与[基准构建](../../../../benchmark/README.md)相同的 Zig 工具链。使用新输出目录。普通 `benchmark.cmd` 只读取合成牌。这里单独构建 [race.cpp](../../race.cpp) 的文件输入模式，裁判读取按坐标排序的 `x y -level kind`，求解器只接收投影。

```powershell
$dir = "out/live-174-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -B verification/blind/holdout/live-174/verify.py --board-dir $dir
if ($LASTEXITCODE -ne 0) { throw "Check the holdout before replay" }
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -Isolver -fno-sanitize=all -s verification/blind/race.cpp -o "$dir/race.exe"
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
& "$dir/race.exe" solver/net.bin $dir 240 "$dir/ids" "$dir/result.csv"
if ($LASTEXITCODE -ne 0) { throw "Replay failed" }
Import-Csv "$dir/result.csv"
```

使用未设置实验环境变量的 PowerShell 会话。默认每局 1 线程，基础预算 240，困难系数 10，争议复核 4 倍，关闭墙钟截断。报告 Git 提交、编译参数、核验输出、冲突调查、胜负、步数、非法动作和用时。新旧策略在 Windows 同工具链下比较，结果按单个案例单列。重复运行仍是同一副牌。
