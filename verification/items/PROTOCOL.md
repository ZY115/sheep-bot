# 道具规划第一轮验证方案

2026-12-27 UTC，Windows。先锁定本文件、算法及裁判，再运行 fresh。160 局 trial 用于调试。今天的实机数据单独做故障排查，禁止进入训练、选型、调参和总体胜率统计。历史无道具基准保持原样。

- 用 [prepare.py](prepare.py) 生成独立合成牌。trial 从 1797281321 开始，fresh 从 1797381321 开始，10 类各 160 局，固定牌序与清单摘要。同局洗牌使用相同随机源，仅打乱当时还在主盘的图案。用过道具后仍须从公开牌面重新求解。
- base 用 Plan48 的常规选牌，救场时复现本分支 AutoRescue 的分数排序和 lifeline 保护。plan 在相同基础上接入 [inventory.py](../../plan48/inventory.py)。两边均按同样的无墙钟预算在常规与救场请求中求解。此处的 base 是离线组合基线，不能当成实机历史版本。
- 主比较为移出、撤回、洗牌各一次，假定可领取。第二组在常规道具耗尽后额外提供一次必定成功的复活，用同一批牌单独报告。两组不能合并。复活须点主盘第七张并移出最左三张。为近似实际按钮，刚从暂存区点牌时不允许撤回。不同于实机，裁判没有 OCR、遮挡动画、领取失败和点击延迟。
- 锁定 9800X3D、Windows、Zig 0.15.2、[Plan48 v82 输入](../study/results/195-selection/inputs.json) 与 observe.exe 会话程序、基础预算 240、固定每步种子、16 局并发、每局单线程。执行程序、源文件、输入清单和模型索引的 SHA-256 随结果记录。独立进程重置每局状态。
- 主要指标为配对通关率差。双侧精确 McNemar 检验，p < 0.05 且净增为正、无非法点击，才支持提升。另列配对差近似 95% 区间。报告救回与失守、剩牌、各道具使用次数、撤回后最多一次入槽就洗牌的局数、各道具后到下一道具或结束前没有消除的次数。后几项仅作诊断，尤其预留空位再洗牌也可能有价值。
- 不根据 fresh 结果回调参数。即使通过，也需实机验证后再考虑默认启用。

在准备好相同构建的 Windows 上依次运行。每次用新目录，输出写入忽略的 out/items。源码和复核方式随结果归档。

```powershell
python -B verification/items/prepare.py
python -B verification/items/paired.py baseA fresh base
python -B verification/items/paired.py planA fresh plan
python -B verification/items/paired.py baseR fresh base --revival
python -B verification/items/paired.py planR fresh plan --revival
```
