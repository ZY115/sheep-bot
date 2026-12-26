# Windows 与 Mac 共用的 CPU 基准

**[Windows 开发计划与逐局差异](../DEVELOPMENT.md)**。跨机基准已归档，后续只在 Windows 运行离线任务。9800X3D 批跑优先 16 路并发，复查历史同并发数据用 8 路。不要把多个基准同时开着。

## Windows x64

在 PowerShell 里进入项目根目录，运行下面的命令。也可以双击根目录的 **双击跑分.cmd**。

~~~powershell
.\benchmark.cmd
~~~

随附 Windows x64 控制台程序，目标为 x86-64-v3，适合 Ryzen 7 9800X3D。无需 Python、CUDA、显卡驱动开发包或 iPhone 镜像。它只读取仓库内的合成牌和模型，结果写到本地。程序由本项目源码交叉编译，未做代码签名。如果系统不允许执行，可使用下方源码构建方式。

Windows 启动脚本和双击入口默认使用 8 线程。可在项目根目录的 `local/benchmark-jobs.txt` 写入一行整数（1 到 32，纯文本无 BOM）设置本地并发。该文件不随 Git 同步。命令行 `--jobs` 优先。与 Mac 同并发对比时请用 `.\benchmark.cmd --jobs 8`。

### Ryzen 7 9800X3D 实测

Windows x64，Clang 20.1.2，提交 `22e815c`，每组 3 轮，每轮 80 局。下表为中位数。三组走法一致，每轮 26 胜、0 非法动作。16 线程的局数吞吐比 8 线程高 67.5%。

| 线程数 | 秒 | 局/分钟 | 访问/秒 |
|---:|---:|---:|---:|
| [8](reference/9800x3d-8/summary.csv) | 64.46 | 74.46 | 331,514 |
| [12](reference/9800x3d-12/summary.csv) | 45.64 | 105.17 | 468,235 |
| [16](reference/9800x3d-16/summary.csv) | 38.48 | 124.73 | 555,320 |

## Mac 历史基准

历史记录使用根目录的 `benchmark.command`，编译发生在计时前。后续直接引用已归档的三轮结果，不再在 Mac 发起测试。

## 对照办法

Apple M1 Pro（8 个性能核、2 个能效核、32 GB 内存），Apple Clang 16.0.0，版本 `d2c7ad7307a8a673`。当轮暂停本项目的其他并发实验。三轮用时 68.18、68.38、69.26 秒。中位数 **68.38 秒，70.20 局/分钟，314,151 次访问/秒**。每轮 14,742 步、21,480,836 次根候选访问、30 胜、0 非法动作。每轮用的是同一批牌，胜局不能当作 240 个独立样本。

标准跑分在最后打印相对 Mac 的两项倍率。已跑完的旧克隆无需重跑。可以从 [原始汇总](reference/m1-pro/summary.csv) 手算，或用 Python 的标准库运行 `python benchmark/compare.py 跑分目录`。对照结果中倍率大于 1 代表这项吞吐更高。如果 Windows 运行 40 秒，同等局数的吞吐约为 1.71 倍。这个例子只说明换算方法。

- 默认按 10 种布局各取 8 局，一轮 80 局。先用另一组 8 局热身，再计时 3 轮。每个工作线程独立走一局，每个求解器只开 1 个线程。无道具，固定基础预算 240，困难局面系数 10，争议复核预算 4 倍，无墙钟截断。局面投影、建图、选择、推进和线程协调都计时，读盘、权重加载、热身和写表不计时。
- 计时到本轮最后一局完成，取中位数。**games/min** 是实际研究吞吐量，**visits/s** 是每秒根候选访问次数，包含争议复核。**steps/s** 记录每秒推进了多少步。访问次数和底层遍历的节点数不同。
- 检查版本号、局数、并发、非法动作数。每台机器自己的三轮结果必须一致，同一批输入出现不一致会报错。不同架构或编译器的浮点舍入可能会改变搜索分支，path 不同时结合两种吞吐量解读。局数吞吐提升倍数等于 Mac 秒数除以 Windows 秒数。
- 每次生成一个独立的 `out/benchmarks/run-*/` 目录。只需带回 **result.txt** 和 **summary.csv**。每轮明细为 round-1.csv 等。`out/` 被 Git 忽略。跨机器同步代码时照常提交源码，跑分结果需要归档时才单独复制到 benchmark/reference。
- 选项 **--smoke** 测 2 局，**--quick** 测 20 局，**--full** 测完整 1280 局一次。正式对比用默认配置。Windows 默认测完可另跑 `.\benchmark.cmd --jobs 12` 和 `.\benchmark.cmd --jobs 16`，用于挑选批量实验的并发数。不同并发的额外结果单独标注。
- 真实操作仍在 Mac。此程序不打开镜像、采集屏幕、发送消息或操作游戏。跑分不能直接推算一局手机游戏会快多少。合成数据、诊断复盘和实机胜率应分开理解。

## 复查或重建

输入由 pack.py 用 verification/blind/results/manifest.csv 逐局核对后打包。工作负载以 boards.v1.dat、两项模型和版本号为准。核心源码为 verification/blind/race.cpp、benchmark/driver.hpp 和 solver 下的头文件。Windows 与 Mac 共用这些文件。运行前校验数据内容，拒绝缺失或不符的输入。

预编译程序使用 Zig 0.15.2 自带的 Clang 和标准库。可使用该版本的 zig，在根目录运行以下命令，自行构建到独立目录。若修改头文件或求解代码，先用 Python 3 执行 `python benchmark/stamp.py` 更新源代码指纹，再构建。签入新版本前须同步重编 Windows 程序并重新测基准。

~~~powershell
New-Item -ItemType Directory -Force out | Out-Null
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -DSTATION -Isolver -fno-sanitize=all -s verification/blind/race.cpp -o out/bench-local.exe
.\out\bench-local.exe
~~~

运行 `python benchmark/stamp.py --check` 可核对源代码指纹。Windows 程序构建后请从项目根目录启动，Git 默认保留输入的原始字节。测试结果的第一行应显示与 benchmark/version.hpp 相同的版本号。

当前 Windows x64 文件 SHA-256 为 `905a975d376e720730635f383a9dc7f58b4475622143017f177e87c5fb373414`。可在 PowerShell 使用 `Get-FileHash benchmark\win-x64\bench.exe` 核对。
