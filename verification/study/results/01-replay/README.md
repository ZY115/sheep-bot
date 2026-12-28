# Windows CPU v1 与逐步复现

起点 `94eff5b`，CPU v1 版本 `d2c7ad7307a8a673`。Ryzen 7 9800X3D，Windows x64，Zig 0.15.2，Clang 20.1.2。仓库原始可执行文件在 16 路并发、每局单线程下通过 **517/1280 局**，无非法动作。整批用时 644.39 秒，含少量同时进行的工具链准备工作，速度只作背景。逐局和摘要见 [cpu-v1](cpu-v1/round-1.csv)。模型和输入见 [校验清单](inputs.sha256)。

## 第一次点击分歧

表中数字从 1 开始。比较的是同一张物理牌。两条路线的连点长度可能先发生变化，后续各自画面的下标不能直接比较。[逐局结果](divergence.csv) 另列第一处字段差异，格式为下一次点击序号/是否复核/字段。抽样摘要只覆盖本次决策中第一个实际进入树搜索的模拟。

| case | 禁止收缩 | 严格浮点 | 显式左先 | 显式右先 | 树内同分按编号 |
|---:|---:|---:|---:|---:|---:|
| 5 | 4 | 4 | 一致 | 2 | 2 |
| 46 | 14 | 1 | 一致 | 2 | 4 |
| 4 | 7 | 4 | 一致 | 1 | 3 |
| 45 | 11 | 2 | 一致 | 11 | 6 |
| 49 | 6 | 2 | 一致 | 5 | 7 |
| 51 | 1 | 1 | 一致 | 12 | 26 |
| 62 | 3 | 2 | 一致 | 3 | 2 |
| 101 | 1 | 1 | 一致 | 1 | 1 |

Windows 默认构建与显式左先的 8 个逐步记录逐字节一致。显式右先交换同一对随机数的传参顺序。严格浮点同时关闭 fast-math 与收缩。仅追加禁止收缩的构建中 Clang 报告该选项覆盖 fast-math 的部分设置，因此只按给出的编译选项解释。8 个病例的所有构建均未复现对应的历史 Mac 路径，跨平台的首个根因仍未知。这批病例因两台机器胜负不同而选取，不能用于挑选更强版本。

同一 Windows 默认构建在 8、12、16 并发上 [追踪摘要](traces.csv) 一致。这里每批只有 8 个病例，同时最多有 8 局。另有已归档的 Windows 80 局 × 三档 × 三轮并发对照。标量网格对照 20,000 次，摘要 15063178716025320271。每个构建的 JSON 列出编译参数、二进制和输入摘要。编译自一次性副本，保留 CPU v1 原始文件。

## 从项目根目录复查

在 Windows 的新输出目录中操作，环境需有 Zig 0.15.2、Python 3.12、NumPy、Pillow、OpenCV。只复查病例时可省去三个新数据集的生成，使用 `python -B verification/blind/rebuild.py --out out/study` 展开 hold。

~~~powershell
.\benchmark.cmd --full --jobs 16
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -Isolver -fno-sanitize=all -s verification/tools/levels.cpp -o out/levels.exe
python -B verification/study/data.py
python -B verification/study/build.py base strict contract ltr rtl ties
$ref = Get-ChildItem out/benchmarks/run-*/round-1.csv | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -B verification/study/run.py p0 $ref.FullName
python -B verification/study/replay.py
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -UNDEBUG -Isolver -fno-sanitize=all -s benchmark/grid_check.cpp -o out/grid.exe
.\out\grid.exe
~~~

单个病例可将编号写到一行 ASCII 的 ids 文件，再运行 `$env:DETAILS=1` 和 `.\out\study\build\base.exe out/study/hold out/case.ids out/study/one`。输出目录须为新目录。逐步表存在本地，归档仅保留摘要。
