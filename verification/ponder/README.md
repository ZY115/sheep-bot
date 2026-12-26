# 等动画时的复核实验

所有命令都在独立版项目根目录运行。模拟保留手机的七格上限，禁止使用道具。历史录像、对局和完整布局只供离线裁判使用。下面的命令都不会操作 iPhone 镜像。

## 先复核原局

```sh
r=out/runs/20261226-024640
./run-adaptive --pace
.venv/bin/python -B verification/ponder/tray.py "$r"
.venv/bin/python -B verification/replay_wait.py "$r/对局.jsonl"
```

- [tray.json](tray.json) 对应录像中的木槽。按时间戳对齐小尺寸录像和标注，逐格检查录像中已认出有牌的格子是否与空槽底色混淆。并非所有截图都被编码进录像。图案标注由原版识别器生成，不能当作人工真值。这个检验也没有重建未保存的全分辨率原图。
- [replay.json](replay.json) 从记录里取该步的原始可见局面和主答案。时间预算只按之前的记录估算，旧计划的就绪时间只用于截停。每次复核后核对两份请求，除搜索参数外必须一致。它不会拿着新选牌去读取原路线的下一帧。每步彼此独立，不能据此推算另一条路线的胜负。

## 像素级重建

```sh
r=out/runs/20261226-024640
py=.venv/bin/python
bench=verification/bench_play.py
dir=$(mktemp -d)
PYTHONPATH="$PWD" "$py" -B "$bench" "$r/对局.jsonl" --rail --lag .30 --fly .42 --fade .46 --root verification/pre-ponder --timeline "$dir/before"
"$py" -B "$bench" "$r/对局.jsonl" --rail --lag .30 --fly .42 --fade .46 --timeline "$dir/after"
"$py" -B "$bench" "$r/对局.jsonl" --rail --lag .30 --fly .42 --fade .46 --realtime --review off --timeline "$dir/off"
"$py" -B "$bench" "$r/对局.jsonl" --rail --lag .30 --fly .42 --fade .46 --realtime --review observe --timeline "$dir/observe"
"$py" -B "$bench" "$r/对局.jsonl" --rail --lag .30 --fly .42 --fade .46 --realtime --think .02 --threads 8 --rollouts 10000000 --timeline "$dir/live"
"$py" -B pace.py "$dir/live"
```

[设备计时](devices.json) 里的 `choices` 是依次确认的每张牌的横坐标、纵坐标和图案编号组成的序列摘要，坐标四舍五入到像素。原局标为 `recorded`。上次安装版按实战参数运行的模拟标为 `deployed`。模拟结果分三类。

1. `basevirtual / visual3` 只比较模拟手机时钟。前台固定单线程、基础 240 次推演。虚拟时钟不累计 CPU 时间，因而其中的核对时长只统计模拟设备上的取图和等待，不宜用这些文件的墙钟推算实机速度。`fastbase / fast3` 采用 `--lag .13 --fly .49 --fade .49 --frame .020`。`stress3` 另加 `--drop .02 --freeze 22 23`。
2. `idle3 / work3` 启用墙钟并固定前台次数。后者在等待期间照常向第二个进程求解，只把其建议写入记录，不让它改变路线。`fixedoff / fixedon` 是前一版轮询时机的相同实验。对照的两边同时启动，共享机器负载。取图、渲染与系统调度会有波动。
3. `shipping` 使用实战的计时和并行预算，允许符合门槛的改选。它不再保证每次点牌顺序相同。模拟器直接向内存绘图，记录结构化时间线，未模拟真实镜像传输、手机触摸和全程视频编码。

## 盲打配对对照

```sh
.venv/bin/python -B verification/ponder/compare.py
.venv/bin/python -B verification/ponder/compare.py --set eval --rerun rescue --limit 2
.venv/bin/python -B verification/ponder/compare.py --set fresh --rerun original --limit 2
```

[逐局数据](pairs.csv) 包含生成用的种子、牌局摘要、裁判确认的出牌路径摘要及每局结果。生成器的种子只供模拟器使用。去掉 `--limit 2` 可以复跑指定整组。程序将对应的补丁应用在临时目录里的离线裁判上，核对所有牌局的 SHA-256，再核对胜负、步数、路径及非法操作。每个补丁只用于离线评估，运行时不修改 C++ 主求解器或权重。

- `dev` 是之前开发集的前 144 局，试选方案会重复使用。旧版原始行取自已有 [selection.duel.dev.csv](../results/selection.duel.dev.csv)。
- `eval` 是本次新生成的 320 局，十种结构各 32 局。`fresh` 和 `far` 是上次实验的另两批牌，分别是六类各 48 局及四类各 16 局。它们未在本次 144 局的筛选中使用，原方案也曾在这两批上跑过。各批难度和分组比例不同。
- 每副牌只打一次。每次决定前先删除暗牌真值并投影成可见信息，保留本局已见历史。求解器没有发牌类型、生成种子、剩余牌数真值和道具。前台单线程，基础 240 次，困难局最多 10 倍，32 种布局猜测。机会按刚才发生三消且还剩至少三格占用，或已占六格估计。复核用原主答之前的记忆，只返回一个首选。比较程序让复核算完，实际设备随画面就绪截停，故两者有区别。
- `original` 是原方案。`jury` 用两个同预算的独立结果投票。`deep` 把复核基础预算翻倍。`guard` 再限制主候选接近且分数不高。`extra` 尝试 64 种布局、三倍预算并提高门槛。`twice` 要求 48 和 64 种布局的两轮重新搜索均支持同一替代动作。
- `pool` 把两轮的候选访问数合并比较，第二轮用 64 种布局和四倍基础预算。`seen` 还要求至少见过 14 类图案。`dominant` 要求两轮的胜率估计与综合价值都支持替代选项。`rescue` 只允许主答偏弱时用第二轮的胜率差、价值差和两轮访问数改选。实际计时模式按动画余量调整第二轮的毫秒预算，无法保证固定四倍次数。
- 通关差和进度差都是按同一副牌配对后的平均百分点差。双侧精确检验仅计算两边结果不一致的牌局。多方案探索未校正，不宜用最好的单组结果推算每日实战胜率。
