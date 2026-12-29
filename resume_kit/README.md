# Resume 1.0.0 单张选牌

这次交付使用 **Resume**。它先比较同图案的不同位置、能打开的牌和可见三消能腾出的槽位，再用保解评分检查风险。用过第一件道具后也继续判断。只给出当前局面的一次普通选牌建议，不决定什么时候使用道具。没有启动游戏、截屏、采集视频、操作鼠标或发送数据的代码。原有的采集和点击入口不变。

整个 `resume_kit/` 可单独放在项目根目录，与 `solver/` 并列。只依赖 Python 3.11 或更新版的标准库和本机 C++20 编译器。包内是推断源码和两份纯数字权重，不需要训练环境、显卡、网络或原始对局。用实际运行玩家的 Python 在根目录执行下面的构建和加载检查，不带 `-O`。

```bash
python3 -m resume_kit prepare
python3 -m resume_kit info
```

Mac 使用 `clang++`，成功时显示 `Resume 1.0.0 ready`。生成物只写入 `resume_kit/_build/`。`verify` 仅核对输入文件，`prepare --rebuild` 可重建。Windows 研究环境沿用 Zig 0.15.2，使用 `prepare --zig <zig.exe路径>`。只加载自己从可信源构建的库。

## 普通取牌

每个决策线程持有一个 `Resume()`。在宿主确认本次要取普通牌后，传入同一帧的 `solver.Situation`、完整的 `solver.Answer` 和允许选择的原首张。原来决定用道具、暂停、复活或停止时不调用。原程序负责最后的实体对应、禁点和权限验证。不要把上一帧的下标或日志中缺少分数的候选传进来。

```python
from resume_kit import Resume

reader = Resume()
hint = reader.advise(s, answer, original_pick, tick=tick, spent=spent)
```

- `tick` 在每局第二关从 0 开始，`spent` 初始为 `False`。只有宿主确认实际取走了建议的那一张，才用 `hint.next_tick` 替换旧值。确认用过任一道具后，`spent` 在本局余下时间均为 `True`。即使移出的牌已取完，也不要重置。续局需恢复这两个值。
- `keep` 与 `replace` 都只交回一张候选。`hint.pick is None` 表示没有普通建议，`review` 交回宿主复核，`defer` 表示输入或原动作不适用。**下标 0 有效**，负数 `-1-k` 表示从暂存取回图案 k，不能用负下标读取主牌面。`once` 恒真。下一手重新认盘，丢弃旧连点序列。
- 选填 `check=函数` 可将已有的普通选牌检查放在两层之间，并复核第二层改选。函数输入一个牌号，返回本帧批准的普通牌号或 `None`。它必须只做检查，不能点击、消耗道具或推进状态。宿主已明确修正的道具后选择会受到保护。即将形成六种单张时不直接给出取牌动作。不能保证其它动作一定能过。
- 第一层与评分代码来自同一份已核对的研究程序。内部参数表保留原研究配置的标识与校验值，公开入口只加载 Y 权重和原门槛，不需要 Z 文件。只从 `resume_kit` 导入上面公开的接口。

## 视频流接入

可选的 `FrameGate` 只管理已识别的局面，不要求逐帧跑求解器。每局创建一次。把来自采集端的递增整数帧号作为 `frame_id`，不要用异步识别完成的次序。向同一事件循环串行提交状态变化和操作确认。画面稳定、具体位置是否读对，均由现有视频识别程序判断。

```python
from resume_kit import FrameGate, Resume

gate = FrameGate()
reader = Resume()

# 每次识别更新。动画、遮挡、弹窗或识别不同步时传 stable=False。
turn = gate.observe(frame_id, situation, stable=stable)

# 仅拿到新 turn 时才提交求解。工作线程只使用这份快照。
if turn is not None:
    answer, original = host_plan(turn.state)
    if original is not None:
        proposal = turn.suggest(reader, answer, original)
```

`host_plan` 表示已有的求解与决策流程。异步求解期间仍要接收最新状态。相同稳定画面不重复提交，旧帧不倒退，过渡帧或实体顺序变化会作废尚未发出的提议。主线程收到结果后检查 `proposal.advice.pick`，只有非空、宿主已批准且紧邻实际发出前 `gate.reserve(proposal)` 返回真时，才可安排一次操作。它不会代发点击。

发出后保存采集端当时最新帧号 `sent_watermark`，等待宿主确认**实际取走的就是该实体**。仅在此后稳定读回时调用下例。`accepted_pick` 沿用操作前快照中的编号。

```python
ok = gate.confirm(
    proposal, after_frame=sent_watermark, frame=readback_id,
    accepted_pick=accepted_pick, state=readback, stable=stable,
)
```

只有较新的稳定读回、原牌号及槽和暂存变化均一致，才解除等待并提交时钟。返回假时不要重发，若确认超时应暂停并重新同步。暂存与槽位校验不能区分同一图案的两个不同实体。确认使用道具后调用 `gate.item_confirmed(frame_id)`，令未发出的计划失效。遇到实际接管、编号重排或视频源重启，先核清已发操作，再按确认过的 `tick`、`spent` 和新帧序恢复。不要同时手动累加与使用门控计数。

## 已知边界

Windows 上的 24,576 个新合成开局中，与第一件道具之后停止评分的同一程序相比，继续评分由 12,440 胜到 12,710 胜，挽回 757 局、丢失 487 局。另一批人工分层题中由 4,370 / 6,144 到 4,436 / 6,144。两批单独计算。均为每次普通求解 240 次推演、每局单线程、16 路并发，三种道具各一次、无复活。两组使用同一 Windows 宿主和裁判。不能换算为相对 Mac 当前程序的实战提升。

交付前将 12 月 29 日两局的 535 个历史输入逐手交给 Windows 复核。包内建议与研究版一致，未改写实际轨迹。另在 32 个固定的合成回放中，6,024 次普通决策有 6,023 次与原研究宿主最终选择一致，另 1 次因六种单张交回复核。包含 621 次道具后的匹配。视频流门控在 Windows 用模拟的重复帧、乱序、动画、确认失败及暂存取回检查过。没有使用真实视频进行测试。Apple Silicon 动态库在 Windows 上交叉链接并核过六个推断入口，尚未在实际 Mac 上运行。
