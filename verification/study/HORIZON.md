# 选择后还剩多少组能消

这一轮想把两个问题拆开。假如知道完整牌面，某一步之后还能不能走完？假如玩家只看见当前画面，接下来能不能选中那条路线？前者可以在训练时提供边界，后者要通过独立盲打检验。实战记录、开发集及封存样本均不进入这套训练数据。

## 上下界

[离线裁判](horizon.hpp)沿用[三消先决集合](certificate.hpp)。先按实际七格规则执行给定首步。若这一步占用后的槽已有 c 张或更多，记在容量 c 的后续挑战中得零。否则每次点击结算后的槽要少于 c 张，恰好填满的同时立即消除是允许的。刚选的第一张如果消除也算一组。c 等于 7 即日常规则，另外尝试 4、5、6 是在研究预留空间。

对于固定的布局和容量，剩余牌集合唯一确定各图案在槽内的张数。它们等于已取张数模三。以剩余集合做键，保存从这里最多能消的组数所在区间。可验证的走法给出下界，剩余牌与槽内牌合计除以三给出上界。枚举下一次三消所需的全部最小先决集合，后继的上下界各加一后分别取最大值。没有后继就精确为零。达到查询目标或节点预算用完时，保留未查部分的原上界。预算限制下未证实的全局胜路只标未知。已经走过的合法盲打也能提高七格时的下界。窄容量下的可行证据可用于更宽的容量，宽容量下的不可能结论可用于更窄的容量。

在 5,000 个 6 至 15 张的随机小图上，[按单次点击遍历的另一实现](check_horizon.cpp)核对了 401,584 组首步与容量。测试中间截断、改变目标组数、复用缓存及最后放开所有预算。582,971 个中间结果仍有不确定性，每个区间都包含独立最优值，完整计算全数相符。

## 训练及独立核对

1. [survival.cpp](gpu/survival.cpp)重放[原对照数据](results/41-switch/README.md)的每个公开动作、候选顺序及整局摘要，再附加四种容量下的上下界。[futures.py](gpu/futures.py)把四组证据和实际盲打分支分别作为监督。未证实的阈值不参加相应损失。
2. [crisis.cpp](gpu/crisis.cpp)另取 32,768 局，固定 owe14 逐步策略。只在槽有 2 至 5 张、至少两个合法动作、能表示为不超过 64 张可见牌时采样。槽至少三张且没有亮牌整组，或至少四张、无直接消除且亮牌整组不到两种时，保留全部机会。其他按 1/12 抽取。每处比较公开策略的前六个动作，行动和特征整体冻结后再计算标签。能将候选动作移到路径最前且后续仍合法时，复用这段路径作下界。完整局面不传给玩家。
3. [crisis.py](gpu/crisis.py)的共享模型通过每个动作自己的 384 个公开数值，以及候选嵌入的平均值和逐维最大值来比较动作。分别估计能否再消 1、2、3、6、9、12、18 组与完整清盘，若剩余不足则只需清盘。训练使用已知上下界能判定的标签和同一局面的成对排序，另做去掉最后 8 个策略输入的对照。部署时不读取剩余真实组数。
4. 选型只基于公开输入。[C++ 权重检查](gpu/audit_exposure.cpp)只读列文件和权重，[Python 检查](gpu/audit_exposure.py)核对输出。真正贡献用独立整局评估。局部检查每个改选后只跟随原盲打策略，多个机会可能来自同一副牌。

## 复现

在项目根目录，使用研究目录同一 Windows Zig 工具链。C++ 选项为 `-target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -Isolver -Iverification/blind -Iverification/study -fno-sanitize=all -s`。输出在 out/study 下。导出对应策略的 STUDY_ 环境变量后启动采样，进程之间不要保留无关实验变量。原对照读取三组前瞻 vs16000n3，新增轨迹读取 owe14w11s3p500。可从归档 index.json 对应 parameters 中取值，并使用 coefficients.json 还原模型路径。

~~~text
check-horizon.exe 5000
survival.exe out/study/duals-check out/study/band-check.bin 2926818081 0 4096 4 18 128
survival.exe out/study/duals-train out/study/band-a.bin 3467194919 0 16384 4 18 128
survival.exe out/study/duals-train out/study/band-b.bin 3467194919 16384 24576 4 18 128
survival.exe out/study/duals-train out/study/band-c.bin 3467194919 40960 24576 4 18 128
crisis.exe out/study/crisis-train 32768 2212817183 6 192 1 12 0
crisis.exe out/study/crisis-dev 4096 2784163191 6 256 1 12 0
crisis.exe out/study/crisis-check 4096 3176510763 3 256 1 12 6
python -B verification/study/gpu/crisis.py out/study/danger1
python -B verification/study/gpu/crisis.py out/study/danger2 --no-rank
~~~

crisis-audit 是 crisis-check 的前 512 局，不重复计数。它关闭后续试走以核对同一批策略输入和决策位置是否完全一致。
