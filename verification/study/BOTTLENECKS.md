# 哪一张牌在下一组三消前绕不开

问题是给定第一张牌 a，至少完成 h 组三消的所有走法里，哪几张牌一定得取。这里只在已经识别的遮挡图上讨论，h 取 1 到 3。未识别的牌既不能充数，也不能当作已知的必经之路。把无法说明压盖次序的暗牌和依赖它们的牌排除，余下的关系仍可能漏掉完全看不到的压盖。

## 利用三消截止步数一起计算所有首步

沿用[容量判定](CAPACITY.md)的目标集合。每个目标由同一种图案的若干张牌组成，第一次需要 3 减去槽内已有数量，再次需要 3 张新牌。一张牌不能充当两个目标，但前置牌可以重叠，也可作为另一组的目标。将第 j 组及之前的目标连同其所有压盖取并集，记为 Uⱼ。

起始槽有 b 张。把首步 a 并入各 Uⱼ 后，每个并集的大小都必须不超过 7 − b + 3(j−1)。实际路径的前 j 组三消给出这样的目标和期限。反过来，先取 a，随后按 j 的顺序把并集里未取的牌依次按遮挡顺序取走。完成第 j 个并集至少会消 j 组。若中间某次填满第七格，必定正好达到一个截止步数，并且已完成相应目标，所以不会因满槽结束。提前意外消除的情况由槽位数的模三关系自动处理。

对每个合法首步，记录所有通过期限检查的第 h 个并集与该首步之并，再对这些结果取交集。每条真实前缀包含一个合格集合，每个合格集合能构造一条只用其中牌的前缀，因此所得交集恰等于必需牌。未找到合格集合的首步单独标为不可达。算力上限触发时，局部规则放弃改选。

这也给出单张失效判据。若不能取某张牌 x，所有还需要 x 的后继都不可用。删除 x 使给定首步无法达成目标，当且仅当 x 在该首步的必需集合内。如果两张同时不可取，即使它们各自都可绕开，也可能没有一条路径能同时避开两者。

## 从公开判断到事后诊断

[选牌逻辑](gpu/bottlenecks.hpp)只接收公开遮挡图。用[独立程序](audit_bottlenecks.cpp)先走完整局，核对整条路径摘要后再看真实几何。事后删除必须依赖未识别压盖的牌，重新计算可行首步。这里仍只用开头时已识别的图案，未识别牌在未来翻开后的收益没有计入。

如果接受首步后只靠原来的亮牌就能消满三组，则三种目标都没有必需暗牌。推导见[亮牌条件](OUTLOOK.md)。超过 64 张或超过目标数限制时，审计改用[逐张枚举](audit_suffix.hpp)。它按已拿牌集合去重，保留最多 128 张的识别图。同一初始槽和同一已拿集合决定当前槽中每个图案的数量和累计消除次数。缓存仅在相同的起点、目标和遮挡条件下复用。成功的后缀按原来是暗牌的部分取交，已经变亮的暗牌仍按原先状态计。

[小图穷举](check_bottlenecks.cpp)固定种子 548903001，100,000 个实例，98,374 个有合法首步。枚举 39,765,407 个可达集合，171,644,064 次转移。核对 1,159,344 个首步及消除目标的交集，等价于 10,473,022 次排除其他单张牌，必需 1,421,133 次。严格缩小必需暗牌集合的 9,492 个改法也符合条件。另用极小的 10 次工作限额检查拒绝改选，67,058 次没有算完。正式上限的对照均完成。把部分小图重新编号到第 64 位以上，额外核对 171,474 次逐张搜索，含移除未识别压盖的情形，全部完成且无分歧。

[1,600 局复筛与事后检查](results/130-paths/README.md) · [重建图](results/132-geometry/README.md)

~~~powershell
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -fno-sanitize=all -s -ffast-math -Isolver -Iverification/blind -Iverification/study verification/study/check_bottlenecks.cpp -o out/study/check-bottlenecks3.exe
.\out\study\check-bottlenecks3.exe 100000
zig c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -fno-sanitize=all -s -ffast-math -Isolver -Iverification/blind -Iverification/study verification/study/audit_bottlenecks.cpp -o out/study/audit-bottlenecks5.exe
python -B verification/study/audit_bottlenecks.py out/study/access5 pilot95/late12500u50d --exe out/study/audit-bottlenecks5.exe --jobs 1
~~~
