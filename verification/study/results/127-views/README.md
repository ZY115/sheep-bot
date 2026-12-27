# 同一副重建牌上的识图与节奏

[逐条核验结果](checked.csv)。Windows 离线，route76 以 Zig 0.15.2 构建。六个设置均从第一张开始。每一步都由模拟设备渲染，调用识图与控制流程，遮挡变化或消除动画期间需要重新确认。这里固定设备偏移 30.8，随机种子 0，模拟漏点概率为零。所有方案的实际接受顺序都与控制器记录一致，接受 234 张，剩余和槽内均为零。最多会在尾局请求 4 次后备搜索。

| 策略 | 请求决策 | 读取画面 | 后备搜索 |
| --- | ---: | ---: | ---: |
| focus4v48r0 | 178 | 2,026 | 4 |
| resolve4v48r0 | 158 | 1,786 | 4 |
| resolve6v20r1 | 157 | 1,793 | 4 |
| hush4v48r0 | 162 | 1,852 | 4 |
| aheadSafe1f16r0 | 155 | 2,015 | 2 |
| aheadAdapt1f16r0 | 155 | 1,987 | 4 |

第一种和第四种的实际接受顺序摘要完全一致，第四种减少 16 次决策。其余路线有别，决策次数无法单独归因给某条调度规则。这里使用反复研究过的匿名重建牌。六次通过不能当作六次独立通关，亦未在真实设备上运行。

~~~powershell
python -B verification/study/pixels.py out/study/route76/observe.exe out/study/pixel76a focus4v48r0 resolve4v48r0 resolve6v20r1 hush4v48r0 aheadSafe1f16r0 aheadAdapt1f16r0 --trace --area 1
~~~
