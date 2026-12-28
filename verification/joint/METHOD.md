# 联合决策树实现与复现

## 改动边界

这是一套 Windows 离线实验程序。它把真实可见局面、旧策略原本会选的动作、库存和当前步数交给树。每局的 Python 裁判持有物理真值，按原来的 [Board](../items/table.py) 执行和校验。搜索接口看不到牌局种子、布局分组、底牌编号、真值总牌数、未来图案及裁判的洗牌随机源。实验实现都在 verification/joint 内。默认 Mac 程序、CPU v1 和已发布的策略权重都没有更换。

## 每步怎样决定

1. 先用 [Plan48](../../plan48/README.md) 提出动作。过去移出后如果仍有暂存牌，主评分器会退出。现在 [bridge.py](bridge.py) 把每张暂存牌作为一张独立的可点牌参与选牌，赋予不遮挡原盘的临时坐标。输出时映射回负的图案编号，每次只执行一张。临时坐标和网络由此产生的布局记忆不返回给裁判。已经洗牌、正在撤回、出现堆叠暂存区等情形仍使用原来的真实视图。连续选牌组还停止了未洗牌且没有刚撤回牌时用最短消除路线覆盖模型的行为。这两项改动合并测试，不能单独归因。
2. [agent.py](agent.py) 在没有确认整局解或已知短程消除的紧张局面启动搜索。移出前从第四格起，移出后从第三格起。需要道具时也评估。若图案未知、种类超过 24、当前局面超过 60 张已识别牌则回退。开局和已知能消除的稳定局面保留原方案。
3. [frontier.hpp](frontier.hpp) 维护遮挡图、槽位顺序和库存。普通牌、暂存牌、移出、撤回、洗牌和带第七张选择的复活动作都用相同的状态转换。移出仍限六格无可消牌，撤回可在四格以上考虑，洗牌可提前到三格。复活必须先耗尽可用常规道具且已单独允许。首次移出后的暂存牌只记录数量，复活叠放时旧牌的左右次序用图案编号近似。裁判按真实槽序执行，下一次决策重新读取实际可点牌。
4. [tree.cpp](tree.cpp) 对行动节点取较好的分支，对洗牌和翻牌结果取样求平均。保留根节点前四个候选和内部前两个候选，原建议始终参与复核。每个根节点最多 240 次叶评估，根深度按 0 计，最多进入深度 5 的决策点。槽中有能立刻消除的对子时优先比较消牌顺序。选择分数把直接估值和加深结果加权，门槛见[冻结方案](PROTOCOL.md)。
5. 洗牌从公开信息推测仍缺的牌，每种至少补足三的倍数，中前期再适当补入整组。一次洗牌从估计的牌袋无放回取样，最多 24 个样本。盲堆和暗牌的新增图案在树中按条件模拟，最多增加三张临时牌。根据 [训练轨迹](model/exposure.json) 中的揭牌统计，盲堆通常露出可点牌，普通位置主要新增仍被挡住的暗牌。树使用简化的概率和邻接关系。未观测的全盘结构、洗牌的真实规则和位置相关性仍然是误差来源。

## GPU 训练

[collect.py](collect.py) 用上一轮策略打完独立的 3,200 局合成牌。只在至少记录 30 次主盘取牌后采样，标签另记在局面之外。43.5 万个样本来自 3,200 局，不能按 43.5 万个独立开局报告。391,152 个局面用于拟合，43,830 个局面来自另外 320 局，用于选择训练轮次。

[train.py](train.py) 在 RTX 5070 Ti 上训练 128 → 64 → 32 → 5 的网络。它估计通关、通关或再消至少 3、9、18 组，以及按终局剩牌连续计分的收益。42 轮中选中第 11 轮，选择集上的胜负 Brier 分数为 0.09572，固定均值预测为 0.22667。这里衡量对原策略后续结果的预测，不能证明改变某一手会提高胜率。43,028 字节的 [权重](model/value.bin) 交给 C++ 计算。422 个样本与 NumPy 独立实现的最大输出差约 3.28 × 10⁻⁷。

[训练元数据](model/fit.json) 记录了训练当时的头文件摘要。后续原生测试查到模拟撤回漏扣库存，已在冻结前修正并重跑开发对照。该文件唯一改动为 advance 中扣除 Undo，特征导出只调用 load 和 features。可以从当前文件中去掉这一行后核对原摘要。实际训练局由旧版物理裁判生成，不使用该转换代码。

## Windows 复核

仅复核归档数据使用标准库，无需运行模拟器。

```powershell
python -B verification/joint/verify.py
```

重建实验需准备项目原有 Windows 依赖和 Zig 0.15.2。使用 Python 3.12，所有命令在项目根目录按顺序运行。已有输出时使用新工作目录或新的实验名称，避免覆盖。build.py 只补充缺少的程序和权重，已有文件需匹配指纹。复编验证可加 `--recheck`。如果使用的本机 Zig 不在 PATH，显式传入 `--zig` 和路径。

```powershell
python -B verification/joint/build.py
python -B verification/joint/joint_data.py
python -B verification/joint/arena.py lastA check old
python -B verification/joint/arena.py jointA check broad
python -B verification/joint/arena.py proxyA check carry
python -B verification/joint/arena.py lastR check old --revival
python -B verification/joint/arena.py jointR check broad --revival
python -B verification/joint/arena.py proxyR check carry --revival
python -B verification/joint/explain.py
python -B verification/joint/bare.py
python -B verification/joint/subsets.py
```

后两条为结果揭晓后追加的道具对照。bare.py 使用原始 Plan48，库存全零且不开启道具排序。subsets.py 先用全库存回放三件组，逐局核对路径、胜负、过程计数，再运行其余六种组合。两者保留搜索预算，均不采纳联合树的改选。

归档脚本 `python -B verification/joint/archive.py` 只用于保存原始实验，要求在冻结版本 `6f1e246` 上产生的元数据和匹配的补充脚本。它拒绝覆盖与现有归档不同的字节。后续提交上重跑直接对照 out/joint 中的 games.csv 与归档解压后的内容即可。

如需复做训练，在单独的新工作目录中用 `build.py --training` 构建特征程序，依次执行 joint_data.py、collect.py、exposure.py、train.py 和 check.py。原环境为 PyTorch 2.8.0+cu128。GPU 重新训练可能不能逐字节复现权重。正式重放以已冻结的权重为准。已有本地 Git 记录时可用 `field_check.py` 单独检查历史可见局面，程序不导出原始图像、录像或对局日志。

## 逐局文件

`order` 和 `dry` 使用 M、U、S、R 指代移出、撤回、洗牌和复活。dry 表示使用后到下一件道具或结束之前没有消除。edits 按步号、已占格数和新旧行动记录，P 表示取牌。首次分歧另区分 P 主盘、B 暂存牌和 R 复活所用的第七张，数字为该局首次识别的图案编号。分数是搜索内部的混合收益。roots 为启动树的次数，both 是同时出现可选牌和道具的根节点数，nodes 是叶估值次数。
