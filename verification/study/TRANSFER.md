# 固定开局后，重训后半场能保留多少优势

只用于 GPU 小模型的诊断，与 Windows 的封存通关试验分开。固定独立的 65,536 局 surface 牌局，起始种子 817250145731，按全部开局计分。包括前 48 步已经失败的局。前 48 步使用 room2/6500 与 vision1/16000，随后切换模型。禁止 C++ 局部规则与连点。牌面特征使用固定顺序的归约。

主假设是继续训练两名评分器的 relay3a/3000 优于同一起点 duet2/4000。预先指定按相同牌局计的通关率差，逐局差值样本标准误乘以 1.96，双侧精确配对检验。要求 95% 区间下界大于 0 且 p 小于 0.05。选择依据是开发复筛 pilot117 中带决策批量预测的组合。此处不再按验证结果换检查点。两个单评分器训练版本（relay2/500 和 relay2/1500）、参考权重及训练前副本仅作诊断。训练前副本需复现每局剩余数与点击摘要。

```powershell
out/study/rival-decks.exe out/study/handoff-proof.bin 65536 817250145731 2 surface
python -B verification/study/gpu/panel.py out/study/panel6 duet2/4000 relay2/500 relay3a/3000 relay2/1500 relay3a/0 --phase 48 --count 65536 --decks out/study/handoff-proof.bin
```

只验证固定模型的跨局迁移。不能用这些数取代带遮挡推断、槽容量、连点与识图的完整系统结果，也不能在这里挑选或替换独立验证的候选。
