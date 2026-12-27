# 480 局独立识图验证的固定设计

2026-12-27 UTC，按 [NOISE.md](../../NOISE.md) 和 [固定策略](../195-selection/README.md) 的散列生成。仅做离线模拟，尚未执行正式对照。三种配置各 480 局，其中主比较是原版与完整的新判断和遮挡处理。第三种只检查改变截图时机的后果。不得合并其他牌局或从多版本中择优。

- 选择文件 SHA-256 `6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323`。
- 设计文件 SHA-256 `ccac60730e6cf1babf7a25439205de0d6e5463ddfcc6511814ecb60caa4fdfee`。
- 此处只归档 [合成牌局编号和摘要](manifest.csv)、[构建信息](observe.json) 及 [条件与判定](noise-design.json)。这份清单不含原始实战材料。

```powershell
python -B verification/study/noisy_trial.py setup --selection 6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323
python -B verification/study/noisy_trial.py run --jobs 16 --digest ccac60730e6cf1babf7a25439205de0d6e5463ddfcc6511814ecb60caa4fdfee
python -B verification/study/noisy_trial.py report --digest ccac60730e6cf1babf7a25439205de0d6e5463ddfcc6511814ecb60caa4fdfee
```

setup 只在首次创建时执行。若进程中断，继续运行时需使用原摘要，复核已有输出后仅计算缺失的记录。
