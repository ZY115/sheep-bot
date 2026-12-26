"""只在临时副本中改动一个选项，核对风险策略内各项改动的敏感性。"""
from pathlib import Path
import shutil


CHANGES = {
    "mean_only": ("adaptive.hpp", ".52*s.tail()+.48*s.average/s.n", "s.average/s.n"),
    "separate": ("tree.hpp", "const bool paired = (bud.adapt & RISK)",
                 "const bool paired = false && (bud.adapt & RISK)"),
    "oldnet": ("networks.hpp", "return b.blindMode && (b.adapt & RISK) ? &blind : &original;",
               "(void)b; return &original;"),
}


def variant(name: str, source: Path, output: Path):
    """三个变体与发布版使用相同的决策入口、候选和真实库存限制。"""
    header, before, after = CHANGES[name]
    output.mkdir(parents=True, exist_ok=False)
    for pattern in ("*.hpp", "*.inc"):
        for path in source.glob(pattern):
            shutil.copyfile(path, output/path.name)
    path = output/header
    body = path.read_text()
    if body.count(before) != 1:
        raise ValueError(f"源文件已变更，无法在 {header} 中独立关闭 {name}")
    path.write_text(body.replace(before,after))
