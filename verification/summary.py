"""从逐局记录重算通关率，无须运行游戏或连接手机。"""
from collections import defaultdict
from pathlib import Path
import math
import sys

from reproduce import HERE, check_ids
from tools.results import data, run

TITLES = {
    "regular": "分层聚集", "mixed": "随机混合", "random": "全随机 15 种",
    "split": "模拟器非均分", "zones": "上下分区", "patch": "局部聚集",
    "othermixed": "变种数混合", "otherrandom": "变种数随机",
    "islands": "多中心聚集", "drift": "分段漂移",
}


def read(mode, variants):
    tag = "clock" if mode == "speed" else mode
    meta = data(HERE/"manifests"/f"{tag}.csv")
    models = []
    for name in variants:
        table = data(HERE/"results"/f"{name}.{mode}.csv")
        check_ids(meta, meta, table)
        models.append((name,table))
    by_group = defaultdict(dict)
    for row in run(meta, models):
        by_group[row["group"]][row["version"]] = row
    return by_group


def delta(row, label):
    interval = (f"配对差异的近似 95% 区间 [{row['low']:+.2f}, {row['high']:+.2f}]"
                if row['gain']+row['lost'] else "没有观察到不同的胜负")
    print(f"  相对{label} {row['pp']:+.2f} 个百分点，救回 {row['gain']} 局，丢掉 {row['lost']} 局。")
    print(f"  {interval}，双侧配对检验 p = {row['paired_p']}。")


def comparison(mode, title):
    group = read(mode, ("base", "flat", "cold"))
    print(f"\n{title} · 每行依次是上一版、去掉旧发牌假设的对照、新版")
    for name in (*TITLES, "all"):
        if name not in group:
            continue
        old, control, new = (group[name][x] for x in ("base", "flat", "cold"))
        cells = "    ".join(f"{x['win']:>4}/{x['n']:<4} {x['rate']:>6.2f}%" for x in (old,control,new))
        label = TITLES.get(name, "合计")
        label += " " * max(0, 15 - sum(1 if c.isascii() else 2 for c in label))
        print(f"{label}  {cells}    与上一版相差 {new['pp']:+.2f} 个百分点")
        if name == "random" and new["win"] == 0:
            upper = 100 * (1 - math.pow(.05, 1/new["n"]))
            print(f"  新版没赢过这组，按独立同分布假设，真实通过概率的单侧 95% 上限为 {upper:.2f}%。")
    series = group["all"]
    delta(series["cold"], "上一版")
    delta(read(mode,("flat","cold"))["all"]["cold"], "去掉旧假设的对照")
    print(f"  平均点牌进度 {series['base']['progress']:.2f}% → {series['cold']['progress']:.2f}%。")


def wilson(w, n):
    """单一通关率的双侧 Wilson 区间。即使没有通关，区间也有宽度。"""
    z = 1.95996398454
    p = w/n
    center = p + z*z/(2*n)
    radius = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)
    scale = 100/(1+z*z/n)
    return max(0., (center-radius)*scale), min(100., (center+radius)*scale)


def random_games():
    print("\n全随机压力测试 · 15 种图案，独立的 1,536 局，单组 95% Wilson 区间")
    versions = ("base","flat","cold") if (HERE/"results"/"flat.uniform.csv").is_file() else ("base","cold")
    table = read("uniform", versions)["all"]
    for key, name in (("base","上一版"), ("flat","关闭旧假设"), ("cold","新版")):
        if key not in table:
            continue
        r = table[key]
        lo, hi = wilson(r["win"], r["n"])
        print(f"  {name} {r['win']}/{r['n']}，{r['rate']:.3f}% [{lo:.3f}%, {hi:.3f}%]，"
              f"平均进度 {r['progress']:.2f}%。")
    delta(table["cold"], "上一版")
    if "flat" in table:
        delta(read("uniform", ("flat","cold"))["all"]["cold"], "去掉旧假设的对照")
    else:
        print("  去掉旧假设的对照在实战前中止，未纳入。")


def main():
    if not __debug__:
        sys.exit("请启用 Python 断言后再运行")
    print("离线对照，每局只打一次。只提供可观察到的牌和本局历史，禁用全部道具。")
    comparison("confirm", "主测试")
    comparison("broader", "额外测试")
    random_games()
    if not all((HERE/"results"/f"summary.{mode}.csv").exists() for mode in ("speed","clock")):
        print("\n为实战停止了额外测试。未测独占运行时的版本速度差。")
        return
    print("\n独立计时组 · 求解器耗时，不包含截图、手指动作或动画")
    for mode, name in (("speed", "固定基础推演 240 次"), ("clock", "基础时间 20 毫秒")):
        group = read(mode, ("base", "cold"))["all"]
        s, t = group["base"], group["cold"]
        print(f"  {name}，每张 {s['ms_card']:.2f} → {t['ms_card']:.2f} 毫秒。")
    print("\n每组的发牌方式和测试限制见《优化报告.md》。这些比例只描述测试牌的组合。")


if __name__ == "__main__":
    main()
