"""离线复验。只编译两个目录的 C++ 代码，既不打开手机镜像，也不发送触摸或消息。"""
import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from collections import Counter

from tools.make import make_set
from tools.results import run, data
from tools.neutralize import modify
from tools.controls import CHANGES, variant

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOLS = HERE / "tools"
NORMAL = ("regular", "mixed", "random", "split", "zones", "patch")
EXTRA = ("othermixed", "otherrandom", "islands", "drift")
SETS = {
    "hold": (60325071, 192, NORMAL),
    "open": (95183021, 96, EXTRA),
    "confirm": (621740129, 384, NORMAL),
    "broader": (813065009, 192, EXTRA),
    "uniform": (1100311417, 1536, ("random",)),
    "pilot": (391384131, 64, NORMAL + EXTRA),
    "clock": (82530161, 8, NORMAL),
    "dev": (36158001, 48, NORMAL),
    "test2": (77398023, 48, NORMAL),
    "smoke": (98215143, 1, NORMAL),
}
VARIANTS = {
    "base": ("base", 0), "flat": ("flat", 0),
    "adapt": ("adapt", 7), "no_belief": ("adapt", 6), "no_risk": ("adapt", 5), "no_info": ("adapt", 3),
    "cold": ("cold", 7), "drop_belief": ("cold", 6), "drop_risk": ("cold", 5), "drop_info": ("cold", 3),
    **{k:(k,7) for k in CHANGES},
}
GROUPS = {
    "hold": ("base", "adapt"),
    "open": ("base", "adapt"),
    "ablate": ("base", "adapt", "no_belief", "no_risk", "no_info"),
    "confirm": ("flat", "base", "cold"),
    "broader": ("flat", "base", "cold"),
    "uniform": ("flat", "base", "cold"),
    "isolate": ("cold", "drop_belief", "drop_risk", "drop_info"),
    "risk": ("cold", *CHANGES),
    "speed": ("base", "flat", "adapt", "cold"),
    "clock": ("base", "flat", "adapt", "cold"),
}
TAGS = {"ablate": "hold", "isolate": "confirm", "risk": "confirm", "speed": "clock"}
LIMIT = {"ablate": 48, "isolate": 96, "risk": 96}


def verify(directory, checks):
    for line in checks.read_text().splitlines():
        expected, name = line.split("  ", 1)
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        assert expected == actual, f"{name} 已变更，无法按原条件对照"


def archive(source, parent):
    # 只在刚建立的临时目录内还原第一轮的源码。不会改动基线。
    target = parent / "first"
    (target / "solver").mkdir(parents=True)
    (target / "tests").mkdir()
    for item in (HERE / "baseline.sha256").read_text().splitlines():
        name = item.split("  ", 1)[1]
        shutil.copyfile(source / name, target / name)
    subprocess.run(["patch", "-s", "-f", "-p1", "-i", HERE / "first-pass.patch"], cwd=target, check=True)
    verify(target, HERE / "results" / "locked.sha256")
    return target


def setup(directory, source, out):
    flags = ["clang++", "-O3", "-ffast-math", "-march=native", "-std=c++20",
             "-Wall", "-Wextra", "-Werror"]
    subprocess.run([*flags, "-I", directory / "solver", TOOLS / source, "-o", out], check=True)


def check_ids(base, items, result):
    assert set(items) == set(result), "缺失或多余的局"
    for i in items:
        r = result[i]
        assert not int(r["invalid"]), (i, "非法操作")
        assert not int(r["blocked"]) and float(r["blind"]) == 0, (i, "有未确认的点击")
        assert r["n"] == base[i]["n"] and int(r["steps"]) <= int(r["n"])
        assert bool(int(r["win"])) == (int(r["steps"]) == int(r["n"]))


def choose(meta, limit=0):
    selected = []
    n = Counter()
    for i in sorted(meta):
        group = meta[i]["group"]
        if not limit or n[group] < limit:
            selected.append(i)
            n[group] += 1
    return selected


def summarize(meta, paths, out=None, timing=False):
    versions = [(name, data(path)) for name, path in paths.items()]
    for name, version in versions:
        check_ids(meta, meta, version)
    rows = list(run(meta, versions))
    if out:
        with out.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for x in rows:
        extra = f"   每张 {x['ms_card']:.1f} ms" if timing else ""
        print(f"{x['group']:<12} {x['version']:<12} {x['win']:4}/{x['n']:<4} "
              f"{x['rate']:6.2f}%   Δ {x['pp']:+6.2f} pp   "
              f"+{x['gain']}/-{x['lost']}   p={x['paired_p']}   "
              f"进度 {x['progress']:.2f}%{extra}")


def execute(tag, directory, jobs, source, mode, limit=0):
    start, count, groups = SETS[tag]
    cases = GROUPS.get(mode, ("base", "flat", "adapt", "cold"))
    verify(source, HERE / "baseline.sha256")
    setup(source, "levels.cpp", directory / "levels")
    for binary in sorted({VARIANTS[v][0] for v in cases}):
        if binary == "adapt":
            origin = archive(source, directory)
        elif binary == "flat":
            origin = directory / "neutral"
            modify(source / "solver", origin / "solver")
        elif binary in CHANGES:
            origin = directory / ("source-" + binary)
            variant(binary, ROOT / "solver", origin / "solver")
        else:
            origin = source if binary == "base" else ROOT
        setup(origin, "arena.cpp", directory / binary)
    layout = directory / tag
    make_set(layout, source, start, count, groups, directory / "levels")
    meta = data(layout / "manifest.csv")
    expected = HERE / "manifests" / f"{tag}.csv"
    if expected.exists():
        assert data(expected) == meta, "重新生成的牌和当时的测试牌不同"
    ids = choose(meta, limit)
    for i in ids:
        digest = hashlib.sha256((layout / f"{i}.txt").read_bytes()).hexdigest()
        assert digest == meta[i]["sha256"], f"第 {i} 局校验不通过"
    meta = {i: meta[i] for i in ids}
    group = directory / "ids.txt"
    weight = source / "solver" / "net.bin"
    assert weight.read_bytes() == (ROOT / "solver" / "net.bin").read_bytes(), "两版网络权重不一致"
    timed = mode == "clock"
    output = {v: directory / f"{v}.{mode}.csv" for v in cases}

    def launch(name, batch, path):
        group.write_text("".join(f"{i}\n" for i in batch))
        binary, mask = VARIANTS[name]
        program = directory / binary
        env = {**os.environ, "NT": "8" if timed else "1", "HARD": "10", "MOST": "12", "GUESSES": "32",
               "ADAPT": str(mask), "MILLIS": "20" if timed else "0", "JOBS": str(jobs)}
        weights = ROOT / "solver" / "net.bin" if binary == "cold" or binary in CHANGES else weight
        subprocess.run([program, weights, layout, "10000000" if timed else "240", group, path],
                       env=env, check=True)
        check_ids(meta, batch, data(path))

    if mode in ("clock", "speed"):
        # 一个进程独占本次测量，逐局轮换先后顺序。不混用不同并发负载下的耗时。
        if jobs != 1:
            raise ValueError("限时与计时对照请用 --jobs 1")
        for row, i in enumerate(ids):
            offset = row % len(cases)
            for version in cases[offset:] + cases[:offset]:
                tmp = directory / "one.csv"
                launch(version, [i], tmp)
                lines = tmp.read_text().splitlines(keepends=True)
                with output[version].open("a") as f:
                    f.writelines(lines if not row else lines[1:])
            print(f"{row+1}/{len(ids)}", flush=True)
    else:
        for v in cases:
            print(f"运行 {v}，共 {len(ids)} 局", flush=True)
            launch(v, ids, output[v])
    summarize(meta, output, directory / "summary.csv", timing=mode in ("clock", "speed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", *GROUPS, "tables"], nargs="?", default="smoke")
    parser.add_argument("--fast", type=Path, default=ROOT.parent / "sheep-bot-fast")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if not __debug__:
        sys.exit("复验需要启用 Python 断言")
    if a.mode == "tables":
        for mode, names in GROUPS.items():
            if mode=="uniform" and not (HERE/"results"/"flat.uniform.csv").is_file():
                names=("base","cold")
            if not all((HERE/"results"/f"{n}.{mode}.csv").exists() for n in names):
                print(f"{mode} 没有完整记录，已经跳过")
                continue
            tag = TAGS.get(mode, mode)
            meta = data(HERE / "manifests" / (tag + ".csv"))
            if mode in LIMIT:
                meta = {i: meta[i] for i in choose(meta, LIMIT[mode])}
            print(f"\n{mode}")
            summarize(meta, {n: HERE / "results" / f"{n}.{mode}.csv" for n in names},
                      timing=mode in ("clock", "speed"))
            if mode in ("confirm", "broader", "uniform"):
                print("与未改动的上一版对比")
                summarize(meta, {n: HERE / "results" / f"{n}.{mode}.csv" for n in ("base", "cold")})
        return
    directory = a.out
    if directory:
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    else:
        directory = Path(tempfile.mkdtemp(prefix="sheep-compare-"))
    print(directory, flush=True)
    fast = a.fast.resolve()
    if not (fast / "solver" / "tree.hpp").is_file():
        sys.exit("请用 --fast 指定实际的 sheep-bot-fast 目录")
    jobs = (1 if a.mode in ("clock","speed") else 4) if a.jobs is None else a.jobs
    if not 1 <= jobs <= 32:
        sys.exit("--jobs 取值应在 1 到 32 之间")
    tag = TAGS.get(a.mode, a.mode)
    execute(tag, directory, jobs, fast, a.mode, LIMIT.get(a.mode, 0))


if __name__ == "__main__":
    main()
