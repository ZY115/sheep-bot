"""在相同的离线观测点比较两个常驻 Python 接口，从调用 decide 到返回。"""
from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import hashlib
import importlib.util
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from reproduce import HERE, ROOT, SETS, verify, setup
from tools.make import make_set
from tools.results import data


def load(work, source, name):
    # 编译放在临时副本中，原目录既不建缓存也不替换二进制。
    module = work/name
    module.mkdir()
    for glob in ("*.hpp", "*.inc", "*.bin", "decide.cpp", "__init__.py"):
        for path in (source/"solver").glob(glob):
            shutil.copyfile(path, module/path.name)
    spec = importlib.util.spec_from_file_location("sheep_time_"+name, module/"__init__.py")
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    api.build()
    return api


def read_frame(api, line):
    it = iter(map(int, line.split()))
    def one():
        return next(it)
    def many(n):
        return [one() for _ in range(n)]
    tag, kinds = one(), one()
    bar = many(one())
    cleared = many(kinds)
    tiles = [api.Tile(*many(5), lit=bool(one())) for _ in range(one())]
    past = [tuple(many(4)) for _ in range(one())]
    last, face = one(), one()
    fog = [tuple(many(2)) for _ in range(one())]
    assert list(it) == [] and sum(cleared)+len(bar)==len(past) and not any(k%3 for k in cleared)
    state = api.Situation(tiles, bar, kinds, cleared, hidden=-1, moves=0, shuffles=0, undos=0,
                          past=past, last=last, last_kind=face, fog=fog)
    return tag, state


def frames(work, fast):
    verify(fast, HERE/"baseline.sha256")
    setup(fast, "levels.cpp", work/"levels")
    setup(ROOT, "next_face.cpp", work/"sampler")
    deck = work/"clock"
    make_set(deck, fast, *SETS["clock"], work/"levels")
    meta = data(deck/"manifest.csv")
    assert meta == data(HERE/"manifests/clock.csv")
    for i, row in meta.items():
        assert hashlib.sha256((deck/f"{i}.txt").read_bytes()).hexdigest() == row["sha256"]
    ids = work/"ids"
    ids.write_text("".join(f"{i}\n" for i in sorted(meta)))
    target = work/"frames.txt"
    subprocess.run([work/"sampler", deck, ids, target, "--frames"], check=True)
    lines = target.read_text().splitlines()
    assert set(int(l.split()[0]) for l in lines) == set(meta)
    return lines


def calculate(out, work, fast, stack):
    lines = frames(work, fast)
    names = ["base","cold"]
    models = [load(work, path, name) for path, name in zip((fast,ROOT), names)]
    sessions = [stack.enter_context(api.Session()) for api in models]
    for api, session in zip(models, sessions):
        api.warm(session=session)
    states = [[read_frame(api,line) for api in models] for line in lines]
    modes = {"fixed": (0, 240, 1), "timed": (.020, 10_000_000, 8)}
    print(len(lines), "个观测点", flush=True)
    with out.open("x",newline="") as f:
        cols = ["mode", "repeat", "case", "step", "model", "ms", "line", "runs", "lead"]
        writer = csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for mode, args in modes.items():
            for repeat in range(2):
                for n, observations in enumerate(states):
                    for j in ((1,0) if (repeat+n)%2 else (0,1)):
                        case, obs = observations[j]
                        step = len(obs.past)
                        start = perf_counter_ns()
                        a = models[j].decide(obs, *args, seed=step+1, session=sessions[j])
                        ms = (perf_counter_ns()-start)/1e6
                        assert max(a.move_out, a.shuffle, a.undo)<0
                        assert all(c.route_moves<=0 and c.tile>=0 for c in a.options)
                        assert a.line and all(obs.tiles[i].lit and obs.tiles[i].kind>=0 for i in a.line)
                        writer.writerow(dict(mode=mode, repeat=repeat, case=case, step=step, model=names[j],
                                             ms=round(ms,4), line=len(a.line), runs=sum(c.runs for c in a.options),
                                             lead=a.line[0]))
                f.flush()
                print(mode, repeat+1, "ok", flush=True)


def report(table):
    with table.open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["mode"], r["repeat"], r["case"], r["step"], r["model"]) for r in rows}
    observations = {(r["case"],r["step"]) for r in rows}
    assert {int(i) for i,step in observations}==set(range(48))
    assert len(keys) == len(rows) == 8*len(observations)
    for mode in ("fixed","timed"):
        for name in ("base","cold"):
            part = [r for r in rows if r["model"]==name and r["mode"]==mode]
            assert {(r["case"],r["step"],r["repeat"]) for r in part}=={
                (i,s,k) for i,s in observations for k in ("0","1")}
            if mode=="fixed":
                assert len({(r["case"], r["step"], r["lead"], r["line"], r["runs"]) for r in part})==len(observations)
            ms = sorted(float(r["ms"]) for r in part)
            assert ms[0]>0
            print(f"{mode:6} {name:5} n={len(ms)}  平均 {mean(ms):.2f}  中位 {median(ms):.2f}  "
                  f"P90 {ms[(9*len(ms)-1)//10]:.2f} ms  平均建议 {mean(int(r['line']) for r in part):.2f} 张")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fast", type=Path, default=ROOT.parent/"sheep-bot-fast")
    p.add_argument("--out", type=Path, help="新的逐帧 CSV 文件。省略时只复核已有测量")
    a=p.parse_args()
    if not __debug__:
        p.error("需要启用 Python 断言")
    if a.out:
        with TemporaryDirectory(prefix="sheep-frames-") as folder, ExitStack() as stack:
            calculate(a.out.resolve(), Path(folder), a.fast.resolve(), stack)
    report(a.out or HERE/"results"/"frames.csv")


if __name__ == "__main__":
    main()
