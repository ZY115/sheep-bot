"""离线复核清单、种子分离、图案整组及重复牌局。不调用求解器。"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduce import HERE, ROOT, SETS, setup
from tools.make import make_set
from tools.results import data

NAMES = ("dev", "test2", "pilot", "hold", "open", "confirm", "broader", "clock", "uniform")


def trained(seed):
    """本次新增各轮训练的初始种子，由四份训练程序的循环边界给出。"""
    if 3103973121 <= seed < 3103973121 + 75000:  # generate-risk.cpp
        return True
    if 9581933411 + 32 <= seed < 9581933411 + 12501*32:  # long.cpp
        return True
    for start, rounds in ((40156641, 20000), (11723956417, 72000)):  # duel, pursue
        i, k = divmod(seed - start, 100003)
        if 0 <= i < rounds and k < 12:
            return True
    return False


def check(directory=None):
    seeds, digests, layouts = set(), set(), set()
    if directory:
        setup(ROOT, "levels.cpp", directory / "levels")
    for name in NAMES:
        start, per, groups = SETS[name]
        rows = data(HERE / "manifests" / (name + ".csv"))
        assert set(rows) == set(range(per*len(groups))), name
        assert Counter(r["group"] for r in rows.values()) == {g:per for g in groups}, name
        if directory:
            deck = directory / name
            make_set(deck, ROOT, start, per, groups, directory / "levels")
            assert rows == data(deck / "manifest.csv"), (name, "重新发牌与清单不同")
        for i, row in rows.items():
            s = int(row["seed"])
            assert start <= s < start + len(rows) and groups[(s - start) % len(groups)] == row["group"]
            assert not trained(s) and s not in seeds, (name, i, s)
            seeds.add(s)
            assert row["sha256"] not in digests, (name, i, "牌局重复")
            digests.add(row["sha256"])
            assert 0 < int(row["n"]) <= 640 and int(row["n"]) % 3 == 0
            if directory:
                body = (deck / f"{i}.txt").read_bytes()
                assert hashlib.sha256(body).hexdigest() == row["sha256"]
                lines = [tuple(map(int, line.split())) for line in body.splitlines()]
                assert len(lines) == int(row["n"])
                assert all(n % 3 == 0 for n in Counter(t for x,y,z,t in lines).values())
                digest = hashlib.sha256(repr(sorted(lines)).encode()).hexdigest()
                assert digest not in layouts, (name, i, "去掉行序后重复")
                layouts.add(digest)
        print(name, len(rows), "ok", flush=True)
    print(len(seeds), "个独立编号的牌局均与新增训练的初始种子分离。")
    if directory:
        print(len(layouts), "副牌重新生成后逐局一致，忽略文件行顺序仍然互不重复。")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--decks", action="store_true", help="在临时目录里重新生成全部牌局")
    args = parser.parse_args()
    if not __debug__:
        parser.error("需要启用 Python 断言")
    if args.decks:
        with TemporaryDirectory(prefix="sheep-audit-") as work:
            check(Path(work))
    else:
        check()
