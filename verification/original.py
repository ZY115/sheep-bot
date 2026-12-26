"""额外回溯最初的 sheep-bot，与本轮增量比较分开报告。"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp
import csv
import hashlib
import os
import subprocess

from reproduce import HERE, ROOT, SETS, choose, check_ids, setup, verify
from tools.make import make_set
from tools.results import data, run


def compare(tag, previous, output):
    # 只用清单中的前一部分，避免看完战绩再挑例子。
    meta = data(HERE / "manifests" / f"{tag}.csv")
    ids = choose(meta, 96 if tag == "confirm" else 48)
    meta = {i:meta[i] for i in ids}
    assert set(previous) == set(meta)
    # 原版会把当前看得到图案但还没有亮的牌列在连点后面。
    # 裁判检查实际点按时已经解锁。仍被压住就停止这串操作，重新观察。
    for i in ids:
        r = previous[i]
        assert int(r["n"]) == int(meta[i]["n"]) and 0 <= int(r["steps"]) <= int(r["n"])
        assert bool(int(r["win"])) == (r["n"] == r["steps"])
        assert not int(r["invalid"]), (i, "需要排查原版操作")
    versions = [("original",previous)]
    for name in ("base","cold"):
        full=data(HERE/"results"/f"{name}.{tag}.csv")
        series={i:full[i] for i in ids}
        check_ids(meta,ids,series)
        versions.append((name,series))
    rows=list(run(meta,versions))
    total=sum(int(r["blocked"]) for r in previous.values())
    planned=round(sum(float(r["blind"])*int(r["looks"]) for r in previous.values()))
    print(tag,"原版预排后续点击的暗色牌约",planned,"张，截断连点",total,"次。")
    with output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        if r["group"]=="all":
            print(r["version"],f"{r['win']}/{r['n']}",f"{r['rate']:.2f}%",f"{r['pp']:+.2f} pp",f"p={r['paired_p']}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fast", type=Path, default=ROOT.parent/"sheep-bot-fast")
    p.add_argument("--original", type=Path, default=ROOT.parent/"sheep-bot")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path)
    p.add_argument("--tables", action="store_true", help="只复核已有记录")
    args=p.parse_args()
    if not __debug__ or not 1<=args.jobs<=32: p.error("需要 Python 断言，且并行数在 1 至 32 之间")
    if args.out:args.out.mkdir(parents=True,exist_ok=False)
    out=Path(args.out or mkdtemp(prefix="sheep-original-")).resolve()
    fast=args.fast.resolve()
    original=args.original.resolve()
    print(out,flush=True)
    if not args.tables:
        verify(original,HERE/"original.sha256")
        verify(fast,HERE/"baseline.sha256")
        assert (original/"solver/net.bin").read_bytes()==(fast/"solver/net.bin").read_bytes()
        setup(fast,"levels.cpp",out/"levels")
        setup(original,"arena.cpp",out/"original")
    for tag, count in (("confirm",96),("broader",48)):
        raw = (HERE/"results" if args.tables else out) / f"original.{tag}.csv"
        if not args.tables:
            board=out/tag
            make_set(board,fast,*SETS[tag],out/"levels")
            meta=data(board/"manifest.csv")
            assert meta==data(HERE/"manifests"/f"{tag}.csv")
            ids=choose(meta,count)
            for i in ids:
                assert hashlib.sha256((board/f"{i}.txt").read_bytes()).hexdigest()==meta[i]["sha256"]
            path=out/"ids.txt";path.write_text("".join(f"{i}\n" for i in ids))
            env={**os.environ,"ADAPT":"0","HARD":"10","NT":"1","MOST":"12","MILLIS":"0","GUESSES":"32","JOBS":str(args.jobs)}
            subprocess.run([out/"original",original/"solver/net.bin",board,"240",path,raw],env=env,check=True)
        compare(tag,data(raw),out/f"history.{tag}.csv")


if __name__ == "__main__":
    main()
