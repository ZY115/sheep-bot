"""同一可见局面、同一步操作下，评估下一次露面的图案分布。只使用离线测试牌。"""
import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
import statistics
import subprocess
import tempfile

from reproduce import HERE, ROOT, TOOLS, SETS, setup, verify, choose
from tools.make import make_set
from tools.results import data


def summary(manifest, result):
    groups = defaultdict(list)
    for i, r in sorted(result.items()):
        groups[manifest[i]["group"]].append(r)
        groups["all"].append(r)
    for g, rows in groups.items():
        n = sum(int(r["reveals"]) for r in rows)
        total = sum(int(r["checks"]) for r in rows)
        def mean(col):
            return sum(float(r[col]) for r in rows) / n if n else None
        scores = {s+"_"+m: mean(s+"_"+m) for s in ("uniform", "flat","cold") for m in ("log","brier")}
        differences = [(float(r["cold_log"])-float(r["flat_log"]))/int(r["reveals"]) for r in rows if int(r["reveals"])]
        print(g, "games", len(rows), "checks", total, "reveals", n, "logloss/Brier",
              *(f"{key} {scores[key+'_log']:.5f}/{scores[key+'_brier']:.5f}" for key in ("uniform","flat","cold")) if n else ("-",))
        yield dict(group=g, games=len(rows), checks=total, reveals=n, **scores,
                   games_with_reveals=len(differences),
                   per_game_delta=statistics.mean(differences) if differences else None,
                   per_game_se=statistics.stdev(differences)/len(differences)**.5 if len(differences)>1 else None)


def save(meta, selected, result, dest):
    assert set(result)==set(selected)
    rows = list(summary(meta,result))
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",choices=["confirm","broader","dev"])
    p.add_argument("--out",type=Path)
    p.add_argument("--fast",type=Path,default=ROOT.parent/"sheep-bot-fast")
    p.add_argument("--count",type=int,default=24,help="每组取前几局")
    args=p.parse_args()
    if args.count<1 or not __debug__:
        p.error("需要正数和已启用的 Python 断言")
    if args.out: args.out.mkdir(exist_ok=False,parents=True)
    out=Path(args.out or tempfile.mkdtemp(prefix="card-forecast-")).resolve()
    print(out,flush=True)
    base=args.fast.resolve()
    verify(base,HERE/"baseline.sha256")
    setup(base,"levels.cpp",out/"levels")
    setup(ROOT,"next_face.cpp",out/"forecast")
    tag=args.tag; land=out/tag
    make_set(land,base,*SETS[tag],out/"levels")
    meta=data(land/"manifest.csv")
    assert meta==data(HERE/"manifests"/(tag+".csv"))
    selected=choose(meta,args.count)
    ids=out/"ids.txt"; ids.write_text("".join(f"{i}\n" for i in selected))
    for i in selected:
        assert hashlib.sha256((land/f"{i}.txt").read_bytes()).hexdigest()==meta[i]["sha256"]
    raw=out/f"forecast.{tag}.csv"
    subprocess.run([out/"forecast",land,ids,raw],check=True)
    save(meta,selected,data(raw),out/f"scores.{tag}.csv")


if __name__=="__main__":
    main()
