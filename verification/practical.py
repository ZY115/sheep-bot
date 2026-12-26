"""按常用 20 毫秒基础预算、8 搜索线程复验固定的 576 局。单独运行，避免并行任务干扰。"""
from argparse import ArgumentParser
import csv
import hashlib
import os
from pathlib import Path
from collections import Counter
import subprocess
import sys
import time
from reproduce import HERE, ROOT, SETS, choose, check_ids, verify, setup
from tools.results import data, run
from tools.make import make_set

NAMES = ("base","cold")


def records():
    main = data(HERE/"manifests"/"confirm.csv")
    ids = choose(main,96)
    return {i:main[i] for i in ids}


def load_results(meta, folder):
    versions=[]
    for name in NAMES:
        x=data(folder/(name+".practical.csv"))
        check_ids(meta,meta,x)
        assert not (name=="cold" and any(float(r["real"])>0 for r in x.values()))
        versions.append((name,x))
    summary=list(run(meta,versions))
    for x in summary:
        print(f"{x['group']:<9} {x['version']:5}  {x['win']:3}/{x['n']}  {x['rate']:6.2f}%  "
              f"平均进度 {x['progress']:.2f}%  {x['ms_card']:.2f} ms/张  每次 {x['batch']:.2f} 张")
    r=summary[-1]
    print(f"相差 {r['pp']:+.2f} 个百分点，近似 95% 区间 [{r['low']:+.2f}, {r['high']:+.2f}]，"
          f"+{r['gain']}/-{r['lost']}，双侧配对检验 p={r['paired_p']}")
    return summary


def measure(meta, folder, fast):
    verify(ROOT,HERE/"final.sha256")
    verify(fast,HERE/"baseline.sha256")
    folder.mkdir(parents=True,exist_ok=False)
    deck=folder/"confirm"
    setup(fast,"levels.cpp",folder/"levels")
    make_set(deck,fast,*SETS["confirm"],folder/"levels")
    assert data(deck/"manifest.csv")==data(HERE/"manifests"/"confirm.csv")
    for i, row in meta.items():
        assert hashlib.sha256((deck/f"{i}.txt").read_bytes()).hexdigest()==row["sha256"]
    roots={"base":fast,"cold":ROOT}
    for name in NAMES:
        setup(roots[name],"arena.cpp",folder/name)
    settings = {**os.environ,"HARD":"10","MILLIS":"20","MOST":"12","GUESSES":"32","NT":"8","JOBS":"1"}
    seen=Counter()
    one=folder/"one.id"
    temp=folder/"one.csv"
    t0=time.monotonic()
    for k,(i,r) in enumerate(meta.items(),1):
        group=r["group"]
        # 每一类牌单独轮换先后顺序。各版本只打一遍。
        order=NAMES if seen[group]%2==0 else NAMES[::-1]
        seen[group]+=1
        one.write_text(str(i)+"\n")
        for name in order:
            env={**settings, "ADAPT":"7" if name=="cold" else "0"}
            subprocess.run([folder/name,roots[name]/"solver/net.bin",deck,"10000000",one,temp],
                           env=env,check=True)
            check_ids(meta,[i],data(temp))
            lines=temp.read_text().splitlines(keepends=True)
            with (folder/(name+".practical.csv")).open("a") as f:
                f.writelines(lines if k==1 else lines[1:])
        if k==1 or k%12==0:
            print(f"{k}/{len(meta)}   {time.monotonic()-t0:.1f}s",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fast",type=Path,default=ROOT.parent/"sheep-bot-fast")
    p.add_argument("--out",type=Path,help="指定一个尚不存在的目录以重测。省略时只复核逐局成绩")
    opts=p.parse_args()
    if not __debug__:
        sys.exit("请开启 Python 断言")
    meta=records()
    if opts.out:
        measure(meta,opts.out.resolve(),opts.fast.resolve())
    rows=load_results(meta,opts.out or HERE/"results")
    if opts.out:
        with (opts.out/"summary.practical.csv").open("x",newline="") as out:
            w=csv.DictWriter(out,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
