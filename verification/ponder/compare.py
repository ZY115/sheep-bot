"""只读重算同牌对照。--rerun 在临时目录生成牌并运行指定 C++ 方案，不连接手机。"""
import argparse
import csv
from collections import defaultdict
from math import comb
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOLS = ROOT/"verification"/"tools"
# 每个补丁是实际受测程序相对旧离线裁判的差异。数字选择该程序内的策略。
MODES = {"original":("referee",0),"jury":("referee",1),"deep":("referee",2),
         "guard":("close",3),"extra":("extra",3),"twice":("twice",1),
         "pool":("pool",1),"seen":("seen",1),"rescue":("rescue",1),"dominant":("dominant",1)}


def load():
    table=defaultdict(dict)
    with (HERE/"pairs.csv").open() as f:
        for r in csv.DictReader(f):
            key=(r["set"],r["policy"])
            i=int(r["case"])
            if i in table[key] or int(r["invalid"]) or int(r["blocked"]):
                raise ValueError((key,i))
            table[key][i]=r
    return table


def summary(base, trial):
    assert set(base)==set(trial)
    for i in base:
        for k in ("seed","n","group","sha256"):
            assert base[i][k]==trial[i][k]
    diff=[int(trial[i]["win"])-int(base[i]["win"]) for i in base]
    gain,loss=diff.count(1),diff.count(-1)
    n=gain+loss
    p=min(1.,2*sum(comb(n,k) for k in range(min(gain,loss)+1))/(2**n))
    passed=sum(int(x["win"]) for x in base.values())
    progress=mean((int(trial[i]["steps"])-int(base[i]["steps"]))/int(base[i]["n"]) for i in base)
    return (len(base),passed,passed+gain-loss,gain,loss,
            round(100*mean(diff),3),round(100*progress,3),round(p,4))


def rerun(table, name, policy, jobs, limit):
    sys.path.insert(0,str(ROOT/"verification"))
    from reproduce import make_set,NORMAL,EXTRA
    tag,mode=MODES[policy]
    rows=table[name,policy]
    spec = {"dev":(36158001,48,NORMAL), "eval":(263410813,32,NORMAL+EXTRA),
            "fresh":(161933811,48,NORMAL), "far":(79749181,16,EXTRA)}
    if not rows: raise ValueError("这个组合未参加对照")
    ids=sorted(rows)[:limit]
    with TemporaryDirectory(prefix="blind-pair-") as work:
        d=Path(work)
        src=d/"judge.cpp"
        flags=["clang++","-O3","-ffast-math","-march=native","-std=c++20","-Wall","-Wextra","-Werror",
               "-I"+str(ROOT/"solver")]
        subprocess.run(flags+[str(TOOLS/"levels.cpp"),"-o",str(d/"levels")],check=True)
        subprocess.run(["patch","-s","-o",str(src),str(TOOLS/"arena.cpp"),str(HERE/(tag+".patch"))],
                       check=True,cwd=d)
        subprocess.run(flags+[str(src),"-o",str(d/"judge")],check=True)
        make_set(d/"boards",ROOT,*spec[name],d/"levels")
        with (d/"boards"/"manifest.csv").open() as f:
            for r in csv.DictReader(f):
                i=int(r["case"])
                if i in rows:assert rows[i]["sha256"]==r["sha256"]
        (d/"ids").write_text("".join(str(i)+"\n" for i in ids))
        env=dict(os.environ,REVIEW=str(mode),HARD="10",MILLIS="0",NT="1",JOBS=str(jobs),
                 MOST="12",ADAPT="7",GUESSES="32",MULTIPLIER="4",EXPAND="64")
        subprocess.run([str(d/"judge"),str(ROOT/"solver/net.bin"),str(d/"boards"),"240",str(d/"ids"),
                        str(d/"output.csv")],check=True,env=env)
        seen=set()
        with (d/"output.csv").open() as f:
            for r in csv.DictReader(f):
                i=int(r["case"])
                seen.add(i)
                for k in ("n","win","steps","path","invalid","blocked","review","change"):
                    assert r[k]==rows[i][k], (i,k,r[k],rows[i][k])
        assert seen==set(ids)
        print(name,policy,len(ids),"局路径与结果吻合")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rerun",choices=MODES)
    ap.add_argument("--set",choices=["dev","eval","fresh","far"],default="eval")
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    t=load()
    if args.rerun:
        if args.jobs<1 or (args.limit is not None and args.limit<1):ap.error("请输入正数")
        rerun(t,args.set,args.rerun,args.jobs,args.limit)
        return
    print("组别 方案 总局数 原通过 新通过 翻盘 失守 通关差(百分点) 进度差(百分点) 双侧精确p")
    for (name,policy),rows in sorted(t.items()):
        if policy!="original":
            print(name,policy,*summary(t[name,"original"],rows))
    for label, names in [("另两批",("fresh","far")), ("验证集合计",("eval","fresh","far")),
                         ("含开发集",("dev","eval","fresh","far"))]:
        for policy in ("dominant","rescue"):
            if not all((n,policy) in t for n in names):
                continue
            def combined(method):
                return {(n,k):row for n in names for k,row in t[n,method].items()}
            print(label,policy,*summary(combined("original"),combined(policy)))

if __name__=="__main__":
    main()
