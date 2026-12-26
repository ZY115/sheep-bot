"""补充对照。把已经定义的六项消融应用到主测试中尚未做消融的每类 288 局。"""
from argparse import ArgumentParser
import csv
import hashlib
import os
from pathlib import Path
import subprocess

from reproduce import HERE, ROOT, SETS, setup, verify, choose, variant, check_ids, CHANGES, VARIANTS
from tools.make import make_set
from tools.results import data, run

GROUP = {"drop_belief":"isolate","drop_risk":"isolate","drop_info":"isolate",
         **{v:"risk" for v in CHANGES}}
LABEL = {"drop_belief":"belief", "drop_risk":"risk", "drop_info":"info",
         "mean_only":"tail", "separate":"pairing", "oldnet":"specialized"}


def select():
    meta=data(HERE/"manifests"/"confirm.csv")
    first=choose(meta,96)
    used=set(first)
    rest=[i for i in sorted(meta) if i not in used]
    assert len(first)==576 and len(rest)==1728 and len(meta)==2304
    return meta,first,rest


def save(path,rows):
    rows=list(rows)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def compare(meta,first,rest,folder,write=False):
    r=HERE/"results"
    full=data(r/"cold.confirm.csv")
    check_ids(meta,meta,full)
    rows=[]
    for mode,tag in GROUP.items():
        sample=data(r/f"{mode}.{tag}.csv")
        extra=data(folder/f"{mode}.remaining.csv")
        check_ids(meta,first,sample)
        check_ids(meta,rest,extra)
        assert not any(float(t["real"]) for t in extra.values())
        changed={**sample,**extra}
        assert set(changed)==set(full)
        for part,ids in (("initial",first),("remaining",rest),("whole",list(meta))):
            board={i:meta[i] for i in ids}
            versions=[("without",{i:changed[i] for i in ids}),(LABEL[mode],{i:full[i] for i in ids})]
            summary=list(run(board,versions))
            for a,b in zip(summary[::2],summary[1::2]):
                assert a["group"]==b["group"] and a["n"]==b["n"]
                rows.append(dict(portion=part,feature=LABEL[mode],without=a["win"],**b))
                if b["group"]=="all":
                    print(f"{LABEL[mode]:12} {part:9} {a['win']:4} → {b['win']:4} / {b['n']:4}"
                          f"   {b['pp']:+.2f} pp [{b['low']:+.2f}, {b['high']:+.2f}]"
                          f"   p={b['paired_p']}   进度 {b['progress_pp']:+.2f} pp")
    if write:
        save(folder/"sensitivity.csv",rows)
    return rows


def extra_runs(meta,rest,folder,fast,jobs):
    verify(ROOT,HERE/"final.sha256")
    verify(fast,HERE/"baseline.sha256")
    folder.mkdir(parents=True,exist_ok=False)
    deck=folder/"confirm"
    setup(fast,"levels.cpp",folder/"levels")
    make_set(deck,fast,*SETS["confirm"],folder/"levels")
    assert meta==data(deck/"manifest.csv")
    for i in rest:
        assert hashlib.sha256((deck/f"{i}.txt").read_bytes()).hexdigest()==meta[i]["sha256"]
    path=folder/"remaining.ids"
    path.write_text("".join(f"{i}\n" for i in rest))
    setup(ROOT,"arena.cpp",folder/"cold")
    for mode in GROUP:
        binary,mask=VARIANTS[mode]
        if binary in CHANGES:
            origin=folder/("source-"+binary)
            variant(binary,ROOT/"solver",origin/"solver")
            setup(origin,"arena.cpp",folder/binary)
        print(mode,len(rest),flush=True)
        env={**os.environ,"JOBS":str(jobs),"NT":"1","MILLIS":"0","ADAPT":str(mask),
             "HARD":"10","MOST":"12","GUESSES":"32"}
        output=folder/(mode+".remaining.csv")
        subprocess.run([folder/binary,ROOT/"solver/net.bin",deck,"240",path,output],env=env,check=True)
        check_ids(meta,rest,data(output))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--fast",type=Path,default=ROOT.parent/"sheep-bot-fast")
    parser.add_argument("--out",type=Path,help="新目录，重新计算后 1,728 局，不传则复核已有数据")
    parser.add_argument("--jobs",type=int,default=4)
    a=parser.parse_args()
    if not __debug__ or not 1<=a.jobs<=32:
        parser.error("需要启用断言，并行数应在 1 到 32 之间")
    meta,first,rest=select()
    if a.out:
        extra_runs(meta,rest,a.out.resolve(),a.fast.resolve(),a.jobs)
    compare(meta,first,rest,a.out or HERE/"results",bool(a.out))
