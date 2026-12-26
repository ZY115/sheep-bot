"""按牌局配对，用发生首次失败的步数和通关数同时比较。"""
import argparse,csv,math
from statistics import mean,stdev
from pathlib import Path
from collections import defaultdict

def data(p):
    with open(p) as f:
        a=list(csv.DictReader(f))
    d={int(x['case']):x for x in a}
    assert len(a)==len(d)
    return d

def report(meta, rows, ids):
    hits=sum(int(rows[i]["win"]) for i in ids)
    at=sum(int(rows[i]["steps"]) for i in ids)
    seconds=sum(float(rows[i]["ms"]) for i in ids)/1000
    return dict(n=len(ids),win=hits,rate=100*hits/len(ids),remaining=mean(int(meta[i]["n"])-int(rows[i]["steps"]) for i in ids),
                progress=100*mean(int(rows[i]["steps"])/int(meta[i]['n']) for i in ids),ms_card=1000*seconds/max(1,at),
                batch=at/sum(int(rows[i]["looks"]) for i in ids),mae=mean(float(rows[i]["mae"]) for i in ids),
                neat=mean(float(rows[i]["neat"]) for i in ids),real=mean(float(rows[i]["real"]) for i in ids),
                invalid=sum(int(rows[i]["invalid"]) for i in ids),blocked=sum(int(rows[i]["blocked"]) for i in ids))
def compare(meta,b,a,ids):
    v=[int(a[i]['win'])-int(b[i]['win']) for i in ids]
    w=[(int(a[i]['steps'])-int(b[i]['steps']))/int(meta[i]['n']) for i in ids]
    g,l=v.count(1),v.count(-1)
    n=g+l
    p=min(1,2*sum(math.comb(n,k) for k in range(min(g,l)+1))/(1<<n))
    m=mean(v)*100; d=196*stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0
    return dict(gain=g,lost=l,pp=m,low=m-d,high=m+d,paired_p=f"{p:.5g}",progress_pp=100*mean(w),identical=sum(a[i]['path']==b[i]['path'] for i in ids))

def run(meta,versions,partial=False,flat=False):
    ids=set(meta)
    for tag,a in versions:ids&=a.keys()
    assert ids
    if not partial:assert len(ids)==len(meta)
    groups=defaultdict(list)
    for i in sorted(ids):
        for tag,a in versions:
            r=a[i]; assert r['n']==meta[i]['n'] and 0<=int(r['steps'])<=int(r['n'])
            assert not int(r["invalid"]) and (r["win"]=="1")== (r["steps"]==r["n"]),r
        groups[meta[i]['group']].append(i)
    groups["all"]=sorted(ids)
    for k,ids in groups.items():
        if flat and k!='all':continue
        for tag,a in versions:
            line=dict(group=k,version=tag,**report(meta,a,ids),**compare(meta,versions[0][1],a,ids))
            yield {k:round(v,4) if isinstance(v,float) else v for k,v in line.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--flat',action='store_true')
    p.add_argument('--csv',action='store_true')
    args=p.parse_args()
    d=data(args.folder/'manifest.csv')
    rows=list(run(d,[(f.stem,data(f)) for f in args.files],args.partial,args.flat))
    if args.csv:
        import sys
        w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        print("game     version         won/n   progress ms/pick batch   mae   neat real  +/-   delta")
        for x in rows:
            print(f"{x['group']:<9}{x['version']:<16}{x['win']:3}/{x['n']:<4}  {x['progress']:5.1f}  {x['ms_card']:5.1f}  {x['batch']:.2f}   {x['mae']:4.1f}   {x['neat']:.2f} {x['real']:.2f}  {x['gain']}/{x['lost']} {x['pp']:+.2f}")
if __name__=='__main__':main()
