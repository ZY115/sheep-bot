"""Collect recognized geometry in synthetic scenes, without storing any pixels.

Separate local numerical answers aid diagnosis only. The repair procedure
never receives a true depth value, screen source, or hidden card identity.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from pathlib import Path
from run import BASE,indexed,sha
from scan_layers import render,init,edges
from visibility import fixed,mask


def scene(job):
    data=[]
    def keep(step,observed,dims,depth):
        data.append([job[0],step,observed,[float(r[1])for r in dims],depth])
    render(job,record=keep)
    return data


def build(dest,name,jobs,stride,count):
    src=BASE/name
    manifest=indexed(src/'manifest.csv')
    keys=sorted(manifest)[:count]
    with dest.open('x')as out,ProcessPoolExecutor(jobs,initializer=init)as pool:
        total=0
        for i,data in enumerate(pool.map(scene,[(k,manifest[k],src,stride)for k in keys])):
            out.writelines(json.dumps(row,separators=(',',':'))+'\n'for row in data)
            total+=len(data)
            if i%32==31 or i+1==len(keys):
                out.flush()
                print(i+1,total,flush=True)
    print(name,sha(src/'manifest.csv'),sha(dest))


def samples(path):
    with path.open()as stream:
        for line in stream:
            game,step,rows,seen,depth=json.loads(line)
            frame=list(map(tuple,rows))
            actual={r[:2]:z for r,z in zip(frame,depth) if z is not None}
            yield game,step,frame,seen,actual


def audit(path):
    totals=Counter()
    for _,_,frame,seen,actual in samples(path):
        fixed_frame=fixed(frame)
        expected,prior=edges(frame,actual)
        later=edges(fixed_frame,actual)[1]
        totals['n']+=len(expected)
        totals['bad']+=len(expected-prior)
        totals['fix']+=len((expected-prior)&later)
        totals['wrong']+=len(expected-later)
        for i,j in expected-later:
            a,b=frame[i],frame[j]
            shared=mask(*a[:2],*b[:2])
            for x,y,z,k,p,t in frame:
                if t:shared&=~mask(*a[:2],x,y)
            totals['intersection hidden'if not shared else 'intersection visible']+=1
            totals['same level'if a[2]==b[2] else 'reversed']+=1
            totals['known both' if min(a[3],b[3])>=0 else 'unread']+=1
            totals['horizontal' if a[1]==b[1] else 'vertical' if a[0]==b[0] else 'diagonal']+=1
            totals['edited frame'if fixed_frame!=frame else 'unchanged frame']+=1
            totals['with unknown locations' if len(actual)<len(frame)else 'all mapped']+=1
            totals['true above' if a[1]<b[1] else 'true below or same']+=1
    print(dict(totals))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('--build',choices=['dev','pilot'])
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--stride',type=int,default=20)
    p.add_argument('--count',type=int,default=320)
    a=p.parse_args()
    if a.build:build(a.cache,a.build,a.jobs,a.stride,a.count)
    audit(a.cache)
