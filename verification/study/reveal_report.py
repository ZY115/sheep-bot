"""Compare all fixed-policy exposures in game-sized clusters. The approximate
standard error treats games, not individual observations, as independent.
"""
import argparse
import math
import statistics
import json
import shutil
from pathlib import Path
from record import ROOT,write,pack
from run import BASE,rows,indexed,sha

REFERENCE=ROOT.parent.parent/'blind/results/paired-reveal.csv'
MODELS=['original','density','blend']

def compute(data,ref):
    result=[]
    assert len(data)==3*len(ref)
    for bucket,count in [('all','reveals'),('bright','bright'),('pile','pile')]:
        group={int(x['case']):x for x in data if x['subset']==bucket}
        assert group.keys()==ref.keys()
        for i,x in group.items():
            check={'bright':'lit_hit','pile':'pile_hit','all':'correct'}[bucket]
            if any(x[k]!=ref[i][j] for k,j in [('count',count),('checks','checks'),('original_hit',check)]):
                raise ValueError((i,bucket))
            if not 0<=int(x['support'])<=int(x['count']):raise ValueError('invalid support')
        def column(k):
            return [float(r[k]) for r in group.values()]
        n=column('count');total=int(sum(n))
        for model in MODELS:
            for key in ['hit','log','brier']:
                raw=column(model+'_'+key)
                diff=[b-a for b,a in zip(raw,column('original_'+key))]
                delta=sum(diff)/total
                residual=[v-delta*m for v,m in zip(diff,n)]
                width=1.96*math.sqrt(len(group))*statistics.stdev(residual)/total
                result.append(dict(model=model,subset=bucket,metric=key,games=len(group),
                    samples=total,support=int(sum(column('support'))),observed=sum(raw),
                    mean=sum(raw)/total,delta=delta,low=delta-width,high=delta+width))
    return result

def report(folder,table):
    data=rows(table);original=indexed(REFERENCE)
    stats=compute(data,original)
    folder.mkdir(parents=True,exist_ok=False)
    pack(table,folder/'reveals.csv.gz')
    write(folder/'metrics.csv',stats)
    src=ROOT.parent
    files=[src/'reveal_eval.cpp',*[src/'gpu'/name for name in (
        'conditional.cu','conditional.h','conditional.py','geometry.hpp','density.hpp',
        'reveals.cpp','check_density.cpp','check_density.py','diverse.hpp','cuda.py')]]
    model=BASE/'density1/face-10.bin'
    output=folder/'weights/density1'
    output.mkdir(parents=True)
    shutil.copyfile(model,output/model.name)
    shutil.copyfile(BASE/'density1/report.json',folder/'training.json')
    assert sha(model)==json.loads((folder/'training.json').read_text())['history'][-1]['sha']
    meta=dict(reference=sha(REFERENCE),dataset=sha(BASE/'hold/manifest.csv'),ids=sha(BASE/'hold/all.ids'),
              games=sha(table),weight=sha(model),predictor=sha(BASE/'reveal_eval.exe'),
              train_actor=sha(BASE/'ppo2/player-12000.bin'),
              profile='Zig 0.15.2 c++ -target x86_64-windows-gnu -mcpu=x86_64_v3 -std=c++20 -O3 -ffast-math -Isolver -fno-sanitize=all -s',
              code={p.name:sha(p) for p in files},generators={p.name:sha(p) for p in
                  (BASE/'face-train.obs',BASE/'face-train.maps',BASE/'face-test.obs',BASE/'face-test.maps')})
    (folder/'fingerprints.json').write_text(json.dumps(meta,indent=2)+'\n')
    for r in stats:
        if r['metric']=='hit':print(r['subset'],r['model'],int(r['observed']),r['samples'],r['mean'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('input',type=Path)
    arg=p.parse_args()
    report(ROOT/arg.out,arg.input)
