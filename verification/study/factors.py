"""Switch four optional decision components without changing the trained inputs.

Run only on the screening distributions. There is no connection between this
study and the frozen decisions on the validation or phone sets.
"""
import argparse
import json
from pathlib import Path
import sys
import csv
import gzip
import io
import itertools
import statistics as stats
import math

HERE=Path(__file__).resolve().parent
FACTORS=['capacity','handoff','safeguards','batch']
FULL='planf1e14p500r0'
KEYS=[
    {'CAPACITY','SETTLE','SETTLE_FROM','SETTLE_BONUS','SETTLE_NODES','WINDOW','PRESSURE','BONUS','SPARE'},
    {'THIRD','LATER','STAGE','STAGE_AT','STAGE_REVERSE'},
    {'DRAW','DRAW_FLAGS','DRAW_FROM','DRAW_MARGIN','DRAW_BONUS','TIGHT','TIGHT_FLAGS','TIGHT_MARGIN',
     'COMPLETE','MAINTAIN','PROLONG','RESERVE','RESERVE_FLAGS','RESERVE_READY'},
    {'CHAIN','SPAN','BATCH_CAP','BATCH_PLAN','BATCH_PRICE','BATCH_REBATE'},
]
MASKS=list(range(16))


def design():
    from rounds import ARMS
    item=ARMS[FULL]
    keys=set().union(*KEYS)
    assert len(keys)==sum(map(len,KEYS))and not keys-item.keys()
    core={k:v for k,v in item.items()if k not in keys}
    plans={}
    for mask in MASKS:
        p=dict(core)
        for b,fields in enumerate(KEYS):
            if mask>>b&1:p.update({k:item[k]for k in sorted(fields)})
        plans[f'part{mask:02d}']=p
    assert plans['part15']==item
    assert plans['part01']==ARMS['slack6500u50z0d']
    return plans


def launch(a):
    from rounds import ARMS,compare
    from record import readset,BASE,sha
    assert sys.platform=='win32'and 1<=a.jobs<=16
    plans=design()
    assert len(plans)==16
    for name,p in plans.items():
        assert name not in ARMS
        ARMS[name]=p
    home=BASE/a.out
    home.mkdir(exist_ok=True)
    marker=home/'design.json'
    cfg=dict(dataset=a.dataset,jobs=a.jobs,build=a.build,plans=plans,source=sha(__file__),
             manifest=sha(BASE/a.dataset/'manifest.csv'),binary=sha(BASE/a.build/'agent.exe'))
    if marker.exists():assert json.loads(marker.read_bytes())==cfg
    else:
        with marker.open('x')as f:json.dump(cfg,f,sort_keys=True,indent=2)
    for key in plans:
        if (home/key/'stats.json').exists():
            _,m,d=readset(a.out+'/'+key)
            assert m['exe']==cfg['binary']and m['manifest']==cfg['manifest']
            continue
        compare(a.out,a.dataset,a.build,[key],a.jobs)
    _,_,data=readset(a.out+'/part15')
    source='pilot112' if a.dataset=='pilot'else 'screen-aq'
    _,_,old=readset(source+'/'+FULL)
    assert old.keys()==data.keys()
    for i in old:assert all(data[i][k]==old[i][k]for k in ('win','looks','steps','path','invalid'))
    print('Full setting exactly reproduced',len(data),'complete paths')


def margins(samples):
    # One row per independent game. Sum the four unrounded Shapley
    # contributions multiplied by 24 to keep the accounting integral.
    orders=list(itertools.permutations(range(4)))
    def effect(values):
        result=[0]*4
        for b in range(4):
            for m in MASKS:
                if m>>b&1:continue
                n=m.bit_count()
                result[b]+=(values[m|(1<<b)]-values[m])*math.factorial(n)*math.factorial(3-n)
        assert sum(result)==24*(values[15]-values[0])
        return result
    # Independent definition from the list of all 24 addition orders.
    for vector in ([m==code for m in MASKS]for code in MASKS):
        reference=[0]*4
        for order in orders:
            m=0
            for b in order:
                reference[b]+=vector[m|(1<<b)]-vector[m]
                m|=1<<b
        assert reference==effect(vector)
    n=len(samples[0])
    out=[]
    def summarize(x):
        return (stats.fmean(x),1.96*stats.stdev(x)/math.sqrt(n))
    for metric in ('win','looks','steps'):
        board=[[int(samples[m][i][metric])for m in MASKS]for i in range(n)]
        values=[effect(y)for y in board]
        for b,label in enumerate(FACTORS):
            delta=[v[b]/24 for v in values]
            mean,radius=summarize(delta)
            first=[v[1<<b]-v[0]for v in board]
            last=[v[15]-v[15^(1<<b)]for v in board]
            scale=100 if metric=='win'else 1
            out.append(dict(metric=metric,factor=label,n=n,
                            contribution=scale*mean,lower=scale*(mean-radius),upper=scale*(mean+radius),
                            contributed_total=mean*n,changed=sum(bool(v)for v in delta),
                            alone_total=sum(first),last_total=sum(last),
                            improved_last=sum(v>0 for v in last),reduced_last=sum(v<0 for v in last)))
    return out


def export(a):
    from record import readset,archive,include_models,BASE,ROOT
    import shutil
    names=[a.out+'/part%02d'%i for i in MASKS]
    folder=ROOT/a.export
    archive(a.export,names[0],names[1:])
    include_models(a.export)
    shutil.copyfile(BASE/a.out/'design.json',folder/'design.json')
    verify(folder,create=True)


def verify(folder,create=False):
    index=json.loads((folder/'index.json').read_bytes())
    config=json.loads((folder/'design.json').read_bytes())
    assert len(index)==16
    samples={}
    for name,m in index.items():
        task=name.split('/')[-1]
        mask=int(task[4:])
        assert task=='part%02d'%mask and m['exe']==config['binary']
        assert m['manifest']==config['manifest']
        assert all(m['parameters'][k if k=='GUARD'else 'STUDY_'+k]==v
                   for k,v in config['plans'][task].items())
        file=folder/m['games_file']
        with gzip.open(file,'rt',encoding='utf-8-sig')as f:
            table={int(r['case']):r for r in csv.DictReader(f)}
        assert set(table)==set(range(len(table)))and not any(int(r['invalid'])for r in table.values())
        samples[mask]=table
    assert set(samples)==set(MASKS)
    for k in MASKS:assert [r['n']for i,r in sorted(samples[k].items())]==[r['n']for i,r in sorted(samples[0].items())]
    rows=margins(samples)
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    dest=folder/'contributions.csv'
    if create:
        with dest.open('xb')as f:f.write(buf.getvalue().encode())
    assert dest.read_bytes()==buf.getvalue().encode()
    for r in rows:
        if r['metric']=='win':print(r)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--dataset',choices=('pilot','screen16'),default='pilot')
    p.add_argument('--build',default='v82')
    p.add_argument('--jobs',type=int,default=16)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--export')
    mode.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if a.verify:verify(Path(a.out))
    elif a.export:export(a)
    else:launch(a)
