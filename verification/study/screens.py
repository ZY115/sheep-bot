"""Keep only numeric measurements and hashes from synthetic phone tests."""
from pathlib import Path
import argparse
import csv
import json
import statistics
from collections import defaultdict
from record import ROOT,write
from run import BASE,indexed

def values(records):
    n=sum(r['accepted'] for r in records)
    def rate(key):return round(100*sum(r[key] for r in records)/max(1,n),3)
    return dict(games=len(records),won=sum(r['result']=='won' for r in records),
                lost=sum(r['result']=='Lost' for r in records),
                stopped=sum(r['result'] not in ('won','Lost') for r in records),
                waste=sum(r['wasted'] for r in records),
                errors=sum(not r['synchronized'] for r in records),
                terminal_mismatch=sum((r['result']=='won')!=(r['device']=='won') for r in records),
                accepted=n,seconds=rate('device_s'),shots=rate('shots'),calls=rate('requests'),
                wall_seconds=rate('wall_s'),max_crowd=max((r['peak'] for r in records),default=0))


def compare(first,second):
    ids=sorted(first.keys()&second.keys())
    for i in ids:
        for key in ('n','board','seed','lag','flight','fade','shot','tap','timeline','freeze','drop','limit','deaf'):
            assert first[i][key]==second[i][key],(key,i)
    shared=[i for i in ids if first[i]['result']==second[i]['result']=='won']
    both={}
    for prefix,table in [('stock',first),('arm',second)]:
        both.update({prefix+'_'+k:v for k,v in values([table[i] for i in ids]).items()})
        both.update({prefix+'_shared_'+k:v for k,v in values([table[i] for i in shared]).items()
                     if k in ('seconds','shots','calls','wall_seconds')})
    total=lambda d:sum(d[i]['device_s'] for i in shared)
    gains=[1-second[i]['device_s']/first[i]['device_s'] for i in shared]
    both.update(new_wins=sum(first[i]['result']!='won' and second[i]['result']=='won' for i in ids),
                lost_wins=sum(first[i]['result']=='won' and second[i]['result']!='won' for i in ids),
                shared=len(shared),quicker=sum(g>0 for g in gains),
                total_saved_pct=round(100*(1-total(second)/total(first)),3) if shared else '',
                median_saved_pct=round(100*statistics.median(gains),3) if shared else '')
    return both


def rows(tags):
    cases=indexed(BASE/'dev'/'manifest.csv')
    output=[]
    for name in tags:
        for line in (BASE/(name+'.jsonl')).read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            assert r['board']==cases[r['case']]['sha256'] and r['n']==int(cases[r['case']]['n'])
            item={k:r[k] for k in ('arm','case','group','board','n','solver','seed','drop','limit','result',
                                   'device','steps','accepted','synchronized','clicks','wasted','shots',
                                   'peak','requests','searches','plans','offered','device_s','wall_s','median_ms','p95_ms')}
            item.update({key:r.get(key,False) for key in ('schedule','poll','adaptive','rhythm','timeline')})
            item.update(deaf=r.get('deaf',0.),freeze=str(r.get('freeze')),weights=json.dumps(r['weights'],sort_keys=True))
            for k,val in zip(('shot','tap','lag','flight','fade'),r.get('latency',[.028,.083,.30,.42,.46])):
                item[k]=val
            assert all(len(s)==64 and int(s,16)>=0 for s in r['weights'].values())
            output.append(item)
    return output


def collect(prefix,sets):
    dest=ROOT/prefix
    dest.mkdir(exist_ok=False)
    data=[]
    summary=[]
    reference=None
    for spec in sets:
        name,files=spec.split('=')
        records=rows(files.split(','))
        assert len(records) and len({(r['arm'],r['solver'],r['weights']) for r in records})==1
        byid={r['case']:r for r in records}
        assert len(byid)==len(records)
        data.extend(dict(series=name,**r) for r in records)
        if reference is None:
            assert all(r['arm']=='stock' for r in records)
            reference=byid
        assert set(byid)<=set(reference)
        summary.append(dict(series=name,arm=records[0]['arm'],**compare(reference,byid)))
    write(dest/'phone.csv',data)
    write(dest/'paired.csv',summary)
    verify(dest)


def verify(dest):
    tables=defaultdict(dict)
    with (dest/'phone.csv').open(newline='',encoding='utf8') as f:
        for raw in csv.DictReader(f):
            for k in ('case','n','accepted','wasted','shots','requests','peak'):raw[k]=int(raw[k])
            for k in ('device_s','wall_s'):raw[k]=float(raw[k])
            assert raw['synchronized'] in ('True','False')
            raw['synchronized']=raw['synchronized']=='True'
            table=tables[raw['series']]
            assert raw['case'] not in table and 0<=raw['accepted']<=raw['n']
            table[raw['case']]=raw
    reference=next(iter(tables.values()))
    with (dest/'paired.csv').open(newline='',encoding='utf8') as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(tables)
    for entry,(series,data) in zip(saved,tables.items()):
        assert entry['series']==series and set(data)<=set(reference)
        assert entry['arm']==next(iter(data.values()))['arm']
        for key,v in compare(reference,data).items():
            assert str(v)==entry[key],(key,v,entry[key])
    print(dest.name,len(tables),'phone series',sum(len(t) for t in tables.values()),'rows checked')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('archive')
    cli.add_argument('series',nargs='*')
    args=cli.parse_args()
    if args.series:collect(args.archive,args.series)
    else:verify(ROOT/args.archive)
