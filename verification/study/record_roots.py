"""Small numeric archive for candidate, seed and calibration experiments."""
from collections import Counter,defaultdict
from itertools import zip_longest
import json
import shutil
from record import archive,ROOT,write,pack
from run import BASE,indexed,rows,pair,sha
from diagnose import frames


def differences(a,b):
    old=indexed(a/'games.csv')
    new=indexed(b/'games.csv')
    records=[]
    for i,r in sorted(old.items()):
        first=0
        p,q=(rows(k/f'{i}.taps.csv') for k in (a,b))
        for step,(x,y) in enumerate(zip_longest(p,q),1):
            if not x or not y or x['judge']!=y['judge']:
                first=step
                break
        assert bool(first)==(r['path']!=new[i]['path'])
        records.append(dict(case=i,win0=r['win'],win1=new[i]['win'],first_click=first,
                        original=-1 if not first or not x else int(x['judge']),
                        replacement=-1 if not first or not y else int(y['judge']),
                        old_frame=-1 if not first or not x else int(x['after']),
                        new_frame=-1 if not first or not y else int(y['after'])))
    return records


def calibrate(folder,report):
    # Verify calibration of the selected searched candidate against two
    # distinct targets. No imputation of unvisited or provably won actions.
    data=indexed(folder/'games.csv')
    blocks=defaultdict(Counter)
    stats=[]
    for f in rows(report/'frames.csv'):
        outcome=int(data[int(f['case'])]['win'])
        kind=('terminal' if not int(f['moves']) else 'sole' if int(f['moves'])==1 else
              'proof' if int(f['proof']) else 'shortcut' if not int(f['engine']) else
              'unvisited' if not int(f['runs']) else 'searched')
        p,v=float(f['win']),float(f['value'])
        s=int(f['final'])
        for step in [int(f['stage']),'all']:
            q=blocks[step,kind]
            q['n']+=1;q['won']+=outcome
            q['known']+=int(s>=0);q['live']+=int(s==1)
            if kind=='searched':
                q['p']+=p;q['v']+=v;q['error']+=(p-outcome)**2
    for (phase,kind),x in blocks.items():
        n=x['n']
        stats.append(dict(stage=phase,category=kind,n=n,won=x['won'],known=x['known'],live=x['live'],
                          mean_win=round(x['p']/n,7) if kind=='searched' else '',
                          mean_value=round(x['v']/n,7) if kind=='searched' else '',
                          brier=round(x['error']/n,7) if kind=='searched' else ''))
    return stats


def matched(dest):
    ref=BASE/'report1A'
    ra=rows(ref/'frames.csv')
    for lab in 'BCD':
        other=BASE/('replayed1'+lab)
        rb=rows(other/'frames.csv')
        assert len(ra)==len(rb)
        records=[];both=0;old_errors=0;new_errors=0
        for a,b in zip(ra,rb):
            assert all(a[k]==b[k] for k in ('case','after','view','live','unknown','slot','moves'))
            if int(a['unknown']) or not int(a['live']):continue
            both+=1
            old_errors+=1-int(a['final'])
            new_errors+=1-int(b['final'])
            if a['final']==b['final']:continue
            item={k:a[k] for k in ('case','after','view','anchor','slot','moves','live')}
            for j,r in enumerate([a,b]):
                item.update({k+str(j):r[k] for k in ('retained','viable_visits','all_visits','top','guard','tile','rank','why','win','value','runs','final')})
            records.append(item)
        write(dest/('switches-'+lab+'.csv'),records)
        print(lab,both,'previous errors',old_errors,'current',new_errors,'different',len(records))


def seeds(dest):
    metrics=[]
    include={}
    for label in ('stock','vs16000n3'):
        origin=BASE/'compare80'/(label+'-0')
        base=indexed(origin/'round-1.csv')
        for k in range(5):
            offset=104729*k
            folder=BASE/('seeds80' if k else 'compare80')
            arm=f'{label}-{offset}'
            detail=indexed(folder/arm/'round-1.csv')
            baseline=list(rows(folder/arm/'summary.csv'))
            assert all(row['path']==baseline[0]['path'] for row in baseline)
            q=pair(base,detail)
            metrics.append(dict(arm=label,offset=offset,repetitions=len(baseline)-1,
                                wins=baseline[0]['wins'],visits=baseline[0]['visits'],
                                path=baseline[0]['path'],paths_changed=q['paths_changed'],
                                gained=q['gained'],lost=q['lost']))
            pack(folder/arm/'round-1.csv',dest/('seed-'+arm+'.csv.gz'))
            include[arm]=json.loads((folder/'info.json').read_text())['runs'][arm]
    write(dest/'seeds.csv',metrics)
    # Same board, 24 solver seeds. Do not include historical snapshots or real order.
    prefix=BASE/'baseline-prefix.jsonl'
    assert prefix.read_bytes()==(BASE/'seed-duplicate.jsonl').read_bytes()
    replay=[json.loads(x) for x in prefix.read_text().splitlines()]
    assert all(r['start']=='corrected' and r['rollouts']==240 and r['most']==12 for r in replay)
    write(dest/'public-repeats.csv',[dict(seed=r['seed'],won=int(r['won']),step=r['step'],repetition_equal=1) for r in replay])
    (dest/'conditions.json').write_text(json.dumps(include,indent=2)+'\n')
    shutil.copyfile(BASE/'v31/boardrate.json',dest/'v31-boardrate.json')

def samples(dest):
    record=[]
    for arm in ['rootA','fixedB','fixedC','fixedD']:
        report='report1A' if arm=='rootA' else 'replayed1'+arm[-1]
        critical=rows(BASE/report/'critical.csv')
        for r in critical:
            i=r['case']
            for k,first,second in frames(BASE/arm/(i+'.roots.csv')):
                if k!=r['after']:continue
                for row in first+second:
                    record.append(row)
                break
            else:raise ValueError(r)
    write(dest/'traces.csv',record)
    print('synthetic candidate rows at lost first actions',len(record))


def collect(name):
    archive(name,'rootA',['rootB','rootC','rootD'])
    dest=ROOT/name
    # Detailed evidence indexed by synthetic case and observation digest.
    table={}
    for directory in ['report1'+k for k in 'ABCD']+['replayed1'+k for k in 'BCD']:
        origin=BASE/directory
        summary=json.loads((origin/'summary.json').read_text())
        tag=summary['trace']
        table[tag]=dict(summary=summary,meta=json.loads((BASE/tag/'meta.json').read_text()))
        assert summary['frames']==sha(origin/'frames.csv')
        for key in ('bycase','critical','boundary'):
            pack(origin/(key+'.csv'),dest/(tag+'-'+key+'.csv.gz'))
        if not summary['forced']:
            write(dest/(tag+'-calibration.csv'),calibrate(BASE/tag,origin))
            if tag!='rootA':write(dest/(tag+'-first.csv'),differences(BASE/'rootA',BASE/tag))
        pack(BASE/summary['judge']/'cases.csv',dest/(tag+'-judge.csv.gz'))
    (dest/'analysis.json').write_text(json.dumps(table,indent=2)+'\n')
    pack(BASE/'courtA/cases.csv',dest/'courtA-judge.csv.gz')
    matched(dest)
    samples(dest)
    seeds(dest)
    for path in ('results.csv','judged.csv'):
        shutil.copyfile(BASE/'gaps1'/path,dest/('gaps-'+path))
    profiles={k:sha(BASE/k) for k in ('v30/audit.exe','v31/boardrate.exe','judge.exe','certify.exe','certify2.exe','v2/decide.exe')}
    for name in ('v30/roots-src','v30/audit-src','v31/boardrate-src'):
        for p in sorted((BASE/name).rglob('*')):
            if p.is_file():profiles[p.relative_to(BASE).as_posix()]=sha(p)
    (dest/'study-builds.json').write_text(json.dumps(profiles,indent=2)+'\n')


if __name__=='__main__':
    import sys
    collect(sys.argv[1])
