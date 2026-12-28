"""Join the independent post-game judge to the versioned trial records."""
from collections import Counter
import argparse
import csv
import json
import gzip
import io
from archives import ROOT, data
from record import BASE, pack, write


def read(folder,arm):
    index=json.loads((folder/'index.json').read_text())
    return {int(g['case']):g for g in data(folder,index[arm],'games')}


def findings(folder,arms):
    stock=read(folder,'pilot1/stock')
    result=[]
    summaries=[]
    for arm in arms:
        run=read(folder,arm)
        source=folder/(arm.replace('/','_')+'-post.csv.gz')
        raw=gzip.decompress(source.read_bytes()).decode()
        check=list(csv.DictReader(io.StringIO(raw)))
        assert set(check[0])==set('case n steps looks path last_clear trap_after evidence before_slot batch_index batch_size pile plan_margin forced_tail left'.split())
        d={int(r['case']):r for r in check}
        assert len(check)==len(d) and stock.keys()==run.keys()==d.keys()
        for i,m in d.items():
            assert all(m[k]==run[i][k] for k in ('path','n','steps','looks'))
            if run[i]['win']=='1':
                assert m['trap_after']==m['left']=='-1'
            else:
                assert int(m['last_clear'])<=int(m['trap_after'])<=int(m['steps'])
                assert int(m['forced_tail'])+int(m['trap_after'])==int(m['steps'])
                assert int(m['left'])+int(m['steps'])==int(m['n'])
                assert 0<=int(m['evidence'])<=3 and int(m['batch_index'])<int(m['batch_size'])
                assert (m['evidence']=='3')==(m['last_clear']==m['trap_after'])
        for label,g in [('lost',1),('both_failed',0)]:
            sample=[m for i,m in d.items() if int(stock[i]['win'])==g and run[i]['win']=='0']
            n=Counter(int(m['evidence']) for m in sample)
            result.append(dict(arm=arm,subset=label,games=len(sample),bright=n[0],recognized=n[1],
                               hidden=n[2],no_route_after_clear=n[3],
                               later_in_batch=sum(int(m['batch_index'])>0 for m in sample)))
        print(arm,len(check),'verified histories')
    for name in ['pilot1/stock',*arms]:
        records=read(folder,name)
        for subset,part in [('all',list(records.values())),('wins',[r for r in records.values() if r['win']=='1'])]:
            steps=sum(int(r['steps']) for r in part)
            requests=sum(int(r['looks']) for r in part)
            summaries.append(dict(arm=name,subset=subset,games=len(part),steps=steps,requests=requests,
                                   plans_per_100=round(requests*100/steps,5),
                                   blocked=sum(int(r['blocked']) for r in part)))
    return result,summaries


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('arms',nargs='+')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    folder=ROOT/a.folder
    if a.save:
        for arm in a.arms:
            path=BASE/('post-'+arm.split('/')[-1]+'.csv')
            dest=folder/(arm.replace('/','_')+'-post.csv.gz')
            if dest.exists():raise FileExistsError(dest)
            pack(path,dest)
    result,summary=findings(folder,a.arms)
    for fn,line in [('losses.csv',result),('frequency.csv',summary)]:
        if a.save:write(folder/fn,line)
        with (folder/fn).open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in line]
    for row in result:print(row)


if __name__=='__main__':
    main()
