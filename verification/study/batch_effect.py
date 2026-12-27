"""Summarize full forced prefixes without exporting features or tap histories."""
import argparse
from pathlib import Path
import json
import numpy as np
from record import BASE,ROOT,write,rows,sha,shutil

DT=np.dtype([('meta','<i4',(9,)),('features','<f2',(128,))])


def inspect(tag):
    src=BASE/tag
    setup=json.loads((src/'setup.json').read_text())
    cfg=setup['parameters']
    checks=json.loads((src/'report.json').read_text())
    assert all(sha(src/name)==digest for name,digest in checks['files'].items())
    game=rows(src/'batch/cases.csv')
    single=rows(src/'teacher/cases.csv')
    assert len(game)==len(single)==cfg['games']
    for i,(a,b) in enumerate(zip(game,single)):
        assert int(a['case'])==i and all(a[k]==b[k]for k in ('case','n','steps','win','path'))
        assert int(a['checked'])==(int(a['rows'])if i<cfg['check']else 0)
    rec=np.memmap(src/'batch/records',dtype=DT,mode='r')
    assert checks['rows']==len(rec)
    g,t,k,n,s,r,j,d,e=rec['meta'].T
    def numbers(key):return np.array([int(v[key])for v in game])
    assert np.array_equal(n,numbers('n')[g]) and np.array_equal(r,numbers('steps')[g])
    assert np.all((s>=t+k)&(s<=n))
    assert np.all((j==-1)|((j>=t+k)&(j<=r)&(s==r)))
    assert np.all((d==0)|((d>=2)&(d<=k)))
    first=np.flatnonzero(k==2)
    lengths=np.diff(np.r_[first,len(k)])
    assert np.all((lengths>=1)&(lengths<=5))
    assert np.array_equal(np.arange(len(k))-np.repeat(first,lengths)+2,k)
    group=g.astype(np.int64)*1024+t
    assert np.all(np.diff(group[first])>0)
    assert np.array_equal(np.repeat(group[first],lengths),group)
    win=s==n
    was=r==n
    up=win&~was
    down=~win&was
    def verify(mask,key):
        assert int(mask.sum())==checks[key] and np.array_equal(np.bincount(g[mask],minlength=len(game)),numbers(key))
    verify(k==2,'plans');verify(up,'gain');verify(down,'loss');verify(d!=0,'disagreements')
    verify(j>=0,'joined');verify(e==1,'immediate')
    start=(d==k)&(d>0)
    late=(d>0)&(k>d)
    assert np.all((k>2)|~late)
    assert np.all((d==0)|start|late)
    root=np.where(d>0,np.arange(len(k))-k+d,np.arange(len(k)))
    assert (group==group[root]).all() and (d==d[root]).all()
    stats=[]
    for depth in (0,2,3,4,5,6):
        mask=(k==depth) if depth else (k>=2)
        def count(m):return int((m&mask).sum())
        def distinct(m):return len(np.unique(g[m&mask]))
        stats.append(dict(tag=tag,taps=depth,choices=count(mask),diverging=count(start),later=count(late),
                          unmodified=count(d==0),immediate=count(e>0),rejoined=count(j>=0),gain=count(up),loss=count(down),
                          saved=distinct(up),lost=distinct(down),first_gain=count(start&up),first_loss=count(start&down),
                          later_gain=count(late&up),later_loss=count(late&down),undo_loss=count(late&down[root]&win),
                          forfeit_win=count(late&up[root]&~win),new_loss=count(late&~down[root]&down),
                          new_gain=count(late&~up[root]&up),name_changed=count((d==0)&(e==0)),
                          same_taps_flips=count((d==0)&(was!=win))))
    # Compare any useful or harmful length with stopping exactly at the
    # first disagreement within each proposal. Count each root only once.
    mg=np.logical_or.reduceat(up,first)
    ml=np.logical_or.reduceat(down,first)
    base_g=np.logical_or.reduceat(up&start,first)
    base_l=np.logical_or.reduceat(down&start,first)
    assert not np.any(mg&ml)
    def boards(sub):return set(g[first[sub]].tolist())
    summary=dict(experiment=tag,games=len(game),plans=len(first),wins=int(numbers('win').sum()),
                 useful=int(mg.sum()),harmful=int(ml.sum()),single_useful=int(base_g.sum()),single_harmful=int(base_l.sum()),
                 potential_saves=len(boards(mg)),potential_losses=len(boards(ml)),
                 extra_saves=len(boards(mg)-boards(base_g)),extra_losses=len(boards(ml)-boards(base_l)))
    return setup,checks,stats,summary


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--save')
    a=p.parse_args()
    table=[];counts=[];metadata={}
    for tag in a.tags:
        cfg,report,allstats,summary=inspect(tag)
        metadata[tag]=dict(inputs=cfg,results=report)
        table.extend(allstats);counts.append(summary)
        print(tag,allstats[0],summary,flush=True)
    if a.save:
        folder=ROOT/a.save
        folder.mkdir(exist_ok=False)
        for tag in a.tags:
            for f in ['batch','teacher']:shutil.copyfile(BASE/tag/f/'cases.csv',folder/f'{tag}-{f}.csv')
        write(folder/'by-length.csv',table)
        write(folder/'by-proposal.csv',counts)
        (folder/'setup.json').write_text(json.dumps(metadata,indent=2)+'\n')
