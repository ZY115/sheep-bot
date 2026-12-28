"""Index exact small-game comparisons using only public descriptions and counts."""
import argparse
import json
from pathlib import Path
from micro import SPECS
from record import ROOT,write
from run import BASE,sha


def export(dest,run,n):
    src=BASE/run
    files=json.loads((src/'hashes.json').read_text())
    params=json.loads((src/'parameters.json').read_text())
    assert set(files)==set(SPECS)==set(params['cases'])
    for k,v in params['files'].items():assert sha(Path(__file__).with_name(k))==v
    for k,v in params['weights'].items():assert sha(k)==v
    for p in ['hashes.json','parameters.json']:
        (dest/(run+'-'+p)).write_bytes((src/p).read_bytes())
    tally=[];gaps=[];openings=[];out={}
    for name in files:
        srcfile=src/(name+'.json')
        assert sha(srcfile)==files[name]
        d=json.loads(srcfile.read_text())
        assert not d.get('unknown') and tuple(d['spec'])==SPECS[name]
        assert [a['policy']for a in d['actions']]==params['policies']
        (dest/(run+'-'+name+'.json')).write_bytes(srcfile.read_bytes())
        for idx,mode in enumerate(('uniform','adjacent')):
            summary=dict(case=name,distribution=mode,deals=d['support'],mass=d['masses'][idx],
                         perfect=d['clairvoyant'][idx],optimal=d['optimal'][idx])
            out[name,mode]=summary
            for j,q in d['opening'].items():openings.append(dict(**summary,column=j,value=q[idx]))
            for r in d['actions']:
                assert r['stopped']==0
                val=r['won'][idx]
                spent=r['loss_by_depth'][idx]
                assert 0<=val<=summary['optimal']<=summary['perfect']<=summary['mass']
                assert sum(spent.values())==summary['optimal']-val
                tally.append(dict(**summary,policy=r['policy'],seed=params['seed'],action=r['first'],
                                  won=val,information=summary['perfect']-summary['optimal'],
                                  policy_gap=summary['optimal']-val))
                for depth,gap in spent.items():
                    gaps.append(dict(case=name,distribution=mode,policy=r['policy'],depth=depth,gap=gap))
    if not n:write(dest/'opening.csv',openings)
    write(dest/(run+'-totals.csv'),tally)
    write(dest/(run+'-regret.csv'),gaps)
    return out


def main(a):
    dest=ROOT/a.name
    dest.mkdir(exist_ok=False)
    ref=export(dest,a.primary,0)
    assert export(dest,a.second,1)==ref
    route=BASE/a.route/'observe.json'
    build=BASE/a.binary/'small.json'
    assert sha(route)==json.loads(build.read_text())['route']
    for run in (a.primary,a.second):
        assert sha(build)==json.loads((BASE/run/'parameters.json').read_text())['build']
    for f in (route,build):(dest/f.name).write_bytes(f.read_bytes())
    print(len(ref),'small distributions consistent')


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--primary',default='micro1')
    p.add_argument('--second',default='micro2')
    p.add_argument('--route',default='route78')
    p.add_argument('--binary',default='mini78')
    main(p.parse_args())
