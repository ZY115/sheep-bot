"""Small deterministic checks for scene choice, alignment and uncertain labels."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
from compare_phone import Audit
from frame_samples import selected,trial
from frame_proof import position
from frame_report import estimate


def scenario():
    # Nine complete triples, then three singleton faces and their copies.
    # Disjoint positions let us impose a known camera offset and reorder.
    kinds=[i//3 for i in range(27)]+[9,10,11]*3
    deck=[(i%7*8,i//7*8,1,t)for i,t in enumerate(kinds)]
    session=[]
    class Recorder:
        def request(self,text,timeout):
            session.append((text,'line 0'))
            return 'line 0'
    def ask(n,seed):
        deck_labels=lambda i:(deck[i][3]+7)%12
        counts=Counter(deck_labels(i)for i in range(n))
        tray=[c for c,v in counts.items()for _ in range(v%3)]
        removed=[counts[i]//3*3 for i in range(15)]
        taps=[(x+4,y-8,100,deck_labels(i))for i,(x,y,z,t) in enumerate(deck[:n])]
        tiles=[trial.solver.Tile(x+4,y-8,100,deck_labels(i))for i,(x,y,z,t) in enumerate(deck)if i>=n]
        sit=trial.solver.Situation(tiles[::-1],tray,15,removed,hidden=-1,past=taps[::-1],mind=['sample'])
        trial.solver.decide(sit,0.,240,threads=1,seed=seed,session=Recorder())
    for n in (29,30,30,31,32):ask(n,n+101)
    mid,high=selected(session)
    assert mid['step']==30 and mid['index']==2 and mid['pressure']=='medium'
    assert high['step']==32 and high['index']==4 and high['pressure']=='high'
    assert 'sample'not in mid['question'] and 'mind 0'in high['question']
    with TemporaryDirectory()as d:
        path=Path(d)/'deck.txt'
        path.write_text('\n'.join(' '.join(map(str,row))for row in deck))
        judge=Audit(path)
        for q in (mid,high):
            mapped,reason=position(q,deck,judge,list(range(q['step'])))
            assert reason=='ok'and list(mapped.values())==list(reversed(range(q['step'],36)))
            broken=deepcopy(q)
            text=broken['question'].splitlines()
            first=text[5].split()
            first[0]=str(int(first[0])+2)
            text[5]=' '.join(first)
            broken['question']='\n'.join(text)
            assert position(broken,deck,judge,list(range(q['step'])))[0]is None
            assert position(q,deck,judge,[0])[1]=='short'


def bounds():
    count=0
    for choices in itertools.product((-1,0,1),repeat=4):
        def entry(i,u,v):
            return dict(case=i,stock=u,selected=v,mapping='ok',equal=0)
        rows=[entry(i,*choices[2*i:2*i+2]) for i in range(2)]
        rows.append(dict(entry(0,-1,-1),equal=1))
        r=estimate(rows,2)
        alternatives=[]
        for solution in itertools.product(*((0,1)if t<0 else (t,)for t in choices)):
            a,b,c,d=solution
            alternatives.append(100*(b+d-a-c)/3)
        assert abs(r['floor']-min(alternatives))<1.e-9
        assert abs(r['ceiling']-max(alternatives))<1.e-9
        assert r['lower']<=r['floor']<=r['ceiling']<=r['upper']
        count+=1
    print('all mappings, scene samples and',count,'sets of uncertainty bounds checked')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    scenario()
    bounds()
