"""Compare the delayed-clear rule with an independent exact prefix search."""
from types import SimpleNamespace
from random import Random
import sys
import foundation
from control import solver
from defer import Alternative
from field_routes import maximum
from visibility import repair


def situation(bar,chains):
    tiles=[]
    for col,chain in enumerate(chains):
        for j,t in enumerate(chain):
            tiles.append(solver.Tile(4*j,12*col,1000 if j==0 else 901-j,t,lit=j==0))
    tiles.sort(key=lambda t:not t.lit)
    return solver.Situation(tiles,list(bar),7,[0]*7,[0]*7,hidden=-1)


def verify(label):
    cfg=SimpleNamespace(deeper=label,groups=8,budget=16000)
    engine=Alternative(cfg)
    # Either use the free 0 right now, or first lift 4 and consume a
    # different 0 to expose two further groups without using a tool.
    example=situation([0,0,1,2,3],[[0],[4,0,5,5,5,6,6,6]])
    d=engine.inspect(cfg,example,set(),0)
    assert [(x.tap,x.groups) for x in d]==[(0,1),(1,3)],d
    cap=SimpleNamespace(deeper=label,groups=2,budget=1)
    assert not engine.inspect(cap,example,set(),0)[1:]
    rng=Random(154481)
    checks=witnesses=0
    for _ in range(1800):
        slots=rng.randrange(3,6)
        bar=[0,0]+[k+1 for k in range(slots-2)]
        piles=[[0],[rng.randrange(1,7),0]]
        for _ in range(rng.randrange(1,7)):piles[1].append(rng.randrange(7))
        if rng.randrange(2):piles.append([rng.randrange(7),rng.randrange(7)])
        s=situation(bar,piles)
        out=engine.inspect(cfg,s,set(),0)
        if not out:continue
        baseline=maximum(repair(s,area=1),lambda t:True)
        assert out[0].groups==baseline[0]
        checks+=1
        for candidate in out[1:]:
            witnesses+=1
            assert candidate.groups<=baseline[candidate.tap] and candidate.groups>baseline[0]
    print('synthetic example 1 -> 3, checked',checks,'incumbents and',witnesses,'positive alternatives')


if __name__=='__main__':verify(sys.argv[1])
