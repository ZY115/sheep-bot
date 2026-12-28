"""Compare the analytic stopping rule with unrestricted, contingent small-game enumeration."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from random import Random
import sys
from evidence import HERE,save,digest
from risk import Chance


def direct(tiles,hand,pool,replace,same):
    n=len(tiles)
    links=[{j for j,(u,v,w,*rest) in enumerate(tiles) if w>z and max(abs(x-u),abs(y-v))<8}
           for x,y,z,*row in tiles]
    assert all(bool(need)==(not tile[5]) for need,tile in zip(links,tiles))
    def actions(state):
        return [i for i,(face,h) in enumerate(state) if face>=0 and all(state[j][0]<0 for j in links[i])]
    def play(i,state,tray,remaining):
        k,h=state[i]
        if tray[k]==2:return Fraction(1)
        if sum(tray)==6:return Fraction(0)
        after=list(tray);after[k]+=1
        position=list(state)
        if not h or not sum(remaining):
            position[i]=(-1,0)
            return best(tuple(position),tuple(after),remaining)
        weights=[v*(same if i==k else 1) for i,v in enumerate(remaining)]
        total=sum(weights)
        p=0
        for j,w in enumerate(weights):
            if not w:continue
            position[i]=(j,h-1)
            next_pool=list(remaining)
            if not replace:next_pool[j]-=1
            p+=w*best(tuple(position),tuple(after),tuple(next_pool))
        return p/total
    @lru_cache(None)
    def best(state,tray,remaining):
        return max((play(i,state,tray,remaining) for i in actions(state)),default=Fraction(0))
    start=tuple((t[3],max(0,t[4])) for t in tiles)
    return {i:play(i,start,tuple(hand),tuple(pool)) for i in actions(start)}


def main():
    assert sys.platform=='win32' and __debug__
    model=Chance()
    seed=762231
    rng=Random(seed)
    tests=Counter()
    for trial in range(1100):
        k=rng.randrange(3,8)
        hand=[0]*k
        for j in range(rng.choice([2,3,3,4,4,5,5,6])):
            hand[rng.choice([t for t in range(k) if hand[t]<2])]+=1
        tiles=[]
        for h in range(rng.randint(1,2)):
            tiles.append((100+12*h,0,1000,rng.randrange(k),rng.randint(1,3),1))
        for j in range(rng.randint(1,6)):
            x,y=rng.randrange(5)*4,rng.randrange(2)*8
            lit=not any(max(abs(x-u),abs(y-v))<8 for u,v,*_ in tiles)
            tiles.append((x,y,900-j,rng.randrange(k),0,int(lit)))
        pool=[rng.randrange(4) for _ in range(k)]
        same=rng.choice([Fraction(1),Fraction(1,2),Fraction(2)])
        replacement=rng.choice([True,False])
        flag,values,n=model.raw(tiles,hand,pool,replacement,float(same))
        assert flag!='invalid'
        known=direct([(*r[:4],0,r[-1]) for r in tiles],hand,pool,True,same)
        assert (flag=='known')==(max(known.values())==1)
        tests[flag]+=1
        if flag=='known':continue
        exact=direct(tiles,hand,pool,replacement,same)
        assert set(exact)==set(values)
        for j,q in exact.items():
            assert abs(float(q)-values[j])<1e-11,(trial,j,q,values[j])
            tests['actions']+=1
        heads=[v for j,v in values.items() if tiles[j][4]>0]
        assert max(heads)+1e-11>=max(values.values())
        if 0<max(heads)<.999999:tests['fractional']+=1
        j=rng.choice(list(values))
        _,partial,_=model.raw(tiles,hand,pool,replacement,float(same),j)
        assert partial[j]==values[j]
        for h in partial:assert partial[h]==values[h]
    assert tests['blind']>100 and tests['fractional']>20
    print(tests)
    save('chance_check',dict(tests=tests,seed=seed,build=model.build,
                             inputs={f:digest(HERE/f) for f in ['risk.py','chance_check.py']}))


if __name__=='__main__':
    main()
