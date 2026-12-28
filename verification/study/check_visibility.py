"""Independent permutation checks for the public layer ordering."""
from itertools import permutations
import random
import sys
from visibility import minimum,fixed


def exact(rows,bright,area,weight):
    def points(r):
        x,y=r[:2]
        return {(x+i,y+j) for i in range(8) for j in range(8)}
    masks=[points(r) for r in rows]
    lights=set().union(*(points(r) for r in bright))
    choices=0
    best=None
    for perm in permutations(range(len(rows))):
        choices+=1
        prior=set()
        penalty=0
        for i in perm:
            hidden=masks[i]&lights
            for j in prior:
                shared=masks[i]&masks[j]
                hidden=hidden|shared
                if shared and rows[i][2]>rows[j][2]:
                    penalty+=min(8,rows[i][2]-rows[j][2]) if weight else 1
            if not hidden or 64-len(hidden)<(area if rows[i][3]>=0 else min(area,1)):
                break
            prior.add(i)
        else:
            option=(penalty,perm)
            if best is None or option<best:best=option
    return best,choices


def run(count):
    rng=random.Random(56831923)
    perms=possible=changed=0
    for g in range(count):
        n=2+g%5
        positions=rng.sample([(x*4,y*4) for x in range(4) for y in range(4)],n+2)
        bright=[(x,y,1000,j,0,1) for j,(x,y) in enumerate(positions[n:])]
        if abs(bright[0][0]-bright[1][0])<8 and abs(bright[0][1]-bright[1][1])<8:bright.pop()
        dim=[(x,y,900-rng.randrange(7),rng.randrange(-1,5),0,0) for x,y in positions[:n]]
        dim.sort(key=lambda t:(-t[2],t[1],t[0]))
        area=rng.choice([0,1,8,16,26]);weighted=bool(rng.randrange(2))
        expected,tries=exact(dim,bright,area,weighted)
        actual=minimum(dim,bright,area,weighted)
        assert actual==expected,(dim,bright,area,expected,actual)
        perms+=tries;possible+=actual is not None
        obs=bright+dim
        altered=fixed(obs,area,weighted)
        assert len(obs)==len(altered)
        assert all(q[:2]==r[:2] and q[3:]==r[3:] for q,r in zip(obs,altered))
        assert altered[:len(bright)]==bright
        assert fixed(altered,area,weighted)==altered
        changed+=obs!=altered
    print('layouts',count,'permutations',perms,'complete solutions',possible,'changed',changed)


if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 500)
