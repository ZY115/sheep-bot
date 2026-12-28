"""A tiny, fully enumerated example. No simulator, game session or device."""
from itertools import permutations
from collections import Counter
from functools import cache

# x, y, public face kind. Numbers in each row refer to positions.
TABLE=((4,0,2),(0,0,0),(4,4,0),(-3,0,3),(12,-4,2),(10,-3,0))
HAND=(2,0,3,2,4,1)
POSITIONS=range(len(TABLE))
CELLS=tuple(frozenset((x+i,y+j)for i in range(8)for j in range(8))for x,y,_ in TABLE)


def graph(order):
    return tuple(frozenset(j for j in order[:order.index(i)] if CELLS[i]&CELLS[j])for i in POSITIONS)


def exposed(g,used):
    return tuple((CELLS[i].difference(*(CELLS[j]for j in g[i]-used))
                  if i not in used else frozenset()) for i in POSITIONS)


def calculate(source,lead=()):
    signature=exposed(graph(tuple(POSITIONS)),set())
    worlds=tuple(set(g for g in map(graph,permutations(POSITIONS)) if exposed(g,set())==signature))
    assert len(worlds)==6

    @cache
    def best(used,choices):
        counts=Counter(HAND)
        counts.update(TABLE[k][2]for k in used)
        size=sum(c%3 for c in counts.values())
        if size>6:return -1
        groups={}
        for g in choices:
            face=exposed(g,used)
            free=tuple(i for i in POSITIONS if face[i]==CELLS[i])
            observation={'light':free,'surface':face,'full':g}[source]
            groups.setdefault((free,observation),[]).append(g)
        scores=[]
        cleared=(len(HAND)+len(used)-size)//3
        for (free,_),possible in groups.items():
            options=[best(used|{i},tuple(possible))for i in free]
            scores.append(max([cleared]+options))
        return min(scores)
    return best(frozenset(lead),worlds)


if __name__=='__main__':
    for prefix,expected in [((),[1,2,2]),((0,),[1,2,2]),((4,),[1,1,1])]:
        totals=[calculate(x,prefix)for x in ('light','surface','full')]
        assert totals==expected
        print('first',prefix,'light, surface, individual',totals)
