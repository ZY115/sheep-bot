"""Two fully solvable twelve-tile instances with identical visible histories.

No computer vision, stochastic search, simulator or player is needed.
The observation is the full set of exposed unit squares per named piece.
The unused height order between covered contacts is deliberately private.
"""
from collections import Counter
from functools import cache
from itertools import product
import json


def example(left):
    # Every position, including the face-down tail, has a permanent ID.
    # In the decision step only 5 and 6 are legally clickable.
    pieces=[(8,4,10-i,k)for i,k in enumerate('AABBC')]
    pieces.extend([(4,8,4,'C'),(12,8,4,'D'),
                   (0,8,2+left,'A'),(4,12,3-left,'D'),
                   (12,12,2+left,'D'),(16,8,3-left,'B'),(0,8,1,'C')])
    return pieces


def cells(x,y):
    return frozenset((x+i,y+j)for i,j in product(range(8),repeat=2))


def visible(deck,used):
    faces=[cells(x,y)for x,y,z,t in deck]
    result=[]
    for i,(x,y,z,t) in enumerate(deck):
        if i in used:continue
        above=set()
        for j,(_,_,h,_)in enumerate(deck):
            if i==j or j in used:continue
            if z==h:assert faces[i].isdisjoint(faces[j])
            if z<h:above.update(faces[j])
        open_part=faces[i]-above
        if open_part:result.append((i,x,y,t,open_part))
    return tuple(result)


def legal(deck,used):
    return [i for i,x,y,t,part in visible(deck,used) if len(part)==64]


def append(hand,t):
    if hand.count(t)==2:return tuple(x for x in hand if x!=t)
    return (*hand,t)


def enumerate_all(deck):
    @cache
    def walk(used,hand):
        if len(hand)>6:return 0,()
        if len(used)==len(deck):
            assert not hand
            return 1,()
        answer=0
        first=None
        for i in legal(deck,used):
            n,suffix=walk(used|{i},append(hand,deck[i][-1]))
            if n and first is None:first=(i,*suffix)
            answer+=n
        return answer,first or ()

    start=frozenset(range(5))
    hand=tuple('AABBC')
    counts={i:walk(start|{i},append(hand,deck[i][-1]))[0]for i in legal(deck,start)}
    value,path=walk(frozenset(),())
    assert sum(counts.values())==value>0
    # Verify one complete winning trace again using direct interval overlap
    # and modulo-three counts, independently of the surface calculation.
    left=set(range(len(deck)))
    bar=Counter()
    for i in path:
        assert i in left
        x,y,z,t=deck[i]
        for j in left:
            u,v,h,_=deck[j]
            assert h<=z or abs(x-u)>=8 or abs(y-v)>=8
        left.remove(i)
        bar[t]=(bar[t]+1)%3
        assert sum(bar.values())<=6
    assert not left and not any(bar.values())
    return dict(winning_sequences=value,sixth=counts,witness=path)


def verify():
    a,b=example(True),example(False)
    assert Counter(t for x,y,z,t in a)==Counter('AAABBBCCCDDD')
    assert [(x,y,t) for x,y,z,t in a]==[(x,y,t) for x,y,z,t in b]
    for i in range(6):
        prefix=frozenset(range(i))
        assert visible(a,prefix)==visible(b,prefix)
        assert legal(a,prefix)==([i] if i<5 else [5,6])
    row=[enumerate_all(x)for x in (a,b)]
    assert [{j for j,n in r['sixth'].items()if n}for r in row]==[{5},{6}]
    return dict(cards=12,forced=5,same_views=6,decks=row)


if __name__=='__main__':print(json.dumps(verify(),indent=2))
