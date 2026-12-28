"""Exact value of information in toy stacks with seven slots, no items.

One row is one complete finite prior, not a resampled estimate. For a
decision, only the selected public observations can cross into the solver.
All scores and Bellman gaps use integers until printing a rate.
"""
import argparse
from collections import Counter,defaultdict
from functools import cache
import hashlib
import json
import math
from pathlib import Path

# Tray, top (left to right), and lengths including the known tops.
# Each kind occurs exactly three times including the initial tray.
SPECS={
 'square':('','ABCD','3333'),
 'wings':('','ABCD','5511'),
 'pair':('','AABC','4323'),
 'double':('','AABB','5421'),
 'fork':('AABBC','CDE','433'),
 'four':('ABCE','BCDE','4322'),
 'three':('ABC','ABDE','5223'),
 'short':('ABCD','ABCD','2222'),
 'tower':('','AB','75'),
 'triple':('','ABC','444'),
}


def codes(s):
    return tuple(ord(ch)-65 for ch in s)


def words(counts):
    if not sum(counts):
        yield ()
        return
    for k,n in enumerate(counts):
        if n>0:
            for w in words(counts[:k]+(n-1,)+counts[k+1:]):
                yield (k,)+w


def mult(counts):
    return math.factorial(sum(counts))//math.prod(math.factorial(n)for n in counts)


def bump(seq,k):
    return seq[:k]+(seq[k]+1,)+seq[k+1:]


def board(name):
    initial,labels,sizes=SPECS[name]
    top=codes(labels)
    past=codes(initial)
    sizes=tuple(map(int,sizes))
    k=(sum(sizes)+len(past))//3
    assert (sum(sizes)+len(past))==3*k and len(top)==len(sizes)
    assert max(top+past)<k and len(past)<7
    counts=tuple(3-top.count(i)-past.count(i)for i in range(k))
    assert min(counts)>=0 and sum(counts)==sum(sizes)-len(sizes)
    return past,top,sizes,k,counts


def deals(top,sizes,counts):
    for word in words(counts):
        split=iter(word)
        yield tuple((face,)+tuple(next(split)for _ in range(n-1))for face,n in zip(top,sizes))


def legal(counts,t):
    return counts[t]==2 or sum(n%3 for n in counts)<6


def uniform(name):
    """Independent recursion, draws without replacement, no world lists."""
    past,top,sizes,k,hidden=board(name)
    @cache
    def go(front,length,counts):
        remaining=tuple(counts[i]+front.count(i)for i in range(k))
        if sum(v!=0 for v in remaining)<=3:return mult(counts)
        slots=sum((-r)%3 for r in remaining)
        assert slots<=6
        best=0
        for j,t in enumerate(front):
            if t<0 or (slots==6 and remaining[t]!=1):continue
            nxt=length[:j]+(length[j]-1,)+length[j+1:]
            def change(r):
                return front[:j]+(r,)+front[j+1:]
            if nxt[j]==0:
                score=go(change(-1),nxt,counts)
            else:
                score=0
                for i,n in enumerate(counts):
                    if n:
                        tail=counts[:i]+(n-1,)+counts[i+1:]
                        score+=go(change(i),nxt,tail)
            best=max(best,score)
        return best
    result=go(top,sizes,hidden)
    size=go.cache_info().currsize
    go.cache_clear()
    return result,size


def fully_known(world,past):
    """Independent direct stack DFS, without any hidden partition logic."""
    k=(sum(map(len,world))+len(past))//3
    @cache
    def win(pos):
        if sum(pos)+len(past)==3*k:return True
        picked=past+sum((stack[:i]for stack,i in zip(world,pos)),())
        tray=tuple(picked.count(t)%3 for t in range(k))
        assert sum(tray)<7
        for j,i in enumerate(pos):
            if i<len(world[j]) and (sum(tray)<6 or tray[world[j][i]]==2):
                if win(bump(pos,j)):return True
        return False
    result=win((0,)*len(world))
    win.cache_clear()
    return result


class TooLarge(Exception):
    pass


class Beliefs:
    def __init__(self,name,limit=600000):
        self.name=name
        self.limit=limit
        self.past,top,self.length,self.k,counts=board(name)
        self.decks=tuple(deals(top,self.length,counts))
        assert len(set(self.decks))==len(self.decks)==mult(counts)
        self.all=(1<<len(self.decks))-1
        self.start=(0,)*len(top)
        self.match=[[defaultdict(int)for _ in range(n)]for n in self.length]
        self.weights=defaultdict(int)
        for i,w in enumerate(self.decks):
            repeats=0
            for j,col in enumerate(w):
                for index,label in enumerate(col):
                    self.match[j][index][label]|=1<<i
                    repeats+=int(index>0 and label==col[index-1])
            self.weights[1<<repeats]|=1<<i
        self.initial=tuple(self.past.count(t)for t in range(self.k))
        self.states=0
        self.opt=cache(self.value)
        self.mass=cache(self.measure)

    def measure(self,mask):
        # Same worlds, two explicit priors. Only the judge has these weights.
        return (mask.bit_count(),sum(factor*(mask&part).bit_count() for factor,part in self.weights.items()))

    def choices(self,pos,mask,picked):
        assert mask>0
        for j,(a,n)in enumerate(zip(pos,self.length)):
            if a==n:continue
            matches=self.match[j][a]
            face=next(t for t,subset in matches.items() if mask&subset)
            assert mask&~matches[face]==0
            if not legal(picked,face):continue
            places=bump(pos,j)
            counts=bump(picked,face)
            if a+1==n:
                arms=(mask,)
            else:
                arms=tuple(mask&seen for seen in self.match[j][a+1].values()if mask&seen)
                assert sum(u.bit_count()for u in arms)==mask.bit_count()
            yield j,places,counts,arms

    def q(self,places,counts,arms):
        values=[self.opt(places,u,counts)for u in arms]
        return tuple(map(sum,zip(*values)))

    def value(self,pos,mask,picked):
        self.states+=1
        if self.states>self.limit:raise TooLarge(self.name)
        assert max(picked)<=3 and sum(c%3 for c in picked)<7
        # With <=3 unfinished kinds even taking an arbitrary top is safe:
        # each kind has residue at most two after immediate closure.
        if sum(n<3 for n in picked)<=3:return self.mass(mask)
        plain=local=0
        for _,p,c,arms in self.choices(pos,mask,picked):
            v,w=self.q(p,c,arms)
            plain=max(plain,v)
            local=max(local,w)
        return plain,local

    def inspect(self):
        values=self.opt(self.start,self.all,self.initial)
        aware=0
        for i,w in enumerate(self.decks):
            if fully_known(w,self.past):aware|=1<<i
        upper=self.mass(aware)
        independent,checked=uniform(self.name)
        assert values[0]==independent,(values,independent)
        total=self.mass(self.all)
        assert all(0<=a<=b<=c for a,b,c in zip(values,upper,total))
        options={}
        for j,p,c,arms in self.choices(self.start,self.all,self.initial):
            options[str(j)]=self.q(p,c,arms)
        assert tuple(map(max,zip(*options.values())))==values
        self.solvable=aware
        return dict(support=len(self.decks),masses=total,clairvoyant=upper,optimal=values,
                    opening=options,belief_states=self.states,uniform_states=checked)

    def free(self):
        self.opt.cache_clear()
        self.mass.cache_clear()


def solve(name,limit):
    group=Beliefs(name,limit)
    try:
        result=group.inspect()
        print(name,result,flush=True)
        return result
    except TooLarge:
        print(name,'unknown',limit,flush=True)
        return dict(unknown=True,limit=limit)
    finally:group.free()


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    cli=argparse.ArgumentParser()
    cli.add_argument('cases',nargs='*')
    cli.add_argument('--limit',type=int,default=600000)
    a=cli.parse_args()
    for n in a.cases or SPECS:solve(n,a.limit)
