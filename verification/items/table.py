"""A physical judge. Only observe() is passed to the policy."""
from collections import Counter
import random
from solver import Situation, Tile
from verification.study.visibility import mask


class Board:
    def __init__(self, cards, salt):
        self.cards = cards
        self.n = len(cards)
        self.colors = [k for x,y,z,k in cards]
        self.labels = {}
        self.salt = salt
        self.live = (1 << self.n) - 1
        self.above = [[] for _ in cards]
        self.below = [[] for _ in cards]
        self.edges = [0] * self.n
        for i,(x,y,z,_) in enumerate(cards):
            for j,(a,b,h,_) in enumerate(cards):
                if h <= z or abs(x-a)>=8 or abs(y-b)>=8:
                    continue
                self.above[i].append((j,mask(x,y,a,b)))
                self.below[j].append(i)
                self.edges[i] |= 1 << j
        # Build pile runs only after all reverse edges are available.
        self.thickness = []
        for i,(x,y,z,_) in enumerate(cards):
            under = {(a,b) for j in self.below[i] for a,b,_,_ in [cards[j]]}
            runs = []
            for dx,dy in ((0,1),(0,-1),(1,0),(-1,0)):
                length = 0
                while (x+(length+1)*dx,y+(length+1)*dy) in under:
                    length += 1
                runs.append(length)
            self.thickness.append(max(runs))
        self.active, self.partial = set(), set()
        self.known = set()
        for i in range(self.n):
            self.refresh(i)
        self.tray, self.past, self.aside = [], [], [[],[],[]]
        self.cleared = Counter()
        self.last = self.held = None
        self.used, self.path = [], []
        self.steps = 0
        self.foggy = False
        self.mind = []

    def refresh(self, i):
        self.active.discard(i)
        self.partial.discard(i)
        if not self.live >> i & 1:
            return
        if not self.edges[i] & self.live:
            self.active.add(i)
            self.known.add(i)
            return
        covered = 0
        for j,area in self.above[i]:
            if self.live >> j & 1:
                covered |= area
        if covered.bit_count() <= 38:
            self.known.add(i)
        if i in self.known:
            self.partial.add(i)

    def kind(self, i):
        return self.labels.setdefault(self.colors[i],len(self.labels))

    def observe(self):
        key = lambda i: (self.cards[i][1], self.cards[i][0], i)
        indices = sorted(self.active,key=key)
        tiles = [Tile(*self.cards[i][:2],1000,self.kind(i),self.thickness[i]) for i in indices]
        spare, piles = Counter(), []
        for slot, stack in enumerate(self.aside):
            if len(stack)==1:
                spare[self.kind(stack[-1])] += 1
            elif stack:
                x = 1000+16*slot
                tiles.append(Tile(x,0,2000,self.kind(stack[-1]),-1))
                indices.append(stack[-1])
                piles += [Tile(x,0,1999-d,self.kind(i),-1,False) for d,i in enumerate(reversed(stack[:-1]))]
        tiles.extend(piles)
        depth = {}
        for i in sorted(self.partial,key=lambda i:-self.cards[i][2]):
            depth[i] = 1+max((depth[j] for j,_ in self.above[i] if j in depth),default=-1)
        for i in sorted(self.partial,key=key):
            tiles.append(Tile(*self.cards[i][:2],900-depth[i],self.kind(i),lit=False))
        kinds = max(15,len(self.labels))
        past = [q for i,q in self.past]
        held = indices.index(self.held) if self.held is not None else -1
        last = len(past)-1 if self.last is not None else -1
        assert last<0 or self.past[last][0] == self.last
        s = Situation(tiles, [self.kind(i) for i in self.tray], kinds,
                      [self.cleared[k] for k in range(kinds)], [spare[k] for k in range(kinds)],
                      hidden=-1, past=past, mixed=self.foggy, last=last,
                      last_kind=self.kind(self.last) if last>=0 else -1, held=held, mind=list(self.mind))
        return s, indices

    def resolve(self, a, indices):
        if a >= 0:
            return indices[a]
        return next(st[-1] for st in self.aside if len(st)==1 and self.kind(st[-1]) == -1-a)

    def take(self, i, seventh=False):
        assert i is not None
        if self.live >> i & 1:
            assert self.edges[i] & self.live == 0
            self.live ^= 1 << i
            x,y=self.cards[i][:2]
            level=min((q[2] for _,q in self.past if abs(q[0]-x)<8 and abs(q[1]-y)<8),default=3000)-1
            self.past.append((i,(x,y,level,self.kind(i))))
            self.last = i
            self.refresh(i)
            for j in self.below[i]:
                self.refresh(j)
        else:
            assert not seventh
            stack = next(st for st in self.aside if st and st[-1]==i)
            stack.pop()
            self.last = None
        self.held = None
        same = [j for j,v in enumerate(self.tray) if self.colors[i]==self.colors[v]]
        if len(same)==2:
            self.tray = [v for v in self.tray if self.colors[i]!=self.colors[v]]
            self.cleared[self.kind(i)] += 3
            self.last = None
        else:
            self.tray.insert(same[-1]+1 if same else len(self.tray),i)
        assert len(self.tray)==7 if seventh else len(self.tray)<7
        self.steps += int(not seventh)
        self.path.append(i)

    def item(self, name):
        assert name not in self.used
        if name == "撤回":
            i = self.last
            assert i is not None and self.past[-1][0]==i
            self.past.pop()
            self.tray.remove(i)
            self.live |= 1<<i
            self.held = i
            self.refresh(i)
            for j in self.below[i]:
                self.refresh(j)
        elif name in ("移出","复活"):
            assert len(self.tray) == (7 if name=="复活" else 6)
            for stack,i in zip(self.aside,self.tray[:3]):
                stack.append(i)
            self.tray = self.tray[3:]
            self.held = None
        else:
            assert name=="洗牌"
            ids = [i for i in range(self.n) if self.live >> i & 1]
            colors = [self.colors[i] for i in ids]
            random.Random(self.salt).shuffle(colors)
            self.known.clear()
            for i,t in zip(ids,colors):
                self.colors[i] = t
                self.refresh(i)
            self.foggy = True
            self.held = None
        if name!="洗牌":  # World.shuffled preserves the last physical pick.
            self.last = None
        self.used.append(name)
        self.path.append(name)
        self.mind = []

    def remaining(self):
        return self.live.bit_count()+sum(map(len,self.aside))+len(self.tray)

    def check(self):
        physical = [i for i in range(self.n) if self.live >> i & 1]+self.tray+sum(self.aside,[])
        assert len(physical)==len(set(physical))==self.remaining()
        assert len(physical)+sum(self.cleared.values())==self.n
        assert not any(v%3 for v in Counter(self.colors[i] for i in physical).values())
        assert not any(v>2 for v in Counter(self.colors[i] for i in self.tray).values())
        assert self.steps + int("复活" in self.used) - int("撤回" in self.used) == self.n-self.live.bit_count()+3*sum(x in self.used for x in ("移出","复活"))-sum(map(len,self.aside))
