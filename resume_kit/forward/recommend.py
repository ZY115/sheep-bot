"""Public first-tap evaluation. No controller, deck, training library or game access."""
from array import array
from ctypes import POINTER,c_int,c_ubyte
from typing import NamedTuple
from ..adviser import reader as closed

LIMIT=closed.LIMIT
WIDTH=21


class Advice(NamedTuple):
    pick:int
    once:bool
    same_face:int
    release:int
    peak:int
    retained:int
    six:bool


class Index:
    def __init__(self,library):
        fn=self.fn=library.bridge_table
        p=POINTER(c_int)
        fn.argtypes=[c_int,c_int,c_int,p,p,POINTER(c_ubyte),p]
        fn.restype=c_int
        self.raw=(c_ubyte*(WIDTH*LIMIT))()
        self.info=(c_int*3)()

    def read(self,s):
        packed=closed.return_api.public(s)
        if not packed:return
        rows,ids=packed
        n=len(rows)
        values=array("i",(v for row in rows for v in row))
        grid=(c_int*len(values)).from_buffer(values)
        hand=(c_int*6)(*s.bar)
        status=self.fn(2,n,len(s.bar),hand,grid,self.raw,self.info)
        if status==1:return
        if status:raise ValueError("invalid projected position")
        raw=bytes(memoryview(self.raw)[:n*WIDTH])
        plain=bytes([255])*WIDTH
        result={}
        for j,i in enumerate(ids):
            if not rows[j][1]:continue
            v=raw[j*WIDTH:(j+1)*WIDTH]
            if v==plain:continue
            by={divmod(k,7):t for k,t in enumerate(v) if t!=255}
            if result.setdefault(i,by)!=by:raise ValueError("inconsistent reserve action")
        return result


def creates_six(s,i):
    if len(s.bar)!=5 or len(set(s.bar))!=5 or min(s.bar)<0:return False
    if i is None or not -len(s.out)<=i<len(s.tiles):return False
    k=closed._face(s,i)
    return k>=0 and k not in s.bar


class Reader(closed.Reader):
    """The caller retains responsibility for validating and executing a single action."""
    def __init__(self,library,strategy="Fast"):
        if strategy not in ("Trade","Fast","EachCombo"):raise ValueError(strategy)
        super().__init__(library,"Flexible")
        self.strategy=strategy
        self.open=Index(self.lib)

    def advise(self,s,a,pick):
        n=len(s.bar)
        single=self.strategy=="EachCombo"
        def result(i,copied,release=0,peak=-1,retained=0):
            return Advice(i,single or copied!=pick or peak>=0,copied,release,
                          peak,retained,creates_six(s,i))
        base=result(pick,pick)
        if not a.options or a.options[0].route_moves>=0 or s.held>=0 or n>6:return base
        if pick is None or pick>=len(s.tiles) or pick < -len(s.out):return base
        if (pick>=0 and not s.tiles[pick].lit) or (pick<0 and not s.out[-1-pick]):return base
        kind=closed._face(s,pick)
        if not 0<=kind<len(s.out):return base
        if n>=5:
            if self.strategy=="Trade":return base
            v=super().advise(s,a,pick)
            return result(v.pick,v.same_face,v.release,v.peak)
        old=pick
        rank={t.tile:j for j,t in enumerate(a.options)}
        scores=None
        if n<=3 and all(k>=0 for k in s.bar):
            same=[i for i,t in enumerate(s.tiles) if t.lit and t.kind==kind]
            if s.out[kind]:same.append(-1-kind)
            if len(same)>1:
                scores=self.scores(s)
                best=max(same,key=lambda i:(scores.get(i,0.),i==pick,-rank.get(i,1000+i)))
                if scores.get(best,0.)-scores.get(pick,0.)>2.:
                    old=best
                    base=result(best,best)
        table=self.open.read(s)
        if not table:return base
        prefer=[(r,t) for (e,r),t in table.get(old,{}).items() if e==0]
        want,cap=max(prefer,key=lambda a:(a[0],-a[1])) if prefer else (0,4)
        bound=max(2,min(4,n-want+1))
        candidates={}
        for i,plans in table.items():
            if i==old:continue
            for (e,r),t in plans.items():
                if n+e-r>bound or t>5:continue
                key=(1.25*r-.5*t-2*e,-t,r,-e)
                if i not in candidates or key>candidates[i]:candidates[i]=key
        if not candidates:return base
        if scores is None:scores=self.scores(s)
        if not scores:return base
        best=max(candidates,key=lambda i:(scores.get(i,0.)+candidates[i][0],-rank.get(i,1000+i)))
        value,neg_peak,r,neg_debt=candidates[best]
        anchor=scores.get(old,0.)+(1.25*want-.5*cap)
        if scores.get(best,0.)+value-anchor<=int(self.strategy!="Fast"):return base
        return result(best,old,r,-neg_peak,-neg_debt)


def preserve_pair(s,a,hint):
    """Optional one-step preference. A six-singleton flag is not a terminal proof.

    When there is no matching color the host must check resources and its own
    safety rules. This function cannot authorize a tap, item, retry or revival.
    """
    if not hint.six or s.held>=0 or not a.options or a.options[0].route_moves>=0:return hint
    found=[i for i,t in enumerate(s.tiles) if t.lit and t.kind in s.bar]
    found.extend(-1-k for k,v in enumerate(s.out) if v and k in s.bar)
    if not found:return hint
    ranks={t.tile:j for j,t in enumerate(a.options)}
    def score(i):
        k=closed._face(s,i)
        third=s.out[k]+sum(t.lit and t.kind==k for t in s.tiles)>=2
        return (third,-ranks.get(i,1000+i))
    choice=max(found,key=score)
    return Advice(choice,True,hint.same_face,0,-1,0,False)
