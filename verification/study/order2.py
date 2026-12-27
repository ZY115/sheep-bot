"""Which dim-tile overlaps are impossible to orient from face area alone?

The input is one recognized frame. Only diagnostic routines in layer_log
and order_report have access to any simulator labels. We use an 8x8
square face, with no assumption about thickness or round-corner pixels.
"""
from dataclasses import dataclass
from visibility import overlap,mask,indices


@dataclass(frozen=True)
class Contact:
    upper:int
    lower:int
    covered:str
    forced:bool
    delta:int
    shadows:int
    supports:int
    visible:int

    @property
    def ambiguous(self):
        return self.covered!='exposed' and not self.forced

    @property
    def risk(self):
        if not self.ambiguous:return 0
        if self.delta==1:return 3
        return 2 if self.delta==2 else 1


def analyze(frame):
    """For i above j, a reversed edge must not close a directed cycle.
    If their intersection is covered by pieces above *both*, swapping
    this relation does not alter the owner of any surface point.
    """
    n=len(frame)
    order=sorted(range(n),key=lambda i:-frame[i][2])
    above=[0]*n
    below=[0]*n
    ancestry=[0]*n
    hidden=[0]*n
    lit=[0]*n
    for at,i in enumerate(order):
        x,y,z,k,p,b=frame[i]
        for j in order[:at]:
            u,v,h,t,q,r=frame[j]
            if z==h or not overlap(x,y,u,v):continue
            above[i]|=1<<j
            below[j]|=1<<i
            ancestry[i]|=ancestry[j]|(1<<j)
            piece=mask(x,y,u,v)
            hidden[i]|=piece
            if r:lit[i]|=piece
    for i in order:
        x,y,z,k,p,b=frame[i]
        if b:continue
        for j in indices(below[i]):
            u,v,h,t,q,r=frame[j]
            if r:continue
            area=mask(x,y,u,v)
            status=('bright' if not area&~lit[i] else
                    'dim' if not area&~hidden[i] else 'exposed')
            forced=bool(below[i]&ancestry[j])
            yield Contact(i,j,status,forced,z-h,
                          above[i].bit_count()-above[j].bit_count()+1,
                          below[i].bit_count()-below[j].bit_count()-1,
                          hidden[j].bit_count()-hidden[i].bit_count())


def reverse(frame,upper,lower):
    """Return one topological order with a single contact flipped.

    Realizing a normal form cannot change unrelated order comparisons
    between overlapping pieces. The only candidate for reversal is the
    requested dim contact. Refuse non-strict input for this constructor.
    """
    n=len(frame)
    if frame[upper][5] or frame[lower][5] or frame[upper][2]<=frame[lower][2]:
        raise ValueError('expected an ordered pair of dim tiles')
    if not overlap(*frame[upper][:2],*frame[lower][:2]):
        raise ValueError('no contact')
    above=[0]*n
    for i,a in enumerate(frame):
        for j,b in enumerate(frame):
            if i==j or not overlap(*a[:2],*b[:2]):continue
            if a[2]==b[2]:raise ValueError('non-strict input')
            if b[2]>a[2]:above[i]|=1<<j
    above[lower]^=1<<upper
    above[upper]|=1<<lower
    out=list(frame)
    remaining=(1<<n)-1
    top=min((f[2]for f in frame if f[5]),default=1000)-1
    while remaining:
        take=[i for i in indices(remaining) if not above[i]&remaining]
        if not take:raise ValueError('cycle')
        for i in take:
            if not frame[i][5]:
                x,y,_,k,p,b=frame[i]
                out[i]=(x,y,top,k,p,b)
            remaining^=1<<i
        top-=1
    return out
