"""Public-only next-group probability under an explicit finite-horizon stack model."""
from array import array
from collections import Counter
import ctypes as c
import json
from math import isfinite
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]/'out'/'mechanism'


def digest(p):
    from hashlib import sha256
    return sha256(p.read_bytes()).hexdigest()


def position(s):
    if not 2<=len(s.bar)<=6 or not 0<s.kinds<=24 or s.held>=0:return
    if any(t.kind<0 for t in s.tiles) or any(k<0 or k>=s.kinds for k in s.bar):return
    entries = [(i,(t.x,t.y,t.z,t.kind,t.pile,int(t.lit))) for i,t in enumerate(s.tiles)]
    for j,n in enumerate(s.out):
        for r in range(n):
            entries.append((-1-j,(2000+16*len(entries),0,3000,j,-1,1)))
    if not 1<=len(entries)<=64:return
    entries.sort(key=lambda x:-x[1][2])
    codes = [v for v,t in entries]
    hand = [s.bar.count(k) for k in range(s.kinds)]
    seen = Counter(t[3] for _,t in entries)
    counts = [hand[k]+seen[k]+(s.cleared[k] if k<len(s.cleared) else 0) for k in range(s.kinds)]
    return codes,[t for _,t in entries],hand,counts


def urn(counts,name):
    if name=='uniform':return [1]*len(counts),True,1.
    if name=='residue':return [(-n)%3 for n in counts],False,1.
    if name in ('quota15','quota18','avoid','repeat'):
        lower = 15 if name=='quota15' else 18
        return [max((-n)%3,lower-n) for n in counts],False,{'avoid':0.5,'repeat':2.}.get(name,1.)
    raise ValueError(name)


class Chance:
    def __init__(self,label='chance1'):
        assert label.isalnum()
        path=WORK/(label+'.dll')
        build=json.loads(path.with_suffix('.json').read_bytes())
        assert digest(path)==build['program']
        for name,expected in build['inputs'].items():assert digest(HERE/name)==expected
        self.build=build
        self.dll=c.CDLL(str(path))
        self.ev=self.dll.evaluate_group
        ptr=c.POINTER(c.c_int)
        self.ev.argtypes=[c.c_int,c.c_int,ptr,ptr,ptr,c.c_int,c.c_double,c.c_int,c.POINTER(c.c_double)]
        self.ev.restype=c.c_int

    def raw(self,tiles,hand,pool,replacement=False,repeat=1.,selected=-1):
        assert len(hand)==len(pool) and 1<=len(tiles)<=64
        n,k=len(tiles),len(hand)
        data=array('i',(v for tile in tiles for v in tile))
        assert len(data)==6*n
        inputbuf=(c.c_int*len(data)).from_buffer(data)
        out=(c.c_double*(n+1))()
        a=self.ev(n,k,inputbuf,(c.c_int*k)(*hand),(c.c_int*k)(*pool),int(replacement),repeat,selected,out)
        if a<0:return 'invalid',{},0
        if a:return 'known',{},0
        assert all(isfinite(out[j]) and out[j]<=1+1e-10 for j in range(n))
        return 'blind',{i:out[i] for i in range(n) if out[i]>=0},int(out[n])

    def rates(self,view,regime,selected=None):
        codes,tiles,hand,totals=view
        if selected is not None and selected not in codes:return 'invalid',{},0
        status,values,n=self.raw(tiles,hand,*urn(totals,regime),
                                 selected=codes.index(selected) if selected is not None else -1)
        return status,{codes[i]:v for i,v in values.items()},n
