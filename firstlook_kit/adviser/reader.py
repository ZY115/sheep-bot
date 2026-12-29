"""Purely advisory. No simulator, solver process, input device, GPU, or game client."""
from array import array
from ctypes import CDLL, POINTER, c_float, c_int, c_uint8
from hashlib import sha256
from pathlib import Path
import sys
from typing import NamedTuple

from ..returns import return_api

HASH="21f652f359bb7480ad30836cd6cb29fc018b61b4b5c16617f235935b11b08abb"
MODEL=Path(__file__).resolve().with_name("context.f32")
PARAMETERS=35160
LIMIT=return_api.LIMIT


class Hint(NamedTuple):
    pick:int
    once:bool
    same_face:int
    release:int
    peak:int


class Three(return_api.Index):
    def __init__(self,lib,fallback):
        self.lib=lib
        self.fallback=fallback
        fn=lib.closure_table
        ptr=POINTER(c_int)
        fn.argtypes=[c_int,c_int,c_int,ptr,ptr,POINTER(c_uint8),ptr]
        fn.restype=c_int
        self.proc=lambda *args:fn(3,*args)
        self.output=(c_uint8*(LIMIT*return_api.STRIDE))()
        self.details=(c_int*3)()

    def query(self,rows,bar,ids):
        ans=super().query(rows,bar,ids)
        return self.fallback.query(rows,bar,ids) if ans is None else ans


def _face(s,i):
    return s.tiles[i].kind if i>=0 else -1-i


def _points(s):
    roots=[i for i,t in enumerate(s.tiles) if t.lit and t.x<1000]
    if not 0<len(roots)<=LIMIT:return
    grid=[(s.tiles[i].x,s.tiles[i].y,0,max(0,s.tiles[i].pile)) for i in roots]
    grid.extend((t.x,t.y,1,0) for t in s.tiles if not t.lit and t.x<1000)
    grid.extend((x-2,y-2,2,0) for x,y in s.fog)
    grid.extend((x,y,3,0) for x,y,_,_ in s.past if x<1000)
    if len(grid)>2048 or any(abs(x)>4096 or abs(y)>4096 or not 0<=p<=64 for x,y,_,p in grid):return
    return roots,array("i",(n for row in grid for n in row))


class Reader:
    """One instance per thread. Use only after the host has selected an ordinary tap.

    The host retains complete control over legality and any resource or safety decision.
    A changed suggestion always requests a new observation before another tap.
    """
    MODES=("Height","Unique","Three","Late","Flexible")

    def __init__(self,library,mode="Flexible"):
        if not __debug__ or sys.byteorder!="little" or array("i").itemsize!=4:
            raise RuntimeError("requires normal Python with little-endian 32-bit C integers")
        if mode not in self.MODES:raise ValueError(mode)
        weights=MODEL.read_bytes()
        if len(weights)!=PARAMETERS*4 or sha256(weights).hexdigest()!=HASH:
            raise ValueError("invalid numeric parameters")
        self.w=(c_float*PARAMETERS).from_buffer_copy(weights)
        self.mode=mode
        path=Path(library).resolve(strict=True)
        self.lib=CDLL(str(path))
        enc=self.encode=self.lib.observe_depth
        enc.argtypes=[c_int,c_int,POINTER(c_int),POINTER(c_uint8)]
        enc.restype=c_int
        fn=self.infer=self.lib.context_score
        fn.argtypes=[c_int,POINTER(c_uint8),c_int,POINTER(c_float),POINTER(c_float)]
        fn.restype=c_int
        self.buf=(c_uint8*(LIMIT*96))()
        self.out=(c_float*(LIMIT*8))()
        pair=return_api.Index(path)
        self.table=pair if mode in ("Height","Unique") else Three(self.lib,pair)

    def scores(self,s):
        packet=_points(s)
        if not packet:return {}
        ids,grid=packet
        arr=(c_int*len(grid)).from_buffer(grid)
        if self.encode(len(grid)//4,len(ids),arr,self.buf)!=96:return {}
        if self.infer(len(ids),self.buf,PARAMETERS,self.w,self.out):return {}
        result={}
        for j,i in enumerate(ids):
            h,r,o,u=(max(0.,x) for x in self.out[j*8:j*8+4])
            result[i]=u+r if self.mode=="Unique" else h+1.5*r+.5*o
        return result

    def advise(self,s,a,pick):
        """Use only public state s, the root options a and a verified original tap."""
        base=Hint(pick,False,pick,0,-1)
        b=len(s.bar)
        flexible=self.mode=="Flexible"
        if not 0<=b<=6 or (b>=5 and self.mode not in ("Late","Flexible")):return base
        if s.held>=0 or not a.options or a.options[0].route_moves>=0:return base
        if pick is None or pick>=len(s.tiles) or pick < -len(s.out):return base
        if pick>=0 and not s.tiles[pick].lit or pick<0 and not s.out[-1-pick]:return base
        k=_face(s,pick)
        if k<0 or k>=len(s.out):return base
        rank={o.tile:j for j,o in enumerate(a.options)}
        scores=None
        old=pick
        if b<=3 and all(c>=0 for c in s.bar):
            same=[i for i,t in enumerate(s.tiles) if t.lit and t.kind==k]
            if s.out[k]:same.append(-1-k)
            if len(same)>1:
                scores=self.scores(s)
                best=max(same,key=lambda i:(scores.get(i,0.),i==pick,-rank.get(i,1000+i)))
                if scores.get(best,0.)-scores.get(pick,0.)>2:
                    old=best
                    base=Hint(old,True,old,0,-1)
        table=self.table.read(s)
        if not table or not table.peaks:return base
        saved=table.peaks.get(old,{})
        if b>=5 and not saved:return base
        if saved:
            key=min(saved,key=lambda j:(-j.bit_count(),saved[j],j))
            release=key.bit_count()
            peak=saved[key]
            cap=min(max(peak,4),max(b+1,4))
        else:
            release=0
            peak=cap=4
        if b>=5:cap=6
        direct=b>=5 and s.bar.count(k)==2
        candidates={}
        for i,routes in table.peaks.items():
            if i==old or direct and s.bar.count(_face(s,i))!=2:continue
            for mask,p in routes.items():
                if p>cap or mask.bit_count()<release-int(flexible):continue
                price=(-p,mask.bit_count(),-mask)
                if i not in candidates or candidates[i]<price:candidates[i]=price
        if not candidates:return base
        if scores is None:scores=self.scores(s)
        if not scores:return base
        def value(i):
            score=scores.get(i,0.)
            if not flexible:return score
            if i==old:return score+(1.25*release-.75*peak)
            negp,count,_=candidates[i]
            return score+(1.25*count+.75*negp)
        chosen=max(candidates,key=lambda i:(value(i),-rank.get(i,1000+i)))
        if value(chosen)<=value(old)+(1. if flexible else 2.):return base
        negp,count,_=candidates[chosen]
        return Hint(chosen,True,old,count,-negp)
