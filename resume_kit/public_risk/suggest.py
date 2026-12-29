"""A single-step research adviser. Only public observations and small numeric weights."""
from array import array
from ctypes import c_int
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from ..forward import recommend as proposal
from ..hazard import observables as obs, policy_math as rule, public_peak as native

HERE=Path(__file__).resolve().parent


class Suggestion(NamedTuple):
    pick:int
    next_tick:int
    reason:str
    gain:float
    six:bool
    once:bool=True


def _parameters(root,entry,name,dll):
    buf=(root/(name+".f32")).read_bytes()
    if sha256(buf).hexdigest()!=entry["sha256"]:raise ValueError("unexpected numerical weight digest")
    prices=tuple(entry["prices"])
    if not prices or any(not 0.<=t<=1. for t in prices):raise ValueError("bad reservation values")
    model=native.Public(dll,buf,native.COUNT)
    if not all(map(isfinite,model.w)) or min(model.w[native.D:2*native.D])<=0:
        raise ValueError("bad parameters")
    return model,prices


def _candidate(s,pick):
    if type(pick) is not int:raise ValueError("expected an ordinary validated tap")
    if pick<0:
        if pick < -len(s.out) or not s.out[-1-pick]:raise ValueError("unavailable reserve copy")
    elif pick>=len(s.tiles) or not s.tiles[pick].lit or s.held==pick or not 0<=s.tiles[pick].kind<s.kinds:
        raise ValueError("not a known selectable entity")


def _temporary(s,a):
    # The extra copies cannot unlock or cover anything. Geometry still uses s.
    reserves=tuple(-1-k for k,amount in enumerate(s.out)for _ in range(amount))
    virtual=[SimpleNamespace(x=800+32*i,y=0,z=1000,kind=-1-k,pile=0,lit=True)
             for i,k in enumerate(reserves)]
    end=len(s.tiles)
    normal=SimpleNamespace(bar=s.bar,tiles=list(s.tiles)+virtual,out=[0]*s.kinds,kinds=s.kinds,
                           mixed=False,held=s.held,past=s.past,fog=s.fog)
    def projected(v):
        if v.tile>=0:return v
        return SimpleNamespace(tile=end+reserves.index(v.tile),route_moves=v.route_moves,
                               runs=v.runs,win=v.win,value=v.value)
    ranked=SimpleNamespace(options=[projected(v)for v in a.options])
    return normal,ranked,reserves


class _Geometry:
    """Adapter from the public geometric model to the risk descriptor builder."""
    def __init__(self,reader,s):
        self.reader=reader
        self.s=s
        self.net=self.features=self
        self.storage=reader.buf

    def matrix(self,_):
        packet=proposal.closed._points(self.s)
        if not packet:return ()
        ids,grid=packet
        arr=(c_int*len(grid)).from_buffer(grid)
        if self.reader.encode(len(grid)//4,len(ids),arr,self.storage)!=96:return ()
        return ids

    def apply(self,n,buffer):
        reader=self.reader
        if reader.infer(n,buffer,proposal.closed.PARAMETERS,reader.w,reader.out):
            raise ValueError("unable to compute public geometry estimates")
        return reader.out


def _best(model,view,pos,valid):
    out=model.evaluate(view)
    weights=[native.prob(x)for x in out[0][::2]]
    values=[sum(w*native.prob(v)for w,v in zip(weights,row[1::2],strict=True))/model.models for row in out]
    i=max(valid,key=lambda k:(values[k],k==pos,-k))
    return i,values[i]-values[pos],values


class Adviser:
    """Use one instance per thread. A proposed index never authorizes an action."""
    def __init__(self,library,*,geometry_library=None,parameters=None):
        if not __debug__:raise RuntimeError("normal Python with assertions enabled is required")
        dll=Path(library).resolve(strict=True)
        self.base=proposal.Reader(geometry_library or dll,"EachCombo")
        root=Path(parameters) if parameters is not None else HERE
        config=json.loads((root/"numeric.json").read_bytes())
        self.name=config["strategy"]
        self.factor=config["factor"]
        extra=config.get("z")
        if (self.name not in ("Resume","Reprice","Spare","Joint")
            or (self.name in ("Spare","Joint"))!=(extra is not None)
            or self.factor!=(.5 if self.name in ("Reprice","Joint") else 1.)):
            raise ValueError("unsupported research profile")
        self.model,self.prices=_parameters(root,config["y"],"y",dll)
        if extra is not None:self.extra,self.reserve=_parameters(root,extra,"z",dll)
        else:self.extra,self.reserve=None,()

    def first(self,s,a,pick):
        """First-stage EachCombo proposal, before host revalidation."""
        _candidate(s,pick)
        return self.base.advise(s,a,pick)

    def _visible(self,s,a,spent):
        if (not a.options or a.options[0].route_moves>=0 or s.held>=0 or not 3<=len(s.bar)<=5
            or any(k<0 or k>=s.kinds for k in s.bar)
            or any(t.lit and (not 0<=t.kind<s.kinds or t.x>=1000)for t in s.tiles)
            or not 2<=sum(t.lit for t in s.tiles)+sum(s.out)<=128):
            return None
        features=_Geometry(self.base,s)
        if not spent:return obs.matrix(s,a,features,self.base.open)
        if (sum(s.out)>3 or len(s.tiles)+sum(s.out)>128 or any(t.x>=1000 for t in s.tiles)
            or any(s.out) and (any(not -256<=t.x<=256 for t in s.tiles)
                               or any(not -256<=t[0]<=256 for t in s.past))):
            return None
        u,v,temporary=_temporary(s,a)
        frame=obs.matrix(u,v,features,self.base.open)
        if frame is None:return None
        end=len(s.tiles)
        return frame._replace(ids=tuple(k if k<end else temporary[k-end] for k in frame.ids))

    def refine(self,s,a,pick,tick,*,spent,protected=False):
        """Rate one checked ordinary tap. A repeated observation uses the same input tick."""
        _candidate(s,pick)
        if type(tick) is not int or tick<0 or type(spent) is not bool or type(protected) is not bool:
            raise ValueError("invalid episode context")
        if (not 0<s.kinds<=24 or len(s.out)!=s.kinds or len(s.bar)>6
            or any(type(t)is not int or t<0 for t in s.out) or sum(s.out)>3):
            raise ValueError("invalid inventory or tray")
        if not spent and (s.mixed or any(s.out)):raise ValueError("missing tool history")
        def reply(i,kind,delta=0.,advance=True):
            _candidate(s,i)
            return Suggestion(i,tick+int(advance),kind,delta,proposal.creates_six(s,i))
        if protected:return reply(pick,"protected",advance=False)
        view=self._visible(s,a,spent)
        if view is None or pick not in view.ids:return reply(pick,"outside",advance=False)
        pos=view.ids.index(pick)
        valid=rule.accepted(view,pos)
        if spent:
            board={t.kind for t in s.tiles if t.lit}
            valid=[j for j in valid if j==pos or view.ids[j]>=0 or -1-view.ids[j] not in board]
        best,gain,values=_best(self.model,view,pos,valid)
        if rule.trigger(self.prices,tick,gain):kind="y"
        elif self.factor<1 and tick<len(self.prices) and gain>self.factor*self.prices[tick]:
            kind="discount"
        elif self.extra is not None and gain>0:
            ids=[k for k in valid if k==pos or values[k]>values[pos]]
            best,gain,_=_best(self.extra,view,pos,ids)
            if not rule.trigger(self.reserve,tick,gain):return reply(pick,"keep")
            kind="z"
        else:return reply(pick,"keep")
        proposed=view.ids[best]
        if proposed==pick:return reply(pick,"same")
        if proposal.creates_six(s,proposed):raise ValueError("prohibited six-singleton proposal")
        return reply(proposed,kind,gain)
