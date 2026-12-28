"""Convert camera coordinates into the training frame using public data.

The desktop simulator and empty fallback model are not consulted. The only
horizontal reference is the observed width and pixel grid. The internal
coordinate shift is constant throughout the run and never applied to taps.
"""
from dataclasses import replace
from calibration import Calibrated
from visibility import mask,repair
from device import Player


def origin(grid,width,s):
    if grid is None or grid.unit<=0 or width<=0:return 0,0
    cells=[(t.x,t.y)for t in s.tiles if t.x<1000 and t.lit]+[(x,y)for x,y,z,k in s.past]
    if not cells:return 0,0
    # The actor's mirror axis passes through the middle of 64 grid units.
    # The top-left of an 8-unit card and its mirror therefore sum to 56.
    x0=(grid.x0-grid.margin-width/2)/grid.unit+32
    x=round(x0/4)*4
    if abs(x0-x)>.94 or abs(x)>12 or not all(-1<=u+x<=57 for u,v in cells):x=0
    # Use only public bounds for the vertical reference. Do not assume the
    # vertical position of any phone controls, or a known hidden board top.
    top=min([v for u,v in cells]+[t.y for t in s.tiles if t.x<1000]+[v for u,v in s.fog])
    y=-top if -12<=top<0 and top%4==0 else 0
    return x,y


def project(s,offset,area):
    dx,dy=offset
    tiles=[]
    dropped=0
    for t in s.tiles:
        if t.x>=1000:
            tiles.append(t)
            continue
        label=t.kind
        if area and s.hidden!=0 and not t.lit and label>=0 and t.z>0:
            cover=0
            for q in s.tiles:
                if q.z>t.z:cover|=mask(t.x,t.y,q.x,q.y)
            if 64-cover.bit_count()<area:
                # Keep the tile and all action indices. The solver already
                # turns an unknown dim tile into observed quarter tiles.
                label=-1
                dropped+=1
        tiles.append(replace(t,x=t.x+dx,y=t.y+dy,kind=label))
    if not (dx or dy or dropped):return s,0
    past=[(x+dx,y+dy,z,k)for x,y,z,k in s.past]
    fog=[(x+dx,y+dy)for x,y in s.fog]
    return replace(s,tiles=tiles,past=past,fog=fog),dropped


class Registered(Calibrated):
    # Bit 0 registers horizontal position, bit 1 normalizes the vertical
    # origin, and bit 2 projects partial faces below the training threshold.
    alignment=7
    offset=None
    muted=0
    dim_changes=0
    def ask(self,sit,seconds,review=None):
        fixed=repair(sit,**self.layer_options)
        self.corrections+=int(fixed is not sit)
        if self.offset is None:
            dx,dy=origin(self.eye.grid,self.prior.shape[1],fixed)
            self.offset=(dx if self.alignment&1 else 0,dy if self.alignment&2 else 0)
        view,count=project(fixed,self.offset,26 if self.alignment&4 else 0)
        self.muted+=count
        self.dim_changes+=int(count>0)
        return Player.ask(self,view,seconds,review)
