"""Estimate a missing edge count from only the observed sequence of past taps.

A positive Boolean indicator does not mean an exact measurement of one.
No absolute board coordinate or generator family enters the estimate.
"""
from dataclasses import replace
from pathlib import Path
import json
from foundation import WORK,sha

DIRECTIONS=((0,1),(0,-1),(1,0),(-1,0))


def length(visible,x,y):
    span=0
    for dx,dy in DIRECTIONS:
        i=0
        while i<16 and (x+(i+1)*dx,y+(i+1)*dy) in visible:i+=1
        span=max(span,i)
    return span


def lookup(label):
    assert label.isalnum()
    loc=WORK/label/'fit.json'
    return loc if loc.exists() else Path(__file__).parent/'models'/label/'fit.json'


class Estimate:
    def __init__(self,name,rule):
        assert name.isalnum() and rule in ('mode','median','mean','constant')
        meta=json.loads(lookup(name).read_text())
        assert meta['projection']==sha(Path(__file__))
        self.table=meta['estimates'][rule]
        assert len(self.table)==17 and all(1<=n<=7 for n in self.table)

    def correct(self,s):
        # Use this path only when the source explicitly provides flags.
        flagged=[i for i,t in enumerate(s.tiles) if t.lit and t.x<1000 and t.pile>0]
        if not flagged:return s
        assert all(s.tiles[i].pile==1 for i in flagged)
        pos={(x,y)for x,y,*_ in s.past}
        tiles=list(s.tiles)
        for i in flagged:
            t=tiles[i]
            tiles[i]=replace(t,pile=self.table[length(pos,t.x,t.y)])
        return replace(s,tiles=tiles)
