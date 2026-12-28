"""Diagnostic only. Project an incomplete public plan without assigning hidden labels.

The root ID of every clickable tile is preserved. Under uncertain depth ties
discard the entire affected dim component. Never convert a dim tile to a tap.
"""
from dataclasses import replace


def visible_subset(s):
    if any(t.lit and t.kind<0 for t in s.tiles):
        return None
    blocked={i for i,t in enumerate(s.tiles) if t.kind<0}
    if not blocked:
        return s
    todo=list(blocked)
    for i in todo:
        u=s.tiles[i]
        for j,t in enumerate(s.tiles):
            if (j not in blocked and not t.lit and t.z<=u.z
                    and abs(t.x-u.x)<8 and abs(t.y-u.y)<8):
                todo.append(j)
                blocked.add(j)
    if any(t.lit and j>=min(blocked) for j,t in enumerate(s.tiles)):
        return None
    if s.held>=min(blocked):return None
    return replace(s,tiles=[t for j,t in enumerate(s.tiles) if j not in blocked],mind=[])


def selftest():
    from types import SimpleNamespace as NS
    from dataclasses import dataclass
    @dataclass
    class Obs:
        tiles:list
        held:int=-1
        mind:object=None
    def tile(x,z,kind=1,lit=False):
        return NS(x=x,y=0,z=z,kind=kind,lit=lit)
    s=Obs([tile(0,8,lit=True),tile(24,8,lit=True),tile(4,7,-1),tile(8,6),
           tile(12,5),tile(24,6)],held=1)
    q=visible_subset(s)
    assert q.held==1 and q.tiles==s.tiles[:2]+s.tiles[-1:]
    assert len(s.tiles)==6 and not q.tiles[-1].lit
    assert visible_subset(Obs([tile(0,1,-1,True)])) is None
    assert visible_subset(Obs([tile(0,1,-1),tile(4,2,lit=True)])) is None


if __name__=='__main__':
    selftest()
    print('mask and transitive blockers OK')
