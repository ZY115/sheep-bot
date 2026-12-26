"""来自同一局的公开局面。测试不需要访问 out 或微信。"""
import json
from pathlib import Path

import pytest
from auto_rescue import definite
import solver
from solver import Tile, Situation, Option, Answer, push
from lifeline import protect, routes
from world import overlap


def frame(step):
    r = json.loads((Path(__file__).resolve().parents[1]/"verification"/"blind"/"positions"/f"{step}.json").read_text())
    v, a = r["situation"], r["answer"]
    v["tiles"] = [Tile(**t) for t in v["tiles"]]
    a["options"] = [Option(**o) for o in a["options"]]
    return Situation(**v), Answer(**a)


def replay(v, positions):
    bar=list(v.bar)
    gone=set()
    hits=[]
    for c in positions:
        i=next(j for j,t in enumerate(v.tiles) if (t.x,t.y)==c and j not in gone)
        t=v.tiles[i]
        assert t.kind>=0 and (t.lit or all(j in gone or o.z<=t.z or not overlap(c,(o.x,o.y)) for j,o in enumerate(v.tiles)))
        before=len(bar)
        bar=push(bar,t.kind)
        assert len(bar)<7
        if len(bar)<before:
            hits.append(t.kind)
        gone.add(i)
    return hits


def test_two_groups_were_already_visible():
    forks=[(20,48),(28,40),(24,52)]
    hay=[(0,64),(16,44)]
    assert replay(frame(106)[0],forks+[(16,16)]+hay)==[14,12]
    assert replay(frame(109)[0],forks+hay)==[14,12]


@pytest.mark.parametrize("step", [108,111,167])
def test_locked(step):
    s,a=frame(step)
    tops=[t.kind for t in s.tiles if t.lit]+[t for t,n in enumerate(s.out) if n]
    assert definite(s.bar,tops)
    assert not routes(s)
    assert not a.options and not a.line


@pytest.mark.parametrize("step,kinds", [(106,{14}),(109,{14,12}),(141,{13}),(155,{0,14}),(165,{5})])
def test_replay_selection(step,kinds):
    s,a=frame(step)
    b,path=protect(s,a)
    assert path and b.line==[path[0]] and b.options[0].tile==b.line[0]
    assert b.line[0]>=0 and s.tiles[b.line[0]].lit and s.tiles[b.line[0]].kind in kinds
    # 未知暗牌只可作为下一次观察的机会，不当成三消证明。
    if step==165:
        assert not routes(s) and len(path)==1 and s.tiles[b.line[0]].pile>0
    else:
        assert replay(s,[(s.tiles[j].x,s.tiles[j].y)for j in path])


def test_real_requests_zero_stock():
    with solver.Session() as session:
        for step in [106,109,141,155,165,167]:
            s,a=frame(step)
            assert s.hidden==-1 and not (s.undos or s.shuffles or s.moves)
            b=solver.decide(s, seconds=0, rollouts=240, threads=1, seed=step+1, session=session)
            if step==167:
                assert not b.options
                continue
            if step!=106:
                b,_=protect(s,b)
            best=b.line[0]
            assert best>=0 and s.tiles[best].lit and best==b.options[0].tile
            assert s.tiles[best].kind in {106:{14},109:{12,14},141:{13},155:{0,14},165:{5}}[step]


def test_no_override_of_completed_path_or_held_tile():
    s,a=frame(106)
    a.options[0].route_moves=0
    assert protect(s,a)[0] is a
    s.held=9
    assert 9 not in routes(s)


def test_new_pair_never_mistaken_for_third():
    s=Situation([Tile(0,0,3,3,3)], [0,1,2,4,5], 6)
    a=Answer([Option(0,0,0,1)],[0])
    assert not routes(s) and protect(s,a)[1] is None
    s.bar[0]=3
    assert not routes(s)
    s.tiles.append(Tile(0,1,2,3,0,False))
    assert routes(s)=={0:(0,1)}

