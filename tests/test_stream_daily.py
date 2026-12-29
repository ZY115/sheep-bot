"""Offline checks of delivered controller, image guards and the anonymous daily win.

No simulations, handset, contacts, inference or live clicks.
"""
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

from field_policy import FlightBridge, Rhythm, partial_tray
from plan48 import field, inventory
from plan48.rescue import PlannedRescue
from play import ItemPlayer
from player import Player
import solver
from test_window_stream import live_pairs, tiles
from verification.stream_timing import prefix, save_local, summary, verify, windows
from vision import Dim, Face, Frame, Grid


def historical():
    root=Path(__file__).parents[1]/"verification"
    name="2026-12-30/2026-12-30-7550e6fbdb4a-02.json"
    raw=(root/"field-packets"/name).read_bytes()
    timing=json.loads((root/"field-timing"/name).read_bytes())
    return raw,timing


def position(turn):
    raw,side=historical()
    plans=[e for e in field.events(json.loads(raw)) if e["event"]=="plan"]
    record=next(e for e,(d,step,_) in zip(plans,side["plans"],strict=True) if d==turn and step==e["step"])
    s=record["situation"]
    return solver.Situation(**{**s,"tiles":[solver.Tile(**t) for t in s["tiles"]]}),record["answer"]


def test_stage_metrics_and_packet_binding():
    raw,timing=historical()
    assert verify(timing,raw)["warnings"]==["conflicts"]
    report=summary(timing)
    assert report["accepted"]==238 and report["accepted_per_s"]==1.3292
    assert report["between"]["over_1s"]==31
    assert report["largest_ordinary_gaps"][:2]==[[8393.922,106,107],[8325.36,214,215]]
    assert report["groups"]=={1:107,2:31,3:23}
    assert report["windows_accepted"]==dict(full=35,reached_six=0,best_fixed=13,best_sliding=16)
    assert report["plans_to_item_applied_ms"]==pytest.approx(27426.218)
    assert report["item_windows_ms"]==[[164,"M",3949.78],[180,"U",10555.877],[182,"S",12920.561]]
    assert report["pipeline"]==45 and report["pipeline_changed"]==7
    assert report["required_speedup"]==4.514
    assert prefix(timing,100)["elapsed_ms"]==49156.788
    assert not prefix(timing,112)["ends_mid_group"]
    assert prefix(timing,113)["ends_mid_group"] and prefix(timing,113)["sent"]==114
    assert prefix(timing,210)["accepted_per_s"]==1.7627
    for bad in (0,-1,239):
        with pytest.raises(ValueError):
            prefix(timing,bad)
    assert report["deferred"]["tray"]==15
    assert len(timing["captures"])==6426 and len(timing["trays"])==5955
    assert timing["comparisons"][1]==[180,219,"solver",-1,.60738,.58333]
    with pytest.raises(ValueError):
        verify(timing,raw+b" ")
    with pytest.raises(ValueError):
        verify({**timing,"training":True},raw)
    timing["sent"][0][1]+=1
    with pytest.raises(ValueError):
        verify(timing,raw)


def test_closed_field_export_is_local_private_and_exclusive(tmp_path):
    from plan48 import capture
    from test_capture_round import fixture,KEY
    from play import ITEM_POLICY,LIVE_POLICY
    data=fixture()
    data[2]["name"]=ITEM_POLICY
    data.insert(3,dict(event="controller",policy=LIVE_POLICY,step=0))
    data.insert(4,dict(event="frame",backend="stream",capture_ms=9.,phase="bridge_live",
                       step=0,frame_age_ms=.1,raw="SENSITIVE"))
    for i,e in enumerate(data):
        e.update(seq=i+1,decision=1,elapsed_ms=10.*i,t=880000+i*.01)
    (tmp_path/"对局.jsonl").write_text("\n".join(map(json.dumps,data)),encoding="utf8")
    out=tmp_path/"out"
    packet,_=capture.save(tmp_path,out,KEY,1)
    path=save_local(tmp_path,out,packet)
    assert path.parent==out/"field-timing" and path.name==packet.name
    payload=path.read_bytes()
    assert b"SENSITIVE" not in payload and b"880000" not in payload and b"1040" not in payload
    side=json.loads(payload)
    assert side["item_policy"]==ITEM_POLICY and side["policy"]==LIVE_POLICY
    assert verify(side,packet.read_bytes())["inventory"]
    assert side["captures"]==[[40.,1,"stream","bridge_live",9.,.1]]
    with pytest.raises(FileExistsError):
        save_local(tmp_path,out,packet)
    assert path.read_bytes()==payload
    data[4]["phase"]="SENSITIVE"
    (tmp_path/"对局.jsonl").write_text("\n".join(map(json.dumps,data)),encoding="utf8")
    with pytest.raises(ValueError):
        save_local(tmp_path,out,packet)


@pytest.mark.parametrize("disk_error",[False,True])
def test_desktop_ends_before_local_timing_and_never_retries(tmp_path,monkeypatch,disk_error):
    import play,field_start
    from verification import stream_timing
    args=field_start.config()
    args._guard=object()
    phone,session=Mock(fast=False),Mock(fingerprint="offline")
    phone.clock.return_value=1.
    out=tmp_path/"out"
    monkeypatch.setattr(play,"OUT",out)
    monkeypatch.setattr(play,"HERE",tmp_path)
    prepare=Mock(side_effect=OSError("disk")) if disk_error else Mock(wraps=save_local)
    monkeypatch.setattr(stream_timing,"save_local",prepare)
    with patch.object(play.subprocess,"Popen"),patch.object(play,"Guide") as guide, \
            patch.object(play.BoardHeader,"identify",return_value=NS(level=(2,2))), \
            patch.object(play.ItemPlayer,"play",side_effect=play.NoBoard("blocked")) as game, \
            pytest.raises(play.NoBoard):
        play.run(args,phone,None,Mock(),session)
    game.assert_called_once()
    prepare.assert_called_once()
    guide.return_value.reach.assert_not_called()
    phone.click.assert_not_called()
    f,=(out/"field-review").glob("*.json")
    assert field.inspect(json.loads(f.read_bytes()))["result"]=="blocked"
    timing=out/"field-timing"/f.name
    if disk_error:
        assert not timing.exists()
    else:
        side=json.loads(timing.read_bytes())
        assert side["item_policy"]==play.ITEM_POLICY
        assert verify(side,f.read_bytes())["inventory"]
        assert not side["sent"]


def test_windows_respect_boundaries_and_empty_intervals():
    assert windows([0.,4999.,5000.,15000.],16000)==dict(full=3,reached_six=0,best_fixed=2,best_sliding=2)
    assert windows([0.,5000.],10000)["best_sliding"]==1
    assert windows([20.]*30,10000)["reached_six"]==1
    assert windows([],0)["best_sliding"] is None


def test_shuffle_setup_comparison_without_looking_at_later_faces():
    # Only the single recorded public snapshot. Reinsert the logged
    # original solver head; its option ranks had already been reordered.
    s,answer=position(178)
    assert s.bar==[13,13,14,12,5] and answer["line"]==[0]
    opts=[solver.Option(o["tile"],0,0,0,o["route_moves"]) for o in answer["options"]]
    original=solver.Answer(sorted(opts,key=lambda o:o.tile!=1),[1])
    items={inventory.UNDO, inventory.SHUFFLE}
    changed,why=inventory.arrange(s,original,["移出"],items)
    assert why=="setup_shuffle" and changed.line==[2]
    assert original.line==[1] and s.tiles[2].kind==5
    alt=inventory.shuffle_estimates(inventory.project(s,[2]))
    prior=inventory.shuffle_estimates(inventory.project(s,[0]))
    assert min(u-v for u,v in zip(alt,prior))>.12
    # Already selected an equivalent pair: only a strict win on BOTH priors can replace it.
    original.line=[0]
    assert inventory.prepare(s,original,items)[0].line==[2]
    with patch.object(inventory,"shuffle_estimates",side_effect=[(.7,.4),(.5,.8)]):
        assert inventory.prepare(s,original,items)==(original,None)
    assert inventory.prepare(replace(s,held=2),original,items)==(original,None)
    original.options[0].route_moves=0
    assert inventory.prepare(s,original,items)==(original,None)


def test_undo_should_not_break_a_pair_for_an_unrelated_stack():
    s,_=position(180)
    assert s.bar==[13,13,14,12,12,5] and s.last_kind==12
    available={"撤回","洗牌"}
    raw=solver.Answer([],undo=.60738,shuffle=.58333)
    u=inventory.after_undo(s)
    assert not inventory.continuations(u)[0] and any(t.pile>0 and t.kind not in u.bar for t in u.tiles)
    revised,reason=inventory.recommend(s,raw,available,used=["移出"])
    assert reason=="preserve_pair" and revised.undo<0 and revised.shuffle==raw.shuffle
    assert raw.undo>0
    assert inventory.recommend(s,raw,{"撤回"})==(raw,None)
    assert inventory.recommend(s,replace(raw,shuffle=-1),available)[1] is None
    # A real known route is still stronger than either score.
    match=replace(s,tiles=[solver.Tile(20,20,10,13)])
    assert inventory.recommend(match,raw,available)[1]=="undo_route"


@pytest.mark.parametrize("base,moving,pick,allowed",[
    ([1,2,3,4],[0],0,True), ([1,2,3],[0,0],0,True),
    ([1,2],[2,0,3],1,True), ([1,2,3],[0,0],4,False),
    ([1,2,3,4],[0,0],0,True), ([1,2,3,4,0],[0],0,True),
    ([1,1,3,4],[0,0],1,False), ([1,2,3,4],[1,2],1,False),
    ([1,2,3,4,5],[0],0,False), ([0,1,2,3],[0,0],0,False)])
def test_bridge_accounts_for_each_drop_and_landing_order(base,moving,pick,allowed):
    hits,taken=[],[]
    row=base
    for i,kind in enumerate(moving):
        hits.append((i,kind,row))
        taken.append(Face(100*i,0,80,80,kind))
        row=solver.push(row,kind)
    bridge=FlightBridge.from_hits(hits,taken,row)
    assert bool(bridge and bridge.permits(pick)) is allowed
    if not allowed:
        return
    assert bridge.observed(base) and bridge.observed(row)
    assert not bridge.observed(base+[55]) and not bridge.observed(base[:-1])
    for order in set(permutations(moving+[pick])):
        tray=base
        for k in order:
            assert len(tray)<6 or tray.count(k)==2
            tray=solver.push(tray,k)
            assert len(tray)<=6 and len(set(tray))<6
    taken[0].sure=False
    assert FlightBridge.from_hits(hits,taken,row) is None


@pytest.mark.parametrize("fault",["ok","second","foreign","stale","same_source","uncertain","pile","used","lost",
                                  "wrong_head","no_answer","no_history","disagree","late_change","new_reveal"])
def test_only_same_flying_set_can_complete_a_seventh(live_pairs,fault):
    p,faces,s,a,phone=live_pairs
    p.settled=False
    p.taken=[Face(200,900,78,80,0),Face(400,900,78,80,0)]
    base=[1,2,3,4]
    p.slots.click(.1,0,base)
    p.slots.click(.15,0,base+[0])
    s.bar=p.world.bar=base+[0,0]
    p.aligned=lambda *_:True
    p.eye.clean=lambda *_:True
    if fault=="no_history": p.slots.hits.pop()
    if fault=="used": p.used=["撤回"]
    if fault=="lost": p.missed_single=1
    if fault=="uncertain":p.taken[0].sure=False
    if fault=="same_source": p.taken[0]=replace(faces[0])
    if fault=="pile":s.tiles[0].pile=1
    if fault=="wrong_head":a.line=[3]
    if fault=="no_answer":a=solver.Answer([])
    if fault=="disagree":s.bar=s.bar[:-1]+[1]
    ready=p.overlap_fifth(s) and p.bridge_head(s,faces,a)
    expected=fault in ("ok","second","foreign","stale","late_change","new_reveal")
    assert bool(ready) is expected
    if not ready:
        return
    p.guard_next=True
    selected,_,status=p.guarded_line(a,faces,s)
    assert status=="keep" and selected==[(faces[0],False)]
    row=base+[0] if fault=="second" else base
    if fault=="foreign":row=base+[1]
    if fault=="stale":phone.stream=None
    if fault=="late_change":p.slots.hits.pop()
    shown=faces+[Face(350,800,78,80,2)] if fault=="new_reveal" else faces
    now=Frame(shown,[replace(faces[0],kind=k) for k in row])
    with patch("play.buttons",return_value=True):
        assert bool(p.bridge_check(p.canvas,now,faces[0]))==(fault in ("ok","second"))
    phone.m.post_click.assert_not_called()


@pytest.mark.parametrize("fault",["ok","partial","redirected","replaced","moved","stale",
                                  "stale_at_press","reused","missing","uncertain","focus","reordered"])
def test_matching_seventh_through_mock_dispatch(live_pairs,fault):
    from player import Stop
    p,faces,s,a,phone=live_pairs
    p.eye.cell=lambda f:(10*faces.index(f),0) if f in faces else (f.x//10,90)
    p.settled=False
    p.taken=[Face(200,900,78,80,0),Face(400,900,78,80,0)]
    base=[1,2,3,4]
    p.slots.click(.1,0,base)
    p.slots.click(.15,0,base+[0])
    s.bar=p.world.bar=base+[0,0]
    p.aligned=lambda *_:True
    p.eye.clean=lambda *_:True
    assert p.overlap_fifth(s) and p.bridge_head(s,faces,a)
    p.guard_next=True
    group,_,status=p.guarded_line(a,faces,s)
    assert status=="keep" and group==[(faces[0],False)]
    if fault=="moved": faces[0].x+=1
    if fault=="redirected": group=[(faces[1],False)]
    if fault=="replaced": phone.stream=Mock()
    if fault=="reused": p.steps+=1
    if fault=="focus": phone._ready.side_effect=Stop("focus")
    if fault=="stale": phone.stream.current.return_value=False
    if fault=="stale_at_press":
        phone.stream.current.side_effect=lambda _,limit,**kw:limit!=45
    row=base+[0] if fault=="partial" else base
    if fault=="reordered": row=row[::-1]
    shown=[replace(f) for f in faces]
    if fault=="missing":shown.pop()
    if fault=="uncertain":shown[-1].sure=False
    p.eye.look=lambda *_a,**_k:Frame(shown,[replace(faces[0],kind=k) for k in row])
    with patch("play.buttons",return_value=True):
        if fault=="focus":
            with pytest.raises(Stop,match="focus"): p.press(group,p.canvas)
        else:
            assert bool(p.press(group,p.canvas))==(fault in ("ok","partial"))
        assert not p.press(group,p.canvas)
    if fault in ("ok","partial"):
        phone.m.post_click.assert_called_once()
        phone._quick.assert_not_called()
        assert len(p.slots.hits)==3 and p.clearing[0][0]==0
    else:
        phone.m.post_click.assert_not_called()
        assert len(p.slots.hits)==2 and not p.clearing and not p.pending


def test_partial_rows_never_count_as_contacts():
    assert partial_tray([1,2,4],[1,1,2,3,4])
    assert not partial_tray([1,2,1,4],[1,1,2,3,4])
    assert not partial_tray([2,3,4,9],[1,1,2,3,4])
    assert not partial_tray([2,4],[1,1,2,3,4])
    rhythm=Rhythm()
    assert not rhythm.feedback(4,0,0,"复核") and rhythm.cap==6
    assert rhythm.feedback(3,3,2,"漏点") and rhythm.cap==2


@pytest.mark.parametrize("fault",["ok","duplicate","changed","missing","foreign","stale","partial_only","swapped"])
def test_partial_tray_only_buys_a_new_complete_read(tiles,fault):
    p,f,ph=tiles
    p.__class__=ItemPlayer
    p.world.bar=[f.kind,f.kind,15,16,17,18]
    p.aligned=lambda *_:True
    p.tapped=ph.clock()-.25
    count=[0]
    def read(**kwargs):
        count[0]+=1
        if fault!="duplicate":ph.stream.token+=1
        return p.canvas.copy()
    ph.stream.read.side_effect=read
    ph.stream.current.side_effect=lambda *_a,**_kw: fault!="stale" or count[0]==1
    def look(img,**kwargs):
        shown=list(p.world.bar)
        if count[0]==1 or fault=="partial_only":
            shown.pop()
            if fault=="foreign":shown[-1]=98
            if fault=="swapped":shown.reverse()
        fs=list(p.frame.faces)
        if count[0]>1 and fault=="missing":fs.pop()
        if count[0]>1 and fault=="changed":fs[0]=replace(f,kind=99)
        return Frame(fs,[replace(f,kind=k) for k in shown])
    p.eye.look=look
    result=p.tight_sample(f)
    assert (result is not None)==(fault=="ok")
    if result:
        assert result[-1].token==ph.stream.token and count[0]==2
    assert count[0]<=8 and not p.pending
    ph.m.post_click.assert_not_called()


def test_incomplete_reveal_and_misplaced_reserve_are_never_learnt():
    p=Player(NS(),say=lambda *_:None)
    p.require_board=True
    p.slot_guard=object()
    p.eye.grid=Grid(0,0,10,78,80)
    a,b=Face(80,80,78,80,7),Face(160,0,78,80,7)
    lower=Face(120,40,78,80,11)
    old=Face(320,120,78,80,9)
    reserve=Face(120,380,78,80,11)
    p.frame=Frame([a,b,old],[],[reserve])
    p.taken=[a,b]
    p.dims=[Dim(12,4,11,.4,0)]
    assert p.reveal_pending(Frame([old],[],[reserve]))
    assert not p.reveal_pending(Frame([old,lower],[],[reserve]))
    displaced=Frame([],[],[reserve,replace(old,y=old.y-5)])
    assert p.reserve_moved(displaced)
    p.dirty=[]
    p.eye.look=lambda *a,**k:displaced
    assert p.uncovered() is None
    assert not p.reserve_moved(Frame([old],[],[reserve]))


def test_quiet_original_tray_needs_real_motion():
    p=Player(NS(clock=lambda:.28),say=lambda *_:None)
    p.require_board=True
    p.slot_guard=object()
    p.world=NS(bar=[0,0,1,3])
    p.tapped=.1
    p.clearing=[(7,.1)]
    p.slots.click(0.,7,p.world.bar)
    p.slots.look(.2,[[10,0],[50,0],[90,1],[130,3]])
    assert p.unchanged_clear_in_flight()
    p.slots.look(.27,[[10,0],[50,0],[90,1],[130,3],[170,7]])
    assert not p.unchanged_clear_in_flight()


@pytest.mark.parametrize("fault",["ok","old","shift","unknown","overlay","wrong_effect","changed_reserve"])
def test_item_return_requires_same_effect_and_all_centres(fault):
    ph=NS(t=0.,gentle=False)
    ph.clock=lambda:ph.t
    ph.sleep=lambda delay:setattr(ph,"t",ph.t+delay)
    helper=PlannedRescue(ph,Mock())
    p=Player(ph,on_stuck=helper,say=lambda *_:None)
    helper.player=p
    p.require_board=True
    p.slot_guard=object()
    p.eye.rail=(490.,84.)
    p.eye.grid=Grid(0.,0.,10.,78.,80.)
    p.eye.bar=Face(0,500,78,80)
    f=Face(0,120,78,80,2)
    loose=Face(180,370,78,80,9)
    p.frame=Frame([f],[],[loose])
    p.world=NS(bar=[0,0,2,3,4,5],last=NS(spot=NS(x=12,y=12),kind=3),undone=lambda:[0,0,2,4,5])
    p.aligned=Mock(return_value=True)
    helper.clear=lambda img:fault!="overlay"
    def look(img,**kw):
        extra=Face(120,120,78,80,3,sure=fault!="unknown")
        row=p.world.undone()
        if fault=="old":row=list(p.world.bar)
        if fault=="wrong_effect":extra.kind=6
        return Frame([f,extra],[Face(80*i,490,78,80,k) for i,k in enumerate(row)],
                     [replace(loose,kind=1) if fault=="changed_reserve" else loose])
    p.eye.look=look
    p.calm=lambda *a:False
    def shoot():
        img=np.zeros((600,500,3),np.uint8)
        if fault=="shift" and .10<ph.t<.2:
            img[p.inside(f)]=255
        return img
    p.shoot=shoot
    p.settle(limit=.36,quiet=.5,item="撤回")
    assert ph.t==pytest.approx(.24 if fault=="ok" else .36)
    helper.read.assert_not_called()


@pytest.mark.parametrize("reserve", [False,True])
@pytest.mark.parametrize("error", ["none","wrong_kind","foreign","stale_target","motion","short"])
def test_pile_or_reserve_recaptures_an_independent_whole_frame(tiles,reserve,error):
    p,f,ph=tiles
    p.__class__=ItemPlayer
    p.world.bar=[f.kind,f.kind,14,15,16,17]
    p.aligned=lambda *_:True
    if reserve:
        p.frame.faces.remove(f)
        p.frame.loose=[f]
    fresh=p.canvas.copy()
    p.shoot=Mock(return_value=fresh)
    if error=="motion":
        fresh[p.inside(f)]=0
    def look(img,**kw):
        row=list(p.world.bar)
        if img is p.canvas or error=="short":
            row.pop()
            if error=="foreign":row[1]=20
        pool=list(p.frame.faces)
        if img is fresh and error=="stale_target":
            pool=pool[1:]
        if img is fresh and error=="wrong_kind":
            pool[0]=replace(pool[0],kind=42)
        return Frame(pool,[replace(f,kind=k) for k in row],list(p.frame.loose))
    p.eye.look=look
    img,now,token=p.recheck_independent(p.canvas,f,reserve)
    assert token is None
    assert (list(p.world.bar)==[o.kind for o in now.bar])==(error=="none")
    if error=="none":
        assert img is fresh
    assert p.shoot.call_count<=2
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("reason",["uncertain","alignment"])
def test_confirm_waits_for_sure_symbol_with_reserve(tiles,reason):
    p,f,ph=tiles
    p.__class__=ItemPlayer
    p.frame.loose=[p.frame.faces.pop()]
    p.settled=False
    p.world.bar=[4,4,11,12]
    p.trace=Mock()
    p.trace.measure.side_effect=lambda key,fn,*a,**kw:fn(*a,**kw)
    p.live=lambda:True
    p.calm=lambda *_:True
    p.aligned=lambda *_:reason!="alignment" or reads[0]>2
    p.soothe=lambda *_:None
    p.next_animation=lambda _:p.canvas
    reads=[0]
    def glance(_):
        reads[0]+=1
        tray=[replace(f,kind=k,sure=reads[0]>2 or k!=12 or reason!="uncertain") for k in p.world.bar]
        return Frame(p.frame.faces,tray,p.frame.loose)
    p.glance=glance
    assert p.confirm() is None
    assert reads[0]>=4 and p.settled and all(o.sure for o in p.frame.bar)
    events=p.trace.event.call_args_list
    assert [c.kwargs["reason"] for c in events if c.args[0]=="readback_held"]==[reason]
    assert len([c for c in events if c.args[0]=="readback_ready"])==1
    ph.m.post_click.assert_not_called()
