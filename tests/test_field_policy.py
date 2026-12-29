"""Saved screens and scripted transitions. No solver, devices or network."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from field_policy import BoardHeader, Rhythm, fifth_base, projected_sets, safe_bridge
from firstlook_kit.guard import SlotGuard
from items import Text
from player import Halt, Stop
from test_window_stream import tiles, live_pairs
from test_transition import Still
from vision import Frame, Face
import field_start
import play
import solver


def daily_board():
    return Still.load(2)


def custom_board():
    img = daily_board()
    h, w = img.shape[:2]
    img[:round(.16*h)] = 0
    x,y = round(.38*w), round(.105*h)
    img[y:y+round(.018*h),x:x+round(.24*w):6] = 255
    title = Text("关卡：832761",x-round(.25*w),y-round(.078*h),round(.24*w),round(.018*h))
    return img,title


def test_heading_is_a_safety_boundary_not_a_strategy():
    read = Mock()
    first = Still.load(1)
    second = daily_board()
    d = BoardHeader.identify(first, play.stage, read)
    assert d.level == (1,2) and d.matches(first, play.stage)
    assert not d.matches(second, play.stage)
    read.assert_not_called()
    img,title = custom_board()
    header = BoardHeader.identify(img, play.stage, lambda a: [title])
    assert header and not header.level and header.matches(img,play.stage)
    assert not header.matches(second, play.stage)
    img[header.area] = 255
    assert not header.matches(img, play.stage)


@pytest.mark.parametrize("word", ["", "开始游戏", "关卡", "好友邀请", "关卡:12345元", "分享", "关卡:xxx"])
def test_ambiguous_start_never_picks_a_mode(word):
    img,t = custom_board()
    assert BoardHeader.identify(img,play.stage,lambda a:[Text(word,t.x,t.y,t.w,t.h)]) is None


def test_custom_uses_the_desktop_controller_without_external_actions(tmp_path,monkeypatch):
    img,t = custom_board()
    args = field_start.config()
    phone = Mock(win=None, fast=True)
    phone.clock.return_value = 0.
    phone.capture.return_value = img
    monkeypatch.setattr(play,"HERE",tmp_path)
    monkeypatch.setattr(play,"OUT",tmp_path/"out")
    monkeypatch.setattr(play,"Reader",lambda:lambda a:[t])
    monkeypatch.setattr(play,"connect",lambda:phone)
    monkeypatch.setattr(play,"Panel",Mock())
    monkeypatch.setattr(play,"open_plan48",lambda:nullcontext(Mock()))
    monkeypatch.setattr(play,"stack_advisor",Mock())
    monkeypatch.setattr(play.subprocess,"Popen",Mock())
    monkeypatch.setattr(solver,"warm",Mock())
    monkeypatch.setattr(solver,"decide",Mock(side_effect=AssertionError("no inference")))
    player = Mock(steps=0,first=0)
    player.play.return_value = "won"
    with patch("play.ItemPlayer",return_value=player) as cls, patch("play.Guide") as guide, \
            patch("plan48.rescue.PlannedRescue") as rescue, patch("matchlog.MatchLog"), \
            patch("plan48.capture.save") as save:
        play.cmd_go(args)
        cls.assert_called_once()
        assert player.on_stuck is None
        assert isinstance(player.slot_guard,SlotGuard)
        assert player.board_header.matches(img,play.stage)
        player.play.assert_called_once()
        guide.return_value.next_level.assert_not_called()
        guide.return_value.reach.assert_not_called()
        rescue.assert_not_called()
        save.assert_not_called()
        phone.click.assert_not_called()


def test_custom_changed_title_prevents_send(tiles):
    p,f,phone=tiles
    p.__class__ = play.ItemPlayer
    img,t=custom_board()
    p.board_header=BoardHeader.identify(img,play.stage,lambda a:[t])
    with pytest.raises(Halt):
        p.press([(f,False)],p.canvas)
    with pytest.raises(Stop):
        p.rescue(p.canvas, solver.Answer([]), [])
    phone.m.post_click.assert_not_called()


def test_tracker_counts_real_contacts_only():
    a,b=Rhythm(),Rhythm()
    assert a.feedback(6,3,3,"看清") and a.cap==4
    a.feedback(4,4,4,"点中")
    assert a.cap==4
    a.feedback(2,2,2,"看清")
    assert a.cap==6
    a.feedback(6,6,5,"漏点")
    assert a.cap==2 and b.cap==6
    a.feedback(1,0,0,"复核")
    assert a.streak==0


def test_projected_clear_prefers_a_reachable_follow_up_not_extra_unknowns():
    # Initial 0 + two equal options. Taking tile 3 instead of tile 2
    # frees the only missing copy of a visible pair.
    s=solver.Situation([solver.Tile(i*10,0,10,k) for i,k in enumerate([0,0,0,0,1,1])],[],3)
    s.tiles += [solver.Tile(30,0,9,1,lit=False)]
    eligible=lambda i,other=(): i>0 and i<6
    sets=projected_sets(s,[0],range(7),eligible,0,2)
    assert sets[0]==(1,3)
    s.tiles[-1].kind=-1
    assert projected_sets(s,[0],range(7),eligible,0,2)[0]==(1,2)
    assert not s.bar and s.tiles[3].lit


@pytest.mark.parametrize("n", [0, 1, 2])
def test_two_equal_triples_also_fit_when_same_type_already_in_tray(live_pairs,n):
    p,fs,s,a,phone=live_pairs
    for i in range(6):
        s.tiles[i].kind=fs[i].kind=0
    s.bar=p.world.bar=[0]*n
    group=p.guarded_line(a,fs,s)[0]
    assert len(group)==6-n and p.burst(group,False)==6-n
    p.clearing=[(0,0.)]
    assert len(p.guarded_line(a,fs,s)[0])==1
    phone.m.post_click.assert_not_called()


def test_fifth_cannot_imply_permission_for_seventh():
    old=[0,1,2,3]
    current=solver.push(old,4)
    assert fifth_base([(0.,4,old)],current)==tuple(old)
    assert fifth_base([],current) is None
    assert fifth_base([(0.,4,old)]*2,current) is None
    assert fifth_base([(0.,4,old)],current[::-1]) is None
    assert not safe_bridge(tuple(old),current,5)
    assert safe_bridge(tuple(old),current,3)
    assert not safe_bridge(tuple(old),current+[3],3)


@pytest.mark.parametrize("risk",["ok","unclear","mismatch","not_aligned","second_pending",
                                "new_kind","pile","in_clear","used","no_stream","moved"])
def test_fifth_slot_one_tap_guard(live_pairs,risk):
    p,fs,s,a,phone=live_pairs
    p.trace=None
    p.settled=False
    old=[0,2,3,4] if risk!="new_kind" else [1,2,3,4]
    s.bar=p.world.bar=solver.push(old,5)
    p.taken=[replace(fs[-1],kind=5)]
    p.slots.click(0.,5,old)
    p.eye.clean=Mock(return_value=True)
    p.aligned=Mock(return_value=risk!="not_aligned")
    if risk=="used": p.used=["移出"]
    if risk=="in_clear": p.clearing=[(6,0.)]
    if risk=="second_pending": p.slots.click(1.,5,old)
    if risk=="pile": p.pile_cells={p.eye.cell(fs[0])}
    if risk=="no_stream": phone.stream=None
    if risk=="unclear": fs[1].sure=False
    p.guard_next=p.overlap_fifth(s)
    if risk in {"unclear","second_pending","no_stream","used","in_clear"}:
        assert not p.guard_next
        return
    assert p.guard_next
    group,_,status=p.guarded_line(a,fs,s)
    if risk in {"pile","new_kind"}:
        assert group==[] and status=="defer"
        return
    assert len(group)==1
    row=[replace(fs[0],kind=k) for k in old]
    if risk=="mismatch": row[2].kind=6
    if risk=="moved": fs=fs[1:]
    with patch("play.buttons",return_value=True):
        assert bool(p.bridge_check(p.canvas, Frame(fs,row),group[0][0])) == (risk=="ok")
    phone.m.post_click.assert_not_called()


def test_search_budget_is_local_and_requires_measured_slack(live_pairs):
    p,fs,s,a,phone=live_pairs
    s.bar=p.world.bar=[0,1,2,3]
    s.hidden=-1
    p.clearing=[(5,phone.clock()-.2)]
    p.settled=False
    p.rollouts=240
    assert p.search_budget(s)==240
    p.clear_times.extend([1.0]*6)
    p._costs=[.003]*5
    assert p.search_budget(s)==960
    p._costs=[.08]*5
    assert p.search_budget(s)==480
    p._costs=[.3]*5
    assert p.search_budget(s)==240
    p._costs=[.002]*5
    p.settled=True
    assert p.search_budget(s)==240
    p._budget=960
    with patch("solver.decide",return_value=a) as decide:
        assert p.ask(s,0) is a
        assert decide.call_args.args[2]==960 and p.rollouts==240
    phone.m.post_click.assert_not_called()


def test_streaming_clear_does_not_sleep_until_estimated_fade(tiles):
    p,f,ph=tiles
    p.__class__=play.ItemPlayer
    p.settled=False
    p.clearing=[(f.kind,ph.clock())]
    p.world.bar=[1,2,3]
    ph.sleep=Mock(side_effect=AssertionError("must watch video instead"))
    p.next_animation=Mock(side_effect=Stop("first observation"))
    with pytest.raises(Stop,match="first observation"):
        p.confirm(brief=True)
    p.next_animation.assert_called_once_with(.016)
    ph.m.post_click.assert_not_called()



@pytest.mark.parametrize("failure",["none","tray","focus","stale","wrong_kind","absent"])
def test_sixth_slot_only_after_full_tray_confirmation(tiles, failure):
    p,f,phone=tiles
    p.__class__=play.ItemPlayer
    p.slot_guard=SlotGuard()
    p.settled=True
    p.world.bar=[f.kind,f.kind,15,16,17,18]
    p.aligned=Mock(return_value=True)
    def look(img,**kwargs):
        row=[replace(f,kind=k) for k in p.world.bar]
        if failure=="tray":
            row[-1].kind=10
        faces=list(p.frame.faces)
        if failure=="wrong_kind": faces[0]=replace(f,kind=11)
        if failure=="absent": faces=faces[1:]
        return Frame(faces, row)
    p.eye.look=Mock(side_effect=look)
    if failure=="focus": phone._ready.side_effect=Halt("lost")
    if failure=="stale":
        # The independent fallback is allowed only after its own full check.
        phone.stream.current.return_value=False
        phone._quick.return_value=phone._quick.return_value.copy()
        phone._quick.return_value[p.inside(f)]=0
    if failure=="focus":
        with pytest.raises(Halt):
            p.press([(f,False)],p.canvas)
    else:
        sent=p.press([(f,False)],p.canvas)
        assert len(sent)==int(failure=="none")
    assert phone.m.post_click.call_count==int(failure=="none")
    if failure=="none":
        phone._quick.assert_not_called()


def test_interval_accounting_has_no_double_counted_wait():
    from verification.replay_field_links import field_intervals
    sent=[dict(decision=k,elapsed_ms=t) for k,t in [(1,20),(1,80),(2,1080)]]
    seen=[dict(decision=1,elapsed_ms=380)]
    plans={2:dict(elapsed_ms=980,check_for="triple")}
    events=[dict(event="answer",decision=2,elapsed_ms=420)]
    timing=field_intervals(events,sent,seen,plans)
    assert timing["seconds"]["within"]["elapsed"]==.06
    d=timing["seconds"]["triple"]
    assert d==dict(count=1,elapsed=1.,observing=.3,preparation=.6,dispatch=.1,after_answer=.56)


@pytest.mark.parametrize("fault",["none","tray_order","uncertain","y","movement","in_clear",
                                  "old_capture","stale","unexplained","wrong_face"])
def test_decoration_only_does_not_delay_a_fully_seated_tray(tiles,fault):
    p,f,phone=tiles
    p.__class__=play.ItemPlayer
    p.settled=False
    phone.last_capture="stream"
    before=[3,4,5,6]
    p.slots.click(0.,f.kind,before)
    p.taken=[f]
    p.world.bar=solver.push(before,f.kind)
    p.frame.faces=p.frame.faces[1:]
    a,b=p.canvas.copy(),p.canvas.copy()
    y,pitch=p.eye.rail
    # Synthetic moving decoration in the rail, below a completely static board.
    b[int(y+pitch*.8):int(y+pitch)]=180
    assert not p.calm(a,b)
    def frame():
        row=[replace(f,kind=k,x=b.shape[1]/2+(i-3)*pitch-f.w/2,y=y+.63*pitch-f.h/2)
             for i,k in enumerate(p.world.bar)]
        return Frame([replace(o) for o in p.frame.faces],row)
    last,now=frame(),frame()
    p.live=Mock(return_value=fault!="stale")
    if fault=="tray_order": last.bar.reverse()
    if fault=="uncertain": now.bar[-1].sure=False
    if fault=="y": last.bar[-1].y+=pitch*.12
    if fault=="movement": b[int(y*.6):int(y*.7)]=0
    if fault=="in_clear": p.clearing=[(0,0.)]
    if fault=="old_capture": phone.last_capture="quartz"
    if fault=="unexplained": p.taken=[]
    if fault=="wrong_face": now.faces[2].kind=40
    assert bool(p.seated(last,a,now,b)) == (fault=="none")
    phone.m.post_click.assert_not_called()


def test_time_never_proves_a_free_slot(tiles):
    p,_,phone=tiles
    p.__class__=play.ItemPlayer
    p.slots.fly=[.4]*10
    p.slots.freed=p.slots.clear=20
    p.clearing=[(2,phone.clock()-3.)]
    assert p.slots.hold and p.crowding()==[2]
    phone.m.post_click.assert_not_called()
