"""Offline video and permission checks. No real device, solver session or contacts."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

import field_start
from field_policy import FlightBridge
import play
from player import Stop
from test_field_policy import custom_board, daily_board
from test_window_stream import live_pairs, tiles
from tray_motion import tail_breakup
from verification.stream_timing import verify, summary
from vision import Face, Frame


def test_second_official_run():
    root = Path(__file__).parents[1]/"verification"
    name = "2026-12-30/2026-12-30-4405501de940-02.json"
    raw = (root/"field-packets"/name).read_bytes()
    timing = json.loads((root/"field-timing"/name).read_bytes())
    result = verify(timing,raw)
    report = summary(timing)
    assert not result["warnings"] and report["accepted"] == 237
    assert report["between"]["over_1s"] == 65
    assert report["largest_ordinary_gaps"][0][1:] == [24,25]
    assert report["windows_accepted"] == dict(full=35,reached_six=0,best_fixed=11,best_sliding=12)
    assert report["groups"] == {1:143,2:24,3:14,4:1}


@pytest.mark.parametrize("fault",["ok","wrong","daily","changed","share","revive","auto","tries"])
def test_practice_is_scoped_before_play(tmp_path,monkeypatch,fault):
    img,title = custom_board()
    args = field_start.practice_config("1297" if fault=="wrong" else "832761")
    assert args.no_items and not (args.auto_revive or args.share_self or args.auto_rescue or args.revive_ad)
    assert args.move_out == args.shuffle == args.undo == 0
    with pytest.raises(Stop):
        field_start.practice_config("12x")
    if fault=="share": args.share_self=True
    if fault=="revive": args.auto_revive=True
    if fault=="auto": args.auto_rescue=True
    if fault=="tries": args.tries=2
    args._guard = object()
    phone = Mock(fast=True)
    phone.clock.return_value = 1.
    phone.capture.side_effect = [daily_board() if fault=="daily" else img,
                                 daily_board() if fault=="changed" else img]
    monkeypatch.setattr(play,"HERE",tmp_path)
    monkeypatch.setattr(play,"OUT",tmp_path/"out")
    with patch.object(play.subprocess,"Popen"), patch("play.Guide") as guide, \
            patch("play.Helper") as helper, patch("plan48.rescue.PlannedRescue") as rescue, \
            patch("matchlog.MatchLog"), patch("play.ItemPlayer") as cls:
        p = cls.return_value
        p.play.return_value = "won"
        p.steps = 0
        def run():
            play.run(args,phone,lambda _: [title],Mock(),Mock())
        if fault=="ok":
            run()
            assert p.on_stuck is None and p.board_header.custom_id=="832761"
            p.play.assert_called_once()
        else:
            with pytest.raises(Stop):
                run()
            cls.assert_not_called()
        helper.assert_not_called()
        rescue.assert_not_called()
        phone.click.assert_not_called()
        guide.return_value.reach.assert_not_called()
        guide.return_value.next_level.assert_not_called()


def test_obscured_is_only_a_reason_to_wait():
    b = FlightBridge((1,2,2,4),(5,),(1,2,2,4,5))
    assert b.obscured([1,2,4]) and not b.observed([1,2,4])
    assert b.obscured([1,2,4,5]) and not b.observed([1,2,4,5])
    for bad in ([],[2,4],[1,2,4,2],[1,2,-1,4],[1,5,2,4],[1,2,6,4,5]):
        assert not b.obscured(bad)


@pytest.mark.parametrize("fault",["ok","air","missing","foreign","target","repeat","wrong",
                                  "reload","stale","all_bad","switch","changed","no_tray"])
def test_bridge_rechecks_full_fresh_frame(live_pairs,fault):
    p,faces,s,a,ph = live_pairs
    p.eye.cell=lambda f:(10*faces.index(f),0) if f in faces else (f.x//10,90)
    p.settled=False
    p.taken=[Face(200,900,78,80,0)]
    base=[1,2,2,4]
    p.slots.click(.1,0,base)
    s.bar=p.world.bar=base+[0]
    p.aligned=lambda *_:True
    p.eye.clean=lambda *_:True
    assert p.overlap_fifth(s) and p.bridge_head(s,faces,a)
    p.guard_next=True
    group,_,status=p.guarded_line(a,faces,s)
    assert status=="keep" and group==[(faces[0],False)]
    read = []
    stream = ph.stream
    def grab(**kw):
        read.append(kw)
        if fault!="repeat": stream.token+=1
        if len(read)>1:
            if fault=="reload": p.steps+=1
            if fault=="stale": stream.current.return_value=False
            if fault=="switch": ph.stream=Mock(token=44,age_ms=2)
        return p.canvas.copy()
    stream.read.side_effect=grab
    def look(img,**kw):
        initial = len(read)==1 or fault=="all_bad"
        shown = faces.copy()
        row,loose = base,[]
        if initial:
            if fault=="foreign": row=[2,2,1,4]
            if fault=="no_tray":row=[]
            if fault=="target":shown=faces[1:]
            elif fault=="air":loose=[Face(40,932,78,80,0)]
            elif fault=="missing":row=[1,2,4]
            else:shown=faces[:-1]
        elif fault=="wrong": row=[1,2,4,2]
        elif fault=="changed": shown=[replace(faces[0],kind=1),*faces[1:]]
        return Frame(shown,[replace(faces[0],kind=k) for k in row],loose)
    p.eye.look=look
    with patch("play.buttons",return_value=True):
        result=p.press(group,p.canvas)
    assert bool(result)==(fault in ("ok","air","missing"))
    assert ph.m.post_click.call_count == len(result)
    assert len(read)<=18
    if result: assert len(read)==2

def tail_frames(count=3):
    wood = (139,84,25)
    im = np.zeros((680,400,3),np.uint8)
    im[500:565,:] = wood
    original = im.copy()
    for i in range(count):
        im[507:554,27+i*50:73+i*50] = (255,255,225)
    after = im.copy()
    for i in range(count,count+3):
        for target,dx in ((im,0),(after,4)):
            for y in (520,535):
                for x in (36,52):
                    target[y:y+10,x+50*i+dx:x+50*i+dx+10] = (194,235,88)
    return im,after,original,wood


@pytest.mark.parametrize("fault",["ok","four","shift","solid","frozen","old","broken",
                                  "no_wood","wrong_color","background","fourth","covered"])
def test_moving_fragments_require_exposed_wood(fault):
    n=4 if fault=="four" else 3
    a,b,c,color=tail_frames(n)
    if fault=="shift":b[510:555,179:210]=255
    if fault=="solid":a[510:555,178:222]=128
    if fault=="frozen":b=a.copy()
    if fault=="old":a[:]=c
    if fault=="broken":b[516:542,285:317]=230
    if fault=="no_wood":b[550:556,188:210]=255
    if fault=="wrong_color":color=(124,70,6)
    if fault=="background":b[515:546,184:217]=c[515:546,184:217]
    if fault=="fourth":b[529:543,334:357]=221
    if fault=="covered":a[519:549,227:260]=0
    assert tail_breakup(a,b,(500,50),n,color)==(fault in ("ok","four"))
    assert not tail_breakup(a,b,(500,50),2,color)
    assert not tail_breakup(a,b[:-1],(500,50),n,color)


@pytest.mark.parametrize("fault",["ok","stream","same","pre","early","land","kind","order","history",
                                  "profile","offset","survivor","label","loose","board","moving","stale",
                                  "item","unknown","taken","multiple","covered","origin","dark"])
def test_tail_requires_preceding_full_landing_and_two_intact_reads(fault):
    from vision import Grid
    a,b,wood,_=tail_frames()
    stream=NS(token=3)
    ph=NS(gentle=False,last_capture="stream",stream=stream,clock=lambda:1.)
    p=play.ItemPlayer(ph,log=None,home=None,say=lambda *_:None)
    p.require_board=True
    p.slot_guard=object()
    p.eye.rail=(500.,50.)
    p.eye.grid=Grid(30,150,5,36,37)
    p.eye.bar=Face(27,508,46,47)
    p.learn_tray(wood)
    p.beat=p.at=.9
    p.tapped=.2
    p.settled=False
    p.world=NS(bar=[1,2,2])
    p.taken=[Face(105,300,36,37,3)]
    p.slots.click(.2,3,[1,2,2,3,3])
    p.clearing=[(3,.2)]
    p.last_landing=(3,.2,[1,2,2])
    p.landing_frame=(p.last_landing,(stream,1),(1,2,2,3,3,3))
    def frame():
        return Frame([Face(50*i+32,195,36,37,i) for i in range(6)],
                     [Face(27+i*50,508,46,47,k) for i,k in enumerate([1,2,2])])
    p.frame=frame()
    last,now=frame(),frame()
    previous,stamp=(stream,2),(stream,3)
    if fault=="stream": previous=(object(),2)
    if fault=="same": stamp=previous
    if fault=="pre": previous=(stream,1)
    if fault=="early": p.last_landing=None
    if fault=="land":p.landing_frame=None
    if fault=="kind":p.clearing=[(4,.2)]
    if fault=="order":p.landing_frame=(p.last_landing,(stream,1),(1,3,3,3,2,2))
    if fault=="history": p.slots.hits.clear()
    if fault=="profile":p.empty_tray=None
    if fault=="offset":now.bar[-1].x+=20
    if fault=="survivor":last.bar[1].sure=False
    if fault=="label":now.bar[0].kind=3
    if fault=="loose":last.loose=last.faces[:1]
    if fault=="board":last.faces=last.faces[:-1]
    if fault=="moving":b[185:282,120:210]=255
    if fault=="stale":p.beat=p.tapped
    if fault=="item":p.used=["移出"]
    if fault=="unknown":now.faces[0].sure=False
    if fault=="taken":p.taken[0].sure=False
    if fault=="multiple":p.clearing.append((4,.3))
    if fault=="covered":b[519:539,52:63]=80
    if fault=="origin":p.taken[0]=replace(p.frame.faces[3])
    with patch("play.lit_playfield",return_value=fault!="dark"),patch("play.buttons",return_value=True):
        assert p.debris_release(last,a,previous,now,b,stamp)==(fault=="ok")

def test_only_pre_dispatch_rejections_get_the_short_recovery(live_pairs):
    p,faces,s,a,ph=live_pairs
    p.steps=20
    p.pause_video()
    assert p.video_retry_at==21 and not p.local_checks()
    p.steps=21
    assert p.local_checks()
    p.pause_video()
    assert p.video_retry_at==24
    p.steps=24
    p.cool_down("漏点")
    assert not p.local_checks() and p.recovery_left==2 and not p.short_taps
    ph.m.post_click.assert_not_called()


def test_tight_contacts_require_clean_history_and_video(live_pairs):
    p,faces,s,a,ph=live_pairs
    f,sample=faces[0],object()
    p.steps=12
    p.pending=[(f,False)]
    assert p.compact_target(f,sample,True)
    assert not p.compact_target(f,None,True)
    p.settled=False
    assert not p.compact_target(f,sample,True)
    p.settled=True
    p.brisk.append(True)
    assert not p.compact_target(f,sample,True)
    ph.m.post_click.assert_not_called()

def test_shrinking_solid_centres_are_not_a_release():
    a,b,c,color=tail_frames()
    for i in range(3,6):
        x=50+(i*50)
        for r,img in [(10,a),(8,b)]:
            img[516:548,x-18:x+18]=color
            img[532-r:532+r,x-r:x+r]=250
    assert not tail_breakup(a,b,(500,50),3,color)


def taper_case():
    from vision import Eye,Grid
    eye=Eye()
    eye.grid=Grid(22,100,10,76,78)
    eye.cut=(215,150)
    faces=[Face(22+i*90,100,76,78,-1,fit=3.2)for i in range(4)]
    img=np.zeros((660,410,3),np.uint8)
    for f in faces:
        x=f.x
        img[100:178,x:x+76]=(252,254,210)
        img[177:180,x:x+76]=np.array([[212,228,164],[196,212,131],[153,185,75]])[:,None,:]
    faces[0].sure=False
    for i,width in enumerate((4,10,14)):
        img[176-i,60-width//2:60+width//2]=50
    return eye,img,faces


@pytest.mark.parametrize("fault",["ok","bar","single","need_two","shift","incomplete","wide",
                                  "covered","outline","other","not_whole","untrusted"])
def test_taper_uses_stable_peers_for_acquisition_only(fault):
    eye,img,faces=taper_case()
    f=faces[0]
    ph=NS(gentle=False)
    p=play.ItemPlayer(ph,log=None,home=None,say=lambda *_:None)
    p.require_board=True
    p.slot_guard=object()
    p.eye=eye
    base=Frame(faces,[])
    cur=Frame([replace(o) for o in faces],[])
    after=img.copy()
    if fault=="bar":cur.bar=[f]
    if fault=="single":cur.faces=cur.faces[:1]
    if fault=="need_two":
        after[177:180,202:368]=0
    if fault=="shift":cur.faces[0].x+=14
    if fault=="incomplete":cur.faces[1].sure=False
    if fault=="wide":after[176,35:85]=55
    if fault=="covered":after[121:159,36:72]=0
    if fault=="outline":after[177:180,40:46]=0
    if fault=="other":cur.loose.append(f)
    if fault=="not_whole":cur.faces[0].whole=False
    if fault=="untrusted":p.slot_guard=None
    with patch("player.lit_playfield",return_value=True),patch("player.buttons",return_value=True):
        assert bool(p.same_exposure(img,base,after,cur))==(fault=="ok")
        assert not eye.inset_tip(img,f)
        assert not eye.confirmed_tip(img,f)
        assert not eye.clean(img,f)
        assert not eye.album.kinds


@pytest.mark.parametrize("fault", ["ok","different","missing","loose","unknown","uncertain","bar","unstable"])
def test_learn_exposure_is_transactional(fault):
    from vision import Eye
    p = play.ItemPlayer(NS(),log=None,home=None,say=lambda *_:None)
    p.eye = Eye()
    original=p.eye.album
    trial=p.eye.reader()
    original_names=getattr(p.eye,"_names")
    trial._names["only-in-trial"]=1
    base=Frame([Face(100*i,100,76,78, k) for i,k in enumerate([1,2,3,-1])],[])
    learned=Frame([replace(f,kind=i+1) for i,f in enumerate(base.faces)],[])
    checked=Frame([replace(f) for f in learned.faces],[])
    if fault=="different": learned.faces[0].kind=6
    if fault=="missing": learned.faces.pop()
    if fault=="loose": learned.loose.append(base.faces[0])
    if fault=="unknown": learned.faces[-1].kind=-1
    if fault=="uncertain": learned.faces[-1].sure=False
    if fault=="bar": learned.bar.append(base.faces[0])
    if fault=="unstable": checked.faces[-1].sure=False
    trial.look=Mock(side_effect=[learned,checked])
    p.eye.reader=Mock(return_value=trial)
    assert (p.learn_exposure(None,base) is checked)==(fault=="ok")
    assert p.eye.album is (trial.album if fault=="ok" else original)
    assert "only-in-trial" not in original_names


def icon_bank():
    # Separate colour and shape cues throughout the template, including
    # light paper. No saved game assets or phone connection.
    bank=np.full((4,40,40,3),240,dtype=np.int16)
    for tile,color in zip(bank,((204,52,41),(28,190,140),(45,61,208),(130,50,134))):
        tile[9:31,9:31] = color
    return bank


@pytest.mark.parametrize("fault", ["ok","blind","duplicate","absence","wrong","half","corner","narrow","none"])
def test_independent_ink_evidence(fault):
    from tray_motion import _read_icon
    from vision import CORE
    templates=icon_bank()[(slice(None),*CORE)]
    patch=templates[0].copy()
    patch[6:12,7:14]=(180,244,70)
    if fault=="blind": patch[:]=210
    if fault=="duplicate": templates[1]=templates[0]
    if fault=="absence": templates=templates[1:]
    if fault=="wrong": patch=templates[1].copy()
    if fault=="half": patch[:13]=templates[1,:13]
    if fault=="corner": patch[12:]=patch[:,13:]=238
    if fault=="narrow": patch[:,:11]=patch[:,15:]=190
    if fault=="none": templates=templates[:1]
    assert _read_icon(patch,templates)=={"ok":0,"wrong":1}.get(fault)


def shifted_scene():
    from vision import Grid
    p=play.ItemPlayer(NS(gentle=False,last_capture="stream",stream=NS(token=2)),
                      log=None,home=None,say=lambda *_:None)
    p.require_board=True
    p.slot_guard=object()
    p.eye.rail=(500.,50.)
    p.eye.grid=Grid(30,150,5,36,37)
    p.eye.bar=Face(27,508,46,47)
    p.eye.album.kinds=list(icon_bank())
    p.eye.album.whole=[True]*4
    p.eye.album.count=[4]*4
    p.eye.album.crop=lambda im,f,g:p.eye.album.kinds[1].copy()
    p.frame=Frame([Face(50*i+32,195,36,37,i) for i in range(6)],[])
    a,b,wood,color=tail_frames()
    p.learn_tray(wood)
    p.beat=p.at=.9
    p.tapped=.2
    p.settled=False
    p.world=NS(bar=[1,2,2])
    p.taken=[Face(105,300,36,37,3)]
    p.slots.click(.2,3,[3,3,1,2,2])
    p.clearing=[(3,.2)]
    p.last_landing=(3,.2,[1,2,2])
    p.landing_frame=(p.last_landing,(p.phone.stream,1),(3,3,3,1,2,2))
    # Move the three identical particle patterns on top of the survivors.
    for target,dx in ((a,0),(b,4)):
        target[500:565,175:]=color
        for i in range(3):
            for y in (520,535):
                for x in (36,52):
                    target[y:y+10,x+50*i+dx:x+50*i+dx+10]=(194,114,47)
    tray=[Face(27+i*50,508,46,47,k,fit=3.,sure=k>=0) for i,k in enumerate([-1,2,2])]
    return p,a,b,tray


@pytest.mark.parametrize("fault", ["ok","bad_landing","same_stamp","different_stream","changed_landing",
                                  "wrong_icon","known_conflict","missing","offset","wrong_bar","shaking",
                                  "board","partial","light","same","unseen","untrained","ambiguous","extra",
                                  "reserve","new_clearing","item","not_alive","wrong_phase","single","motion"])
def test_shift_needs_two_fresh_complete_receipts_and_matching_motion(fault):
    p,a,b,tray=shifted_scene()
    full=Frame([replace(f) for f in p.frame.faces],tray)
    p.eye.look=Mock(return_value=full)
    with patch("play.lit_playfield",return_value=True),patch("play.buttons",return_value=True) as buttons:
        result,prior=p.read_shift(a,tray,None)
        assert result is None and prior
        p.phone.stream.token+=1
        if fault=="bad_landing": p.last_landing=None
        if fault=="same_stamp": p.phone.stream.token-=1
        if fault=="different_stream": p.phone.stream=NS(token=5)
        if fault=="changed_landing": p.landing_frame=tuple(list(p.landing_frame))
        if fault=="wrong_icon": p.eye.album.crop=lambda *_:p.eye.album.kinds[0]
        if fault=="known_conflict": tray[1].kind=0
        if fault=="missing": tray.pop()
        if fault=="offset": tray[0].x+=6
        if fault=="wrong_bar": full.bar=tray[1:]
        if fault=="shaking": b[200:300,50:200]=127
        if fault=="board": full.faces.pop()
        if fault=="partial": tray[1].sure=False
        if fault=="light": buttons.return_value=False
        if fault=="same": b=a
        if fault=="unseen": p.eye.album.whole[1]=False
        if fault=="untrained": p.eye.album.count[1]=2
        if fault=="ambiguous": p.eye.album.kinds[0]=p.eye.album.kinds[1]
        if fault=="extra": b[510:548,177:222]=251
        if fault=="reserve": full.loose.append(p.frame.faces[0])
        if fault=="new_clearing": p.clearing.append((2,.36))
        if fault=="item": p.used=["移出"]
        if fault=="not_alive": p.beat=0.
        if fault=="wrong_phase": p.phone.last_capture="quartz"
        if fault=="single": prior=None
        if fault=="motion": b[501:561,129:174]=a[501:561,129:174]
        result,_=p.read_shift(b,tray,prior)
        assert bool(result)==(fault=="ok")
        if result: assert [f.kind for f in result.bar]==[1,2,2]
        assert tray[0].kind==-1 and not tray[0].sure

def test_concurrent_readers_share_only_warmup():
    from concurrent.futures import ThreadPoolExecutor
    from items import Reader
    seen=[]
    class FakeReader(Reader):
        _worker=None
        @staticmethod
        def _read(img):
            seen.append(img.shape)
            return [id(img)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        readers=list(pool.map(lambda _:FakeReader(),range(18)))
    img=np.zeros((78,49,3),np.uint8)
    for r in readers:
        assert r(img)==[id(img)]
    assert seen==[(64,64,3)]+[img.shape]*18
    assert len({id(r._warm) for r in readers})==1

@pytest.mark.parametrize("fault", ["four","five","line","already_safe","fixed","reserve","wrong_kind",
                                  "pending","used","pile","uncertain","no_history","adjacent","disabled",
                                  "taken","settled","limited","changed","not_same","partial","behind","pair","fog"])
def test_wait_precedes_only_a_complete_visible_set(live_pairs,fault):
    from copy import deepcopy
    p,fs,s,a,ph=live_pairs
    p.settled=False
    base=[1,1,2]
    if fault=="five": base.append(0)
    prior=3
    if fault=="already_safe":
        base=[1,1,2,3]
        prior=0
    p.taken=[Face(460,680,79,81,prior)]
    p.slots.click(.2,prior,base)
    s.bar=p.world.bar=base+[prior]
    if fault=="line": a.line=[0,1,2]
    if fault=="fixed": a.options[0].route_moves=1
    if fault=="reserve": s.out=[0,1]
    if fault=="wrong_kind": a.line=[0,3]
    if fault=="pending": p.pending=[(fs[4],False)]
    if fault=="used": p.used=["移出"]
    if fault=="pile": s.tiles[1].pile=10
    if fault=="uncertain": fs[2].sure=False
    if fault=="no_history": p.slots.hits.clear()
    if fault=="adjacent": fs[2].x=fs[1].x+5
    if fault=="disabled": p.chain_enabled=False
    if fault=="taken": p.taken[0].sure=False
    if fault=="settled": p.settled=True
    if fault=="limited": p.rhythm.cap=2
    if fault=="changed": s.bar=[1,1,2,4]
    if fault=="not_same": a.line=[3]
    if fault=="pair": p.opened=lambda *_:[NS(kind=1)]
    if fault=="fog": p.opened=lambda *_:[NS(kind=-1)]
    if fault=="partial": a.options=a.options[:2]
    if fault=="behind": s.tiles[1].lit=False
    saved=deepcopy((s,a,p.frame,p.world.bar,p.slots.hits))
    assert p.wait_for_set(s,fs,a)==(fault in ("four","five","line"))
    assert saved==(s,a,p.frame,p.world.bar,p.slots.hits)
    ph.m.post_click.assert_not_called()

def test_non_overlapping_phases_account_for_whole_clock():
    from verification.stream_timing import time_parts
    root=Path(__file__).parents[1]/"verification"/"field-timing"
    for path in sorted(root.glob("*/*.json")):
        side=json.loads(path.read_bytes())
        parts=time_parts(side)
        assert min(parts.values())>=0
        assert sum(parts.values())==pytest.approx(side["duration_ms"],abs=.01)
        if "4405501de940-02" in path.name:
            assert parts=={"start_to_first":1422.058,"last_to_end":1647.039,
                           "to_observation":55483.905,"plan_to_contact":18556.454,
                           "within_group":3557.026,"items":15748.905,"to_next_plan":83105.672}
    assert time_parts(dict(sent=[],duration_ms=420))=={"no_contact":420}
    # Duplicate and overlapping item windows may only be subtracted once.
    side=dict(sent=[(1,20),(5,300)],observed=[(1,35)],plans=[(2,0,50),(3,0,80),(5,1,290)],
              items=[(2,0,130,"applied","A"),(3,0,145,"applied","B")],duration_ms=330)
    parts=time_parts(side)
    assert parts["items"]==95 and sum(parts.values())==330
    side.update(observed=[])
    assert time_parts(side)["unclassified"]==280

def accepted_prefix(live_pairs, *, before=(0,0,2,3,4,4), fault=None):
    """Exercise the watch observation hook, accept and guarded_line on a fixed board."""
    p,fs,s,a,ph = live_pairs
    p.review_mode = "off"
    p.world.bar = list(before)
    p.steps = 20
    p.world.take = Mock()
    p.world.see = Mock()
    p.eye.below = Mock(return_value=([],{}))
    p.eye.fog = []
    p.dims = []
    p.pile_cells.clear()
    p.eye._name = lambda img,f: f.kind
    p.eye.clean = lambda img,f: True
    p.covered_up = lambda img:False
    p.trace = Mock()
    p.trace.measure.side_effect=lambda key,fn,*args,**kwargs:fn(*args,**kwargs)
    p.say = lambda *_:None
    p.estimate_at = None
    sent = [(fs[0],False)]
    p.press_checked = Mock(return_value=sent)
    assert p.press(sent,p.canvas)==sent
    del p.press_checked
    assert p.source_anchor
    p.pending = sent
    p.tapped = ph.clock()-.2
    p.taken = [fs[0]]
    p.looks = [p.canvas[p.inside(fs[0])].copy()]
    p.hits = [p.tapped]
    p.slots.click(p.tapped-.04,0,p.world.bar)
    if before.count(0)==2:
        p.clearing = [(0,p.tapped-.05)]
    p.fading = set()
    p.canvas = p.canvas.copy()
    p.canvas[p.inside(fs[0])] ^= np.uint8(255)
    clear = Frame(fs[1:],[])
    p.eye.look = lambda img,**kw:clear
    p.source_proof = None
    ph.stream.token = 10
    ph.last_capture = 'stream'
    ph.stream.current.return_value = True
    stamp = p.tapped+.1
    p.at = p.beat = stamp
    img = p.canvas.copy()
    raw = Frame(fs[1:], [replace(fs[0],kind=k) for k in before])
    old = img.copy()
    if fault!="frozen": old[900:909,432:441] ^= np.uint8(150)
    origins = [(stamp-.02,ph.stream,9,old,raw),(stamp,ph.stream,10,img,raw)]
    if fault=="one": origins = origins[-1:]
    if fault=="repeated": origins[0] = (stamp-.02,ph.stream,10,old,raw)
    if fault=="earlier": origins[0] = (p.tapped-.02,ph.stream,9,old,raw)
    if fault=="switch": ph.stream = Mock(token=10)
    if fault=="raw": raw.faces = fs
    if fault=="unknown": raw.bar = [replace(fs[0],kind=31)]
    if fault=="loose": raw.loose = [fs[0]]
    if fault=="missing": clear.faces = clear.faces[1:]
    if fault=="pile": p.pile_cells = {p.eye.cell(fs[0])}
    if fault=="history": p.slots.hits[0][2].append(3)
    if fault=="different": img = img.copy()
    if fault=="shifted": p.source_anchor[-1][0][0].x += 12
    if fault=="prior": p.source_anchor = None
    if fault=="hold": p.covered_up = lambda img:True
    with patch("play.buttons",return_value=True), patch("play.lit_playfield",return_value=True):
        assert p.left(old,img)
        p.confirmed_canvas = p.canvas,p.eye.album.version,clear
        p.on_source_left(sent,origins,clear,old,img)
        p.accept(p.canvas,sent,"看清")
    assert p.world.take.call_count==1 and p.steps==21
    s.tiles[0] = replace(s.tiles[0],lit=False)
    s.bar = p.world.bar.copy()
    return p,fs,s,a,ph


@pytest.mark.parametrize("fault", ["one","repeated","earlier","switch","frozen","raw","unknown",
                                  "loose","missing","pile","history","different","shifted","prior","hold"])
def test_reject_insufficient_source_evidence(live_pairs,fault):
    p,_,_,_,ph = accepted_prefix(live_pairs,fault=fault)
    assert not p.source_ready() and p.crowding()==[0]
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("fault",["ok","frame","step","bar","stream","history","gentle","used",
                                  "limit","balk","target","stale","foreign","occlusion","repeat","owner"])
def test_source_credit_cannot_move_to_another_target(live_pairs,fault):
    p,fs,s,a,ph = accepted_prefix(live_pairs)
    assert p.source_ready() and not p.settled and p.clearing and p.crowding()==[]
    assert p.window()==([2,3,4,4],[])
    assert len(p.slots.hits)==len(p.taken)==1
    # Three new independent ones at 4 + 3 are legal only as a full set.
    a = replace(a,line=[3,4,5])
    assert p.source_head(s,fs,a)
    line,_,status = p.guarded_line(a,fs,s)
    assert status=="keep" and [f.kind for f,_ in line]==[1]*3
    if fault=="frame": p.frame=replace(p.frame)
    if fault=="step": p.steps+=1
    if fault=="bar": p.world.bar.append(6)
    if fault=="stream": ph.stream=Mock(token=11,age_ms=4)
    if fault=="history": p.slots.hits.clear()
    if fault=="gentle": ph.gentle=True
    if fault=="used": p.used=["移出"]
    if fault=="limit": p.hurried=9
    if fault=="balk": p.balked=1
    if fault=="target": line[0] = (replace(line[0][0]),False)
    if fault=="owner": p.source_plan=None
    if fault=="foreign": p.frame.bar=[replace(fs[0],kind=31)]
    if fault=="stale": ph.stream.current.return_value=False
    if fault=="occlusion": p.covered_up=lambda _:True
    def grab(**kwargs):
        if fault!="repeat": ph.stream.token+=1
        return p.canvas.copy()
    ph.stream.read.side_effect=grab
    with patch("play.buttons",return_value=True),patch("play.lit_playfield",return_value=True), \
         patch("player.lit_playfield",return_value=True):
        got = p.press(line, p.canvas)
    assert len(got)==ph.m.post_click.call_count==(3 if fault=="ok" else 0)
    assert p.world.bar==([2,3,4,4,6] if fault=="bar" else [2,3,4,4])
    assert not p.source_plan and p.dispatch_receipt is None
    assert p.press(line,p.canvas)==[]


@pytest.mark.parametrize("before,good,bad",[
    ((1,2,2,3),1,4), ((1,1,2,3,4),3,6), ((1,1,2,2,4),6,7)])
def test_logical_fifth_and_sixth_still_need_legal_head(live_pairs,before,good,bad):
    p,fs,s,a,ph = accepted_prefix(live_pairs,before=before)
    assert p.source_ready()
    assert p.source_head(s,fs,replace(a,line=[good]))
    if len(before)==5:
        assert not p.source_head(s,fs,replace(a,line=[bad]))
    assert not p.source_head(s,fs,replace(a,line=[]))
    assert not p.source_head(s,fs,replace(a,line=[-1]))
    p.pile_cells = {p.eye.cell(fs[good])}
    assert not p.source_head(s,fs,replace(a,line=[good]))
    p.agree(p.canvas,Frame(p.frame.faces,[]))
    assert not p.source_ready() and not p.source_enabled
    ph.m.post_click.assert_not_called()

@pytest.mark.parametrize("fault",["ok","label","unknown","still","frozen","order","other","up","extra",
                                  "weak","scale","too_late","same_place","reserve","reverse","lateral"])
def test_motion_requires_accepted_identity_and_two_views(fault):
    from tray_motion import moving_only
    stream = object()
    src = Face(321,440,77,79,5,fit=3.3)
    f = replace(src,x=412,y=835)
    g = replace(f,x=406,y=865)
    a = np.zeros((1594,726,3),np.uint8)
    b = a.copy()
    b[860:938,408:480] = 220
    if fault=="label": f.kind=8
    if fault=="unknown": g.kind=-1
    if fault=="still": g=replace(f)
    if fault=="frozen": b=a.copy()
    if fault=="up": src.y=880
    if fault=="reverse": f,g=g,f
    if fault=="lateral": g=replace(f,x=f.x+15)
    if fault=="weak": f.fit=2
    if fault=="scale": f.w=40
    if fault=="reserve": g.sure=False
    old = (1.0,stream,33,a,Frame([],[],[f]))
    new = (1.5 if fault=='too_late' else 1.02,object() if fault=='other' else stream,
           33 if fault=='order' else 34,b,Frame([f] if fault=='same_place' else [],[],
                                         [g,replace(g,x=466)] if fault=='extra' else [g]))
    assert moving_only(old,new,[src],(1281,89))==(fault=="ok")


@pytest.mark.parametrize("fault",["ok","unread","other","same","moved","weak","first","second","more","unsteady"])
def test_stack_reveal_needs_two_shifted_readings(live_pairs,fault):
    p,fs,s,a,ph = live_pairs
    src = fs[0]
    o = replace(src,x=src.x+10,kind=3)
    p.eye.cell = lambda f:(round(f.x/10),round(f.y/10))
    if fault=="unread": o.kind=-1
    if fault=="other": o.y+=10
    if fault=="same": o.kind=src.kind
    if fault=="weak": o.fit=2.5
    if fault=="moved": o.x+=10
    clear = Frame([o,src] if fault=="more" else [o],[])
    first = (1.,ph.stream,10,p.canvas,Frame([],[]) if fault=="first" else Frame([o],[]))
    img = p.canvas.copy()
    if fault=="unsteady": img[p.inside(o)] ^= np.uint8(255)
    second = (1.02,ph.stream,11,img,Frame([],[]) if fault=="second" else Frame([o],[]))
    assert p.shifted_top(src,clear,first,second)==(fault=="ok")

@pytest.mark.parametrize("fault",["ok","covered","no_motion","target","identity","late","item",
                                  "step","rail","stale","used","recovery","stream","pending"])
def test_only_tray_checks_every_target(live_pairs,fault):
    p,fs,_,_,ph = live_pairs
    p.steps = 12
    p.world.held = None
    p.eye.rail=(1281.,89.)
    p.canvas = np.zeros((1594,726,3),np.uint8)
    p.source_anchor = ph.stream,p.steps,p.frame,(),0,((fs[0],fs[0].kind,fs[0].center),)
    p.tapped=ph.clock()-.20
    p.eye._name = lambda img,f:1 if fault=="identity" else f.kind
    p.eye.clean = lambda *args:True
    img=p.canvas.copy()
    if fault!="no_motion": img[1280:1360]=167
    if fault=="covered": img[280:480]=255
    if fault=="target": img[p.inside(fs[0])]=233
    if fault=="item": p.world.buried=[(fs[2],4)]
    if fault=="late": p.tapped-=2
    if fault=="step": p.steps+=1
    if fault=="rail": p.eye.rail=(300.,88.)
    if fault=="stale": ph.stream.current.return_value=False
    if fault=="used": p.used=["撤回"]
    if fault=="recovery": p.recovery_left=2
    if fault=="stream": ph.stream=Mock()
    if fault=="pending": p.pending=[(fs[1],False)]
    sample=NS(stream=ph.stream,token=12,img=img)
    with patch("play.buttons",return_value=True):
        assert bool(p.tray_effect(img,sample,fs[0],False))==(fault=="ok")
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("before,upcoming,permitted",[
    ([1,1,2,3,3], [1,2], True),
    ([1,2,3,4], [1,1,2], True),
    ([1,2,3,4], [1,1,2,2], True),
    ([1,1,2,2,3], [1,2,3,3], True),
    ([1,2,3], [4,4,4,5,5,5], False),
    ([0,1,2,3], [4,4,3], False),
    ([0,1,2,3,4],[5],False),
    ([1,1,1],[2],False),
    ([1],[-1],False),
    ([],[0]*7,False),
    ([],[],False),
    ([],[1,2,3,1,2,3],True),
])
def test_immediate_triples_bound_all_dropped_subsets(before,upcoming,permitted):
    from itertools import permutations
    from field_policy import bounded_group
    assert bounded_group(before,upcoming)==permitted
    if permitted:
        for order in set(permutations(upcoming)):
            bar = list(before)
            for k in order:
                if len(bar)==6:
                    assert bar.count(k)==2
                bar.append(k)
                if bar.count(k)==3:
                    bar=[v for v in bar if v!=k]
                assert len(bar)<=6 and len(set(bar))<6


@pytest.mark.parametrize("risk",["ok","used","slow","stale","other","disabled","guard","repeat","flying"])
def test_only_the_ordered_visible_solver_line_gets_the_bound(live_pairs,risk):
    p,fs,s,a,ph = live_pairs
    s.bar=p.world.bar=[0,1,2,3]
    a=replace(a,line=[0,1,3,4])
    if risk=="used":p.used=["移出"]
    if risk=="slow":p.short_taps=False
    if risk=="disabled":p.source_enabled=False
    if risk=="repeat":a.line[2]=1
    if risk=="guard":p.guard_next=True
    if risk=="flying":p.clearing=[(7,1.)]
    line,_,status=p.guarded_line(a,fs,s)
    if risk in ("ok","stale","other"):
        assert status=="keep" and len(line)==4 and p.burst(line,False)==4
        assert [fs.index(f) for f,_ in line]==a.line
        if risk=="stale": p.source_enabled=False
        elif risk=="other": line[2]=(fs[5],False)
        if risk!="ok":assert p.press(line,p.canvas)==[]
    else:
        assert len(line)<4
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("fault",["ok","motion","changed","bright","no_new","weak","old","short","different","item","blind"])
def test_new_layer_must_be_positively_seen(live_pairs,fault):
    from vision import Dim
    p,fs,s,a,ph = live_pairs
    f=fs[0]
    o=replace(f,x=f.x+40,y=f.y-40,kind=0)
    p.eye.cell=lambda t:(int((t.x-f.x)/10)+36,int((t.y-f.y)/10)+20)
    p.eye.grid=NS(pixel=lambda x,y:(x*10,y*10))
    p.box=lambda *args:np.s_[300:400,30:250]
    p.pending=[(f,False)]
    old=Dim(32,20,2,.47,0)
    p.dims=[Dim(40,16,0,.72,0),old,Dim(36,16,7,.225,2)]
    if fault=="old":p.dims.pop()
    if fault=="item":p.used=["移出"]
    if fault=="blind":p.pile_cells.add((36,20))
    underneath=[Dim(36,16,7,.475,0),Dim(32,20,2,.66,1)]
    if fault=="changed": underneath[0].kind=13
    if fault=="bright":underneath[1].depth=0
    if fault=="weak":underneath[1].seen=.33
    p.eye.reader=Mock(return_value=NS(below=Mock(return_value=(underneath,{}))))
    shown=Frame([o,*fs[1:]],[])
    if fault=="no_new": shown=Frame(fs[1:],[])
    p._origin_frames=[(1.+.024*j,ph.stream,j+1,p.canvas.copy(),shown)for j in range(3)]
    if fault=="motion": p._origin_frames[0][3][320:400,70:190] ^= np.uint8(255)
    if fault=="short": p._origin_frames.pop()
    if fault=="different": ph.stream=Mock()
    assert p.still_covered([old],shown)==(fault=="ok")
    assert p.eye.reader.call_count<=1
    if fault=="ok":
        assert not p.still_covered([old],shown)
        assert p.eye.reader.call_count==1
    ph.m.post_click.assert_not_called()


def test_only_interchangeable_additions_can_dodge_flights():
    from field_policy import below_flight, order_extras
    row=[Face(325,838,77,79,7),Face(408,838,77,79,7),Face(408,921,77,79,7)]
    assert below_flight(row[1],row[2]) and not below_flight(row[2],row[1])
    assert not below_flight(row[0],row[2])
    assert order_extras(row,[0],(1,2))==(2,1)
    assert order_extras(row,[0,1],(2,))==(2,)
    row[2].kind=8
    assert order_extras(row,[0],(1,2))==(1,2)


@pytest.mark.parametrize("risk",["ok","token","switch","unchanged","moving","frozen","later","blocked"])
def test_wait_for_lower_target_to_reappear(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    src,tgt = fs[0],fs[6]
    first = p.canvas.copy()
    if risk!="unchanged":first[p.inside(src)] ^= np.uint8(255)
    last = first.copy()
    if risk!="frozen":last[100:119] ^= np.uint8(255)
    if risk=="moving":last[p.inside(src)] ^= np.uint8(150)
    if risk=="blocked":first[p.inside(tgt)] ^= np.uint8(255)
    prior=NS(stream=ph.stream, token=12, img=first,at=1.)
    sample=NS(stream=object() if risk=="switch" else ph.stream,token=12 if risk=="token" else 13,
              img=last,at=1.22 if risk=="later" else 1.017)
    assert not p.lane_clear(tgt,None,sample,[src])
    assert p.lane_clear(tgt,prior,sample,[src])==(risk=="ok")
    ph.m.post_click.assert_not_called()


def test_single_loss_recovers_observations_but_retains_pacing(live_pairs):
    p,fs,s,a,ph=live_pairs
    p.steps=12
    p.world.bar=[]
    p.frame.bar=[]
    p.brisk.append(True)
    p.cool_down("漏点")
    def step(expected):
        p.steps+=1
        p.recover_taps("点中",[(fs[1],False)],[(fs[1],False)],expected)
    step([])
    assert not p.rolling() and p.recovered_stream is None
    step([2])
    step([])
    assert not p.rolling()
    step([])
    assert p.rolling() and p.recovered_stream is ph.stream
    assert list(p.brisk)==[True]
    ph.stream=Mock()
    assert not p.rolling()
    p.brisk.append(True)
    p.cool_down("漏点")
    assert p.recovery_left==4 and not p.rolling() and p.recovered_stream is None
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("risk",["ok","hidden","fog","held","unranked","mixed","pile","estimate","unknown","used"])
def test_fixed_winning_line_only_on_known_board(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    a.options[0].route_moves=0
    a.line=[0,3,6]
    a.left=len(s.tiles)
    if risk=="hidden": s.hidden=-1
    if risk=="fog": s.fog=[(5,5)]
    if risk=="held": s.held=4
    if risk=="unranked": a.options[0].route_moves=-1
    if risk=="mixed": s.mixed=True
    if risk=="pile": s.tiles[7].pile=2
    if risk=="estimate": a.left+=4
    if risk=="unknown": s.tiles[7].kind=-1
    if risk=="used": p.used=["移出"]
    p.guarded_line(a,fs,s)
    assert bool(p.known_route)==(risk=="ok")
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("fault",["ok","reordered","verdict","conflict","intervening"])
def test_next_physical_accept_reconciles_previous_source(live_pairs,fault):
    p,fs,s,a,ph = accepted_prefix(live_pairs)
    assert p.source_ready()
    if fault=="intervening":
        p.receipt=None
    sent = [(fs[3],False)]
    row = [2,3,4,4,1]
    if fault in {"conflict","intervening"}: row[0]=6
    if fault=="reordered": row.reverse()
    after = Frame([f for f in p.frame.faces if f is not fs[3]],
                  [replace(fs[0],kind=k) for k in row])
    p.study = Mock(return_value=(p.canvas,after))
    p.keep = Mock()
    p.pending = sent
    p.accept(p.canvas,sent,"有出入" if fault=="verdict" else "点中")
    assert p.source_enabled == (fault in {"ok","reordered"})
    assert p.receipt is None and p.settled and p.world.bar==row and not p.source_unchecked
    assert sum(c.args[0]=="source_disagreement" for c in p.trace.event.call_args_list)==int(not p.source_enabled)
    ph.m.post_click.assert_not_called()

@pytest.mark.parametrize("risk",["ok","strong","old","no_anchor","stream","repeat","frozen","blocked",
                                  "wrong","short","late","weak","depth","dirty","drift","loose","fog",
                                  "remote","double","dark","above","single"])
def test_partial_reveal_requires_independent_complete_views(live_pairs,risk):
    from vision import Dim
    p,fs,s,a,ph=live_pairs
    src=fs[0]
    f=replace(src,x=src.x+40,y=src.y+40)
    p.eye.cell=lambda t:(round((t.x-src.x)/10)+12,round((t.y-src.y)/10)+12)
    p.eye.fog=[(18,18)] if risk=="fog" else [(1,1)] if risk=="remote" else []
    p.box=lambda *args:np.s_[394:484,78:166]
    p.eye.clean=lambda *args:risk!="dirty"
    p.eye._name=lambda _,o:6 if risk=="wrong" else o.kind
    p.pending=[(src,False)]
    p.frame=Frame([src],[])
    p.tapped=.95 if risk!="old" else 1.017
    p.source_anchor=None if risk=="no_anchor" else (ph.stream,p.steps,p.frame,(),0,((src,src.kind,src.center),))
    p.dims=[Dim(16,16,0,.31 if risk=="weak" else .63 if risk=="strong" else .35,int(risk=="depth"))]
    if risk in ("double","dark","above","single"):
        p.dims[0]=Dim(16,16,0,.41,3 if risk=="above" else 2)
        if risk!="single":
            src2=replace(src,x=src.x+80,y=src.y+80,kind=4)
            p.frame.faces.append(src2)
            p.pending.append((src2,False))
        if risk=="dark":p.dims.append(Dim(12,16,1,.52,2))
    p._origin_frames=[]
    for i in range(3 if risk=="short" else 4):
        raw=p.canvas.copy()
        if risk!="frozen": raw[6:21]=i
        if risk=="blocked" and i==0: raw[p.inside(f)] ^= np.uint8(255)
        view=Frame([replace(f,x=f.x+10 if risk=="drift" and i==1 else f.x)],[],
                   [replace(f,x=f.x+12)] if risk=="loose" else [])
        token=i if risk=="repeat" and i==2 else i+1
        stamp=1.+.021*i+(.11 if risk=="late" and i==3 else 0)
        p._origin_frames.append((stamp,ph.stream,token,raw,view))
    if risk=="stream": ph.stream=Mock()
    assert p.confirmed_reveal(f,Frame([f],[]))==(risk in ("ok","strong","remote","double"))
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("risk",["ok","fixed","wrong","used","taken","history","target","stream",
                                  "bar","step","frame","reused","reserve","unranked","pile"])
def test_tray_exception_bound_to_the_executing_prefix(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    p.linking=True
    p.complete_sets=risk not in {"fixed","unranked"}
    p.known_route=risk=="fixed"
    p.source_anchor=(ph.stream,p.steps,p.frame,(),0,tuple((o,o.kind,o.center) for o in fs[:4]))
    p.taken=fs[:3]
    p.pending=[(o,False) for o in p.taken]
    p.clearing=[(0,0.)]
    f=fs[3]
    if risk=="wrong":f=fs[4]
    if risk=="used":p.item_replanned=True
    if risk=="taken":p.taken=p.taken[:2]
    if risk=="history":p.taken[1]=fs[2]
    if risk=="target":f.x+=12
    if risk=="stream":ph.stream=Mock()
    if risk=="bar":p.world.bar=[1]
    if risk=="step":p.steps+=1
    if risk=="frame":p.frame=replace(p.frame)
    if risk=="reused":f=fs[2]
    if risk=="reserve":p.pending[0]=(fs[0],True)
    if risk=="pile":p.pile_cells.add(p.eye.cell(f))
    assert p.anchored_target(f)==(risk in {"ok","fixed"})
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("risk",["edge","gone","repeat","never","identity","different","dim","changed","invalid"])
def test_interrupted_set_observes_again_without_a_click(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    p.linking=p.complete_sets=True
    p.source_anchor=(ph.stream,p.steps,p.frame,(),0,tuple((o,o.kind,o.center) for o in fs[:3]))
    p.pending=[(fs[0],False)]
    p.taken=[fs[0]]
    f=fs[1]
    prior=p.canvas.copy()
    fresh=p.canvas.copy()
    if risk in {"gone","changed"}:prior[p.inside(f)] ^= np.uint8(255)
    if risk=="changed":fresh[p.inside(f)] ^= np.uint8(255)
    def sample(**kw):
        i=ph.sample_tile.call_count
        return NS(img=prior if i==1 else fresh,stream=object() if risk=="different" and i>1 else ph.stream,
                  token=22 if risk=="repeat" else i+21,at=i*.016,age=2.,duration=.01)
    ph.sample_tile=Mock(side_effect=sample)
    p.eye._name=lambda img,t:99 if risk=="identity" else t.kind
    p.eye.clean=lambda img,t:img is p.canvas or (img is fresh and risk!="never")
    p.eye.confirmed_tip=lambda *_:False
    ph.usable=lambda s,**kw:s.stream is ph.stream and risk!="invalid"
    p.shoot=Mock(return_value=p.canvas)
    with patch("play.buttons",return_value=risk!="dim"),patch("play.lit_playfield",return_value=True):
        img,now,live=p.read_tile(f,False)
    assert bool(live)==(risk in {"edge","gone"})
    if live: assert img is fresh and live.token==23 and len(now.faces)==1
    assert ph.sample_tile.call_count<=12
    ph.m.post_click.assert_not_called()

@pytest.mark.parametrize("risk",["ok","reserve","covered","stays","frozen","changed","newstream","order",
                                  "tray","unknown","limit","time","veto","partial"])
def test_watching_for_new_origin_evidence_never_reissues(live_pairs,risk):
    """Run watch, source binding, accept and receipt validation using a fake live stream."""
    p,fs,s,a,ph=live_pairs
    p.review_mode="off"
    p.steps=12
    p.estimate_at=None
    p.world.bar=[]
    p.world.take=p.world.see=Mock()
    p.world.held=None
    p.eye.fog=[]
    p.pile_cells.clear()
    p.dims=[]
    p.trace=Mock()
    p.trace.measure.side_effect=lambda key,fn,*args,**kwargs:fn(*args,**kwargs)
    p.calm=lambda *_:False
    p.live=lambda:True
    p.strays=lambda *_:False
    p.tapped=0.
    p.taken=[fs[0]]
    p.pending=[(fs[0],False)]
    p.looks=[p.canvas[p.inside(fs[0])].copy()]
    p.hits=[0.]
    p.slots.click(0.,0,[])
    p.source_anchor=ph.stream,p.steps,p.frame,(),0,((fs[0],0,fs[0].center),)
    if risk=="limit":p.hurried=8
    stream=ph.stream
    stream.token=7
    ph.last_capture="stream"
    clear=Frame(fs[1:],[])
    p.eye.look=Mock(return_value=clear)
    n=[0]
    ph.clock=lambda:n[0]*.021
    def read(delay):
        n[0]+=1
        assert n[0]<=16
        if risk=="newstream" and n[0]==3:ph.stream=Mock(token=12)
        if not (risk=="order" and n[0]==3):ph.stream.token+=1
        p.at=ph.clock()
        img=p.canvas.copy()
        img[p.inside(fs[0])] ^= np.uint8(255)
        img[15:32]=n[0] if risk!="frozen" else 0
        return img
    def glance(img):
        row=[replace(fs[0],kind=18)] if risk=="tray" else []
        extra=(risk in {"stays","time"} or n[0]<=2 and risk not in {"ok","covered","frozen","tray","veto"})
        return Frame(fs if risk=="changed" and n[0]==3 else fs[1:],row,[replace(fs[0],y=660,kind=-1)] if extra else [])
    p.glance=glance
    p.next_animation=read
    p.covered_up=lambda img:risk=="covered" and n[0]<=2
    p.only_tray=lambda _:False
    p.moving_only=lambda *_:False
    if risk=="partial":p.source_anchor=(*p.source_anchor[:-1],())
    if risk=="unknown":p.known_route=False
    if risk=="time":p.hurried=8
    with patch("play.buttons",return_value=risk!="veto"),patch("play.lit_playfield",return_value=True):
        verdict,img,went=p.watch(p.pending,quick=True)
        assert verdict=="看清" and len(went)==1 and img is p.canvas
        p.accept(img,went,verdict)
    assert p.steps==13 and p.world.bar==[0]
    assert bool(p.source_ready())==(risk in {"ok","reserve","covered","changed","unknown"})
    if risk=="stays": assert 10<=n[0]<=12
    if risk in ("reserve","covered"): assert n[0]>=3
    if risk=="changed": assert n[0]>=5
    if risk in ("time","limit","ok","frozen","veto","partial"): assert n[0]==2
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize('risk',["ok","three","two","last","held","partial","blind","fog","unknown","wrong",
                                 "off","more","less","uncertain","scramble","unbalanced","mixed","order",
                                 "tool","reservation","weak","pile","incomplete","shadow","replanned"])
def test_balanced_final_prefix_keeps_last_tile_independent(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    ids=[0,3,1,4]
    start=[0,1]
    if risk=="three": ids,start=[0,1,2],[]
    if risk=="two": ids,start=[0,1],[0]
    if risk=="last": ids,start=[0],[0,0]
    n=len(ids)
    faces=[fs[i] for i in ids]
    s.tiles=[s.tiles[i] for i in ids]
    p.world.bar=s.bar=start
    p.world.held=None
    p.frame=Frame(faces,[])
    p.pile_cells.clear()
    p.eye.fog=[]
    p.dims=[]
    a.line=list(range(n))
    a.left=n
    a.options=a.options[:n]
    a.options[0].route_moves=0
    if risk=="held":s.held=2
    if risk=="partial":faces[1].whole=False
    if risk=="blind":s.hidden=-1
    if risk=="fog":s.fog=[(2,3)]
    if risk=="unknown":a.options[0].route_moves=-1
    if risk=="wrong":s.tiles[-1].kind=5
    if risk=="off":p.source_enabled=False
    if risk=="more":a.left+=3
    if risk=="less":a.line.pop()
    if risk=="uncertain":faces[-1].sure=False
    if risk=="scramble":p.used=["打乱"]
    if risk=="unbalanced":p.world.bar=s.bar=[0,4]
    if risk=="mixed":s.mixed=True
    if risk=="order":a.line[2]=1
    if risk=="tool":a.options[0].route_moves=1
    if risk=="reservation":s.out=[0,0,1]
    if risk=="weak":faces[1].fit=3.0
    if risk=="pile":s.tiles[1].pile=3
    if risk=="incomplete":s.tiles[1].lit=False
    if risk=="shadow":p.dims=[NS(col=1,row=3)]
    if risk=="replanned":p.item_replanned=True
    line,_,_=p.guarded_line(a,faces,s)
    if risk in ("ok","three"):
        assert line==[(f,False)for f in faces[:-1]]
        assert p.burst(line,False)==n-1 and p.known_route
    else:
        assert len(line)<=1 and not p.known_route
    if risk=="last":
        assert not p.source_ready() and not p.rolling(allow_tail=True)
        assert not p.video_ready()
    ph.m.post_click.assert_not_called()

def test_diagonal_pass_orders_only_the_extra_faces():
    from field_policy import approaching, order_extras
    def card(x,y,k):
        return Face(x-38.5,y-39.5,77,79,k,fit=3.3)
    cards=[card(363,y,3) for y in (752,669,585)]
    cards.extend(card(x,y,8) for x,y in [(280,960),(196,960),(280,877)])
    sprite=card(326,836,3)
    assert approaching(cards[0],sprite,cards[3])
    assert not approaching(cards[0],sprite,cards[4])
    assert not approaching(cards[0],cards[0],cards[3])
    assert not approaching(cards[0],replace(sprite,kind=1),cards[3])
    assert not approaching(cards[0],replace(sprite,y=1050),cards[3])
    assert order_extras(cards,[0,1,2],(3,4,5),rail=(363,1337,89))==(4,3,5)
    assert order_extras(cards,[0,1,2,3],(4,5),rail=(363,1337,89))==(4,5)


@pytest.mark.parametrize("risk",["crosses","fixed","still","known","elapsed","no_entry","different",
                                "loose","early","label","obscured","repeat","fresh","attention"])
def test_upstream_uses_fresh_read_after_crossing(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    src=replace(fs[0],x=325,y=710)
    target=replace(fs[1],x=241,y=920)
    moving=replace(src,x=288,y=794)
    p.frame=Frame([src,target,*fs[2:]],[])
    if risk=="known":p.frame.faces.append(moving)
    p.linking=True
    p.complete_sets=risk!="fixed"
    p.known_route=risk=="fixed"
    p.taken=[src]
    p.pending=[(src,False)]
    p.source_anchor=(ph.stream,p.steps,p.frame,(),0,((src,src.kind,src.center),(target,target.kind,target.center)))
    ph.stream.token=12
    if risk!="no_entry":p.slots.click(.1 if risk=="elapsed" else .80,src.kind,[])
    if risk=="label":moving.kind=9
    p.eye.clean=lambda *_:True
    p.eye._name=lambda img,f:f.kind
    p.shoot=lambda:p.canvas
    p.eye.look=Mock()
    def sample(**kwargs):
        n=ph.sample_tile.call_count
        view=p.canvas.copy()
        if risk=="obscured" and n>1:view[p.inside(target)]^=np.uint8(255)
        return NS(img=view,stream=object() if risk=="different" and n>1 else ph.stream,
                  token=12 if risk=="repeat" else n+12,age=1.,at=1.+n*(.001 if risk=="early" else .021),
                  duration=.003)
    ph.sample_tile=Mock(side_effect=sample)
    ph.usable=lambda s,**kwargs:s.stream is ph.stream and risk!="attention"
    def visible(*args,**kwargs):
        sprite=[moving] if ph.sample_tile.call_count==1 or risk=="still" else []
        return Frame([target]+([] if risk=="loose" else sprite),[],sprite if risk=="loose" else [])
    p.eye.look.side_effect=visible
    with patch("play.buttons",return_value=True),patch("play.lit_playfield",return_value=True):
        img,seen,live=p.read_tile(target,False)
    if risk in {"known","no_entry","elapsed","label"}:
        assert live and ph.sample_tile.call_count==1
    elif risk in {"crosses","loose","fresh","fixed"}:
        assert live and ph.sample_tile.call_count>=5 and live.token>=17
    else:
        assert live is None and not seen.faces
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("source",[False,True])
@pytest.mark.parametrize("fault",["ok","stale","focus","repeat","different","covered","stream","time",
                                  "after","unreadable","moved","plan","guard","outside"])
def test_refresh_only_an_unsent_first_contact(live_pairs,source,fault):
    if source:
        p,fs,s,a,ph = accepted_prefix(live_pairs)
        a = replace(a,line=[3])
        line = p.guarded_line(a,fs,s)[0][:1]
        # Require a single original target even when a complete set exists.
        p.linked = ()
        assert line and p.source_ready()
    else:
        p,fs,s,a,ph = live_pairs
        p.trace = Mock()
        p.trace.measure.side_effect = lambda key,fn,*args,**kwargs: fn(*args,**kwargs)
        p.world.bar = [0,0]
        line = [(fs[0],False)]
    f = line[0][0]
    previous, prior = list(p.slots.hits), list(p.clearing)
    before = list(p.world.bar)
    p.scars = Mock(return_value=[])
    p.covered_up = lambda _:False
    original_stream = ph.stream
    n = 0

    def read(*_):
        nonlocal n
        n += 1
        img = p.canvas.copy()
        result = Frame(list(p.frame.faces),[])
        stamp = ph.clock()
        if fault=="time": stamp -= .5
        if n>1:
            if fault=="different": result.faces = [o for o in result.faces if o is not f]
            if fault=="covered": img[p.inside(f)] ^= np.uint8(250)
            if fault=="stream": ph.stream = Mock()
            if fault=="unreadable": return img,None,None
            if fault=="moved": f.x += 12
            if fault=="plan": p.steps += 1
            if fault=="guard": p.guard_next = True
        return img,result,play.TileSample(ph.stream,20 if fault=="repeat" else n+20,img,stamp,1.,.001)

    def usable(sample,*,latest=True,limit=24):
        assert not latest and limit==45 and sample.stream is original_stream
        return n>1 and fault!="stale"

    p.read_tile = read
    ph.usable = usable
    ph.size = p.canvas.shape[:2]
    if fault=="focus": ph._ready.side_effect=play.Halt("moved")
    if fault=="after": ph.m.post_click.side_effect=Stop("unknown")
    with patch("player.lit_playfield",return_value=True), patch("player.buttons",return_value=fault!="outside"):
        if fault in ("focus","after"):
            with pytest.raises(Stop):
                p.press(line,p.canvas)
        else:
            got=p.press(line,p.canvas)
            assert len(got)==int(fault=="ok")
    assert ph.m.post_click.call_count==int(fault in ("ok","after"))
    assert n==(1 if fault in ("focus","time") else 2)
    assert p.world.bar==before and p.slots.hits[:len(previous)]==previous
    if fault in ("ok","after"):
        assert p.slots.hits[-1][1:]==(f.kind,before)
        assert p.pending==line and len(p.taken)==len(previous)+1
        assert len(p.clearing)==len(prior)+int(before.count(f.kind)==2)
    else:
        assert p.slots.hits==previous and not p.pending and p.clearing==prior
    names = [c.args[0] for c in p.trace.event.call_args_list]
    assert names.count("tap_refreshed")==int(fault=="ok")
    if fault=="ok":
        assert names.count("sent")==1 and ph._ready.call_count==2
        assert all(ph.contact_timing[k]>=0 for k in ("permission_ms","focus_ms","pulse_ms"))



def test_refresh_never_retries_after_a_partial_group(live_pairs):
    p,fs,s,a,ph = live_pairs
    p.covered_up = lambda _:False
    p.scars = Mock(return_value=[])
    line = p.guarded_line(a,fs,s)[0]
    assert len(line)>1
    def read(*_):
        ph.stream.token += 1
        return p.canvas,p.frame,play.TileSample(ph.stream,ph.stream.token,p.canvas,ph.clock(),1.,.001)
    p.read_tile = Mock(side_effect=read)
    ph.usable = Mock(side_effect=[True,False])
    ph.size = p.canvas.shape[:2]
    with patch("player.lit_playfield",return_value=True):
        assert p.press(line,p.canvas)==line[:1]
    assert p.read_tile.call_count==2
    ph.m.post_click.assert_called_once()
    assert len(p.slots.hits)==len(p.taken)==1 and p.slots.hits[0][2]==[]
    assert len(p.source_anchor[-1])==1



@pytest.mark.parametrize("fault",["ok","shift","rename","unknown","missing","unsteady","clone"])
def test_neighbour_must_stay_fixed_before_teaching_or_accepting(tiles,fault):
    p,_,ph=tiles
    target=Face(408,671,77,79,4)
    other=Face(408,588,77,79,8)
    p.frame=Frame([other,target],[])
    p.pending=[(replace(target),False)]
    p.taken=[target]
    p.trace=Mock()
    p.trace.measure.side_effect=lambda _,fn,*a,**kw:fn(*a,**kw)
    p.opened=Mock(return_value=[])
    old=replace(other)
    if fault=="shift":old.y+=10.414
    if fault=="rename":old.kind=16
    if fault=="unknown":old.kind=-1
    if fault=="unsteady":old.sure=False
    now=Frame([] if fault=="missing" else [old],[])
    if fault=="clone":now.faces.append(replace(other,y=other.y+10.4))
    p.eye.look=Mock(return_value=now)
    p.eye.reader=Mock(side_effect=AssertionError("do not learn a moving neighbour"))
    for _ in range(2):
        assert (p.uncovered() is now)==(fault=="ok")
    if fault!="ok":
        p.trace.event.assert_called_once_with("neighbor_wait")
    p.eye.look.return_value=Frame([replace(other),Face(366,671,77,79,9)],[])
    assert p.uncovered() is p.eye.look.return_value
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("fault",["ok","change","shift","uncertain","lost","stray"])
def test_private_album_stays_private_on_neighbour_change(tiles,fault):
    p,_,ph=tiles
    target=Face(366,671,77,79,9)
    other=Face(408,546,77,79,7)
    new=Face(324,671,77,79,-1)
    p.frame=Frame([target,other],[])
    p.pending=[(target,False)]
    p.taken=[target]
    p.opened=Mock(return_value=[])
    p.eye.look=Mock(return_value=Frame([replace(other),new],[]))
    album = p.eye.album
    trial = p.eye.reader()
    learned = Frame([replace(other),replace(new,kind=14)],[])
    if fault=="change": learned.faces[0].kind=16
    if fault=="shift": learned.faces[0].y+=10.4
    if fault=="uncertain": learned.faces[1].sure=False
    if fault=="lost": learned.faces.pop(1)
    if fault=="stray": learned.faces.append(Face(81,571,77,79,31))
    trial.look=Mock(return_value=learned)
    p.eye.reader=Mock(return_value=trial)
    assert p.uncovered() is None
    assert (p.uncovered() is learned)==(fault=="ok")
    assert p.eye.album is (trial.album if fault=="ok" else album)
    trial.look.assert_called_once()
    ph.m.post_click.assert_not_called()
