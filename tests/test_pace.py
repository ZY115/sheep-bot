"""离线计时、状态卡和画面优化的等价性。无真实点击或镜像访问。"""
from dataclasses import asdict
import json
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import edges
from matchlog import MatchLog
from pace import breakdown, summarize_run
from panel import Motion, Panel, State, on_screen
from player import Player
from vision import Eye, Face, rings


def test_old_clock_overlap_does_not_double_count():
    rows = [
        dict(event="start",elapsed_ms=0),
        dict(event="request",decision=1,elapsed_ms=5),
        dict(event="frame",capture_ms=20,elapsed_ms=30),
        dict(event="answer",decision=1,compute_ms=30,elapsed_ms=35),
        dict(event="plan",decision=1,elapsed_ms=40),
        dict(event="attempt",elapsed_ms=42),
        dict(event="sent",elapsed_ms=49),
        dict(event="observed",elapsed_ms=75,verdict="看清"),
        dict(event="end",elapsed_ms=100),
    ]
    a=breakdown(rows)
    assert a["parts_ms"] == {"solver":10,"capture+solver":20,"tap":7,"other":63}
    assert a["plan_ms"]==35 and a["after_answer_ms"]==5 and a["watch_ms"]==26
    assert sum(a["parts_ms"].values())==100
    with pytest.raises(ValueError):
        breakdown(rows[:-1])


def test_new_clock_uses_measured_spans():
    rows=[dict(event="start",schema=2,elapsed_ms=0),
          dict(event="frame",backend="quartz",capture_ms=99,elapsed_ms=45,
               spans=[["capture",0,20],["vision",20,30],["wait",30,40]]),
          dict(event="answer",compute_ms=99,elapsed_ms=70,spans=[["solver",10,60]]),
          dict(event="end",elapsed_ms=80)]
    a=breakdown(rows)
    assert a["parts_ms"]=={"capture":10,"capture+solver":10,"solver+vision":10,"solver+wait":10,
                           "solver":20,"other":20}
    assert a["engines"]=={"quartz":1} and sum(a["parts_ms"].values())==80


def test_matchlog_never_swallows_click_failure(tmp_path):
    p=SimpleNamespace(log=tmp_path,steps=0,seconds=.02,rollouts=10,phone=SimpleNamespace(clock=lambda:1),
                      world=None,eye=SimpleNamespace(album=SimpleNamespace(kinds=[])),used=[],won=False,first=0,
                      tape=None,pending=[])
    m=MatchLog(p,None,[2,2],"offline")
    def fail():
        raise RuntimeError("暂停")
    with pytest.raises(RuntimeError,match="暂停"):
        m.measure("tap",fail)
    m.finish("stopped","RuntimeError",None)
    r=list(map(json.loads,(tmp_path/"对局.jsonl").read_text().splitlines()))
    assert r[-1]["spans"][0][0]=="tap" and not r[-1]["log_errors"]
    assert sum(breakdown(r)["parts_ms"].values())==pytest.approx(r[-1]["elapsed_ms"])


def test_panel_keeps_paths_and_diagnostics_in_terminal(capsys):
    p=Panel()
    messages=[]
    p._send=lambda **row: messages.append(row)
    p("截图方式：快速。动一下鼠标就会停止。")
    p("完整记录写入 out/runs/private")
    p("数据保存在 /Users/private/out")
    p("这一关共走 246 步，用了 213 秒，记录在 out/runs/000")
    p.close("存档保存到 /temporary",good=False)
    assert "private" in capsys.readouterr().out
    assert not any("记录" in str(x) or "/" in str(x) or "截图" in str(x) for x in messages)
    s=State()
    s.take({"say":"完整记录写入 out/runs/20261226"},1)
    s.take({"end":"/private/temp/game.jsonl","good":False},4)
    assert "private" not in s.end and not s.lines
    assert "辅助功能" in on_screen("没有辅助功能权限，请在终端打开。")
    assert "屏幕录制" in on_screen("没有屏幕录制权限，请在终端打开。")


def test_level_transition_and_real_end_time():
    s=State()
    s.take({"now":{"level":"第一关","reset":True}},20)
    s.take({"now":{"steps":18,"left":0,"bar":0,"won":True}},31)
    assert s.elapsed(45,0)==11
    s.take({"now":{"level":"第二关","reset":True}},46)
    assert s.elapsed(49,0)==3 and s.stage(49)=="识别牌面" and "left" not in s.now
    s.take({"now":{"steps":30,"left":120,"bar":5}},50)
    s.take({"now":{"steps":150,"left":0,"bar":0,"won":True}},140)
    s.take({"end":"两关都打完了。","good":True},147)
    assert s.elapsed(180,0)==94 and s.stage(180)=="已通关"


def test_tween_retargets_from_current_value_and_respects_reduce_motion():
    t=Motion()
    s=State()
    s.take({"now":{"steps":0,"left":240,"bar":0}},1)
    t.update(s,1)
    s.take({"now":{"steps":120,"left":120,"bar":4}},2)
    t.update(s,2)
    mid=t.value(2.08)
    assert 0<mid[0]<.5 and 0<mid[1]<4
    s.take({"now":{"steps":122,"left":118,"bar":6}},2.08)
    t.update(s,2.08)
    assert t.value(2.08)==pytest.approx(mid)
    assert not t.active(2.4) and t.value(2.4)==(122/240,6)
    s.take({"now":{"steps":123,"left":117,"bar":4}},2.5)
    t.update(s,2.5,True)
    assert not t.active(2.5) and t.value(2.5)==(123/240,4)
    s.take({"now":{"level":"下一关","reset":True}},3)
    t.update(s,3)
    assert t.value(3)==(0,0)


def test_fast_pixel_diff_preserves_sampling_and_threshold():
    rng=np.random.default_rng(19)
    for h,w in ((1,1),(13,23),(80,80),(151,156),(1712,780)):
        a=rng.integers(0,256,size=(h,w,3),dtype=np.uint8)
        b=np.array(a)
        b[::7,::2]=[2,3,4]
        for region in (np.s_[:,:],np.s_[1:107,4:82]):
            p,q=a[region],b[region]
            for offset in (0,30):
                truth=(np.abs(p[::3,::3].astype(np.int16)-q[::3,::3]).max(axis=2)>offset)
                assert Player.different(p,q,offset)==truth.sum()
                if truth.size and offset:
                    for cut in (.01,.05,truth.mean()):
                        assert Player.still(a,b,region,cut)==bool(truth.mean()<cut)


def test_only_an_inner_tip_can_touch_the_cream_border():
    img=np.full((97,87,3),(249,255,198),np.uint8)
    e=Eye()
    f=Face(2,2,83,85,fit=3.29,whole=True)
    img[78:85,36:50]=0
    assert e.clean(img,f)
    img[85:87,36:50]=0
    assert not e.clean(img,f)
    img[85:87,36:50]=[249,255,198]
    img[15:55,3:6]=0
    assert not e.clean(img,f)


def test_native_and_reference_accept_exactly_the_same_rings(monkeypatch):
    if edges._filter is None:
        pytest.skip("本机没有编译可选的边框加速库")
    rng=random.Random(23821)
    fn=edges._filter
    for i in range(55):
        w,h=rng.randrange(14,100),rng.randrange(14,102)
        mask=np.zeros((310,325),np.uint8)
        for j in range(8):
            x,y=rng.randrange(5,310-w),rng.randrange(5,300-h)
            mask[y:y+h,x:x+w]=1
            for z in range(3):
                mask[y+rng.randrange(h):y+h-4,x+4:x+w-5]=0
        # 包括阈值附近的半遮挡、静态帧和完全没有候选的情形。
        if i==0:mask[:]=0
        if i%2:mask[np.random.default_rng(i).random(mask.shape)<.045]^=1
        total=cv2.integral(mask)
        args=(total,w,h,30 if i%3 else 0,280 if i%4 else None)
        monkeypatch.setattr(edges,"_filter",None)
        old=[asdict(f) for f in rings(*args)]
        monkeypatch.setattr(edges,"_filter",fn)
        now=[asdict(f) for f in rings(*args)]
        assert old==now


def test_fifth_slot_rechecks_target_before_press():
    p=Player(SimpleNamespace(gentle=False,clock=lambda:1.),moves=0,shuffles=0,undos=0)
    p.guard_next=True
    p.world=SimpleNamespace(bar=[1,1,2,3,4])
    p.canvas=np.zeros((250,230,3),np.uint8)
    card=Face(60,75,46,47,kind=2)
    p.frame=SimpleNamespace(faces=[card],loose=[])
    altered=p.canvas.copy()
    altered[p.inside(card)]=255
    p.shoot=lambda:altered
    assert p.press([(card,False)],p.canvas)==[]
    assert not p.pending and not p.guard_next


def test_whole_run_separates_level_changes_and_restarts(tmp_path):
    for i, run_id in enumerate(("previous", "one", "one", "one")):
        rows = [
            dict(event="start", t=i*3, elapsed_ms=0, run_id=run_id),
            dict(event="frame", t=i*3+.1, elapsed_ms=100, capture_ms=22),
            dict(event="accepted", t=i*3+.6, elapsed_ms=600),
            dict(event="end", t=i*3+2, elapsed_ms=2000),
        ]
        file = tmp_path / str(i) / "对局.jsonl"
        file.parent.mkdir()
        if i == 3:
            rows.pop()
        if i == 2:
            last, events = file, rows
        file.write_text("".join(json.dumps(x)+"\n" for x in rows))
    run = summarize_run(last, events)
    assert run["segments"] == ["1", "2"] and run["accepted"] == 2
    assert run["elapsed_ms"] == 5000 and run["active_ms"] == 4000
    assert run["between_ms"] == 1000 and run["parts_ms"]["capture"] == 44


def test_polling_uses_early_samples_and_ignores_outliers():
    assert Player.early([.6] * 5, .13) == .13
    assert Player.early([.06, .11, .15, .17, .18, .2, .21, .23, .24, 5.], .1) == .15
    for stock in ((0, 0, 0), (0, 1, 0)):
        p = Player(SimpleNamespace(), None, *stock)
        assert p.paced == (not any(stock))
    assert not Player(SimpleNamespace(), None, 0, 0, 0, total=246).paced


def test_tape_clicks_and_tray_notes_do_not_consume_frame_quota(tmp_path, monkeypatch):
    from tape import Tape
    import threading
    busy, resume = threading.Event(), threading.Event()
    saved = []
    def check(self, image):
        busy.set()
        resume.wait(timeout=3)
        return True
    monkeypatch.setattr(Tape, "_board", check)
    monkeypatch.setattr(Tape, "_frame", lambda self, t, img: saved.append(t))
    recorder = Tape(tmp_path)
    frame = np.zeros((20, 10, 3), dtype=np.uint8)
    try:
        recorder.add(1., frame)
        assert busy.wait(timeout=2)
        for i in range(100):
            recorder.tell(1+i/100, bar=[])
        recorder.add(2., frame)
    finally:
        resume.set()
        recorder.close()
    assert recorder.lost == 0 and saved == [1., 2.]
    assert len((tmp_path / "录像.jsonl").read_text().splitlines()) == 100


def matching_cards(n):
    held = [1, 2, 3, 4] + [0] * (3 - n)
    player = Player(SimpleNamespace(gentle=False, clock=lambda: 0.), None, 0, 0, 0)
    player.eye.bar = Face(27, 1400, 84, 84)
    player.world = SimpleNamespace(bar=held)
    faces = [Face(80 + 92 * i, 526, 84, 84, kind=0) for i in range(n)]
    player.frame = SimpleNamespace(faces=faces, loose=[])
    return player, [(f, False) for f in faces]


@pytest.mark.parametrize("n", [2, 3])
def test_matching_finish_survives_every_drop_and_delivery_order(n):
    from itertools import permutations
    from fakegame import FakePhone

    player, group = matching_cards(n)
    assert player.burst(group, False) == n
    assert player.burst(group, True) < n
    # 模拟器按真实占槽计数，未消失的三张仍占位置。枚举所有子序列和乱序。
    tiles = [(8*i, 8, 0, kind) for i, kind in enumerate(player.world.bar + [0]*n)]
    phone = FakePhone(tiles)
    for hits in range(n+1):
        for order in permutations(range(7-n, 7), hits):
            phone._load(tiles)
            for i in [*range(7-n), *order]:
                phone._enter_bar(i)
                assert phone.crowd <= 6
            kinds = [phone.tiles[i]["t"] for i in phone.bar]
            assert len(kinds) < 7 or kinds.count(0) == 3


@pytest.mark.parametrize("n", [2, 3])
def test_matching_finish_requires_known_distinct_lit_cards(n):
    player, group = matching_cards(n)
    player.frame.faces.pop()
    assert player.burst(group, False) < n
    player.frame.faces.append(group[-1][0])
    assert player.burst(group[:-1] + [group[0]], False) < n
    group[-1][0].sure = False
    assert player.burst(group, False) < n
    group[-1][0].sure = True
    group[-1][0].kind = 6
    assert player.burst(group, False) < n
    group[-1][0].kind = 0
    assert player.burst(group[:-1] + [(group[-1][0], True)], False) < n
    player.settled = False
    assert player.burst(group, False) < n
    player.guard_next = True
    assert player.burst(group, False) == n
    player.phone.gentle = True
    assert player.burst(group, False) < n
    player.phone.gentle = False
    player.clearing = [(4, 0.)]
    assert player.burst(group, False) < n
    player.clearing.clear()
    player.paced = False
    assert player.burst(group, False) < n

