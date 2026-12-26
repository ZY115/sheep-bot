"""离线验收。只使用合成帧和本地求解器，不操作镜像。"""
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import solver
from pace import breakdown
from player import Player
from ponder import Review, choose, eligible
from vision import Face, Frame


def position():
    sit = solver.Situation([solver.Tile(0, 0, 0, 1), solver.Tile(8, 0, 0, 0)],
                           [0, 0, 1], 15, hidden=-1)
    main = solver.Answer([solver.Option(0, .4, .63, 100), solver.Option(1, .42, .64, 70)],
                         line=[0], left=82, mind=["main"])
    check = solver.Answer([solver.Option(1, .6, .74, 400), solver.Option(0, .4, .64, 80)],
                          line=[1], left=79, mind=["extra"])
    return sit, main, check


def test_choice_uses_only_present_lit_tiles_and_original_memory():
    s, main, check = position()
    assert eligible(s, main)
    out = choose(s, main, check)
    assert out.line == [1] and out.options == main.options[::-1]
    assert out.left == main.left and out.mind == ["main"]
    assert main.line == [0] and main.options[0].tile == 0
    assert choose(s, main, replace(check, line=[0])) is main
    assert choose(s, main, replace(check, options=[])) is main
    s.tiles[1].lit = False
    assert choose(s, main, check) is main


@pytest.mark.parametrize("change", [dict(hidden=0), dict(mixed=True), dict(out=[1]), dict(kinds=4),
                                     dict(moves=1), dict(shuffles=1), dict(undos=1)])
def test_blind_only(change):
    s, a, check = position()
    assert not eligible(replace(s, **change), a)
    assert choose(replace(s, **change), a, check) is a


def test_keep_a_forced_action_route_burst_and_weak_challenger():
    s, a, check = position()
    for example in (replace(a, line=[]), replace(a, options=[]), replace(a, line=[0,1]),
                    replace(a, options=a.options[:1]), replace(a, line=[1]),
                    replace(a, options=[replace(a.options[0],route_moves=0),a.options[1]])):
        assert not eligible(s,example)
        assert choose(s,example,check) is example
    for field in (dict(runs=5),dict(value=.62),dict(win=.401),dict(tile=-1),dict(tile=2),dict(route_moves=1)):
        other = replace(check.options[0], **field)
        assert choose(s,a,replace(check,options=[other,check.options[1]],line=[other.tile])) is a
    assert choose(replace(s,bar=[0,1,1,2,3,4]),a,check) is a
    for change in (dict(win=.5),dict(value=.75),dict(runs=1200)):
        original=replace(a,options=[replace(a.options[0],**change),a.options[1]])
        assert choose(s,original,check) is original


def test_deadline_does_not_block_or_leak_into_next_move(monkeypatch):
    s,a,check = position()
    in_call, release = Event(), Event()
    def delayed(*args, **kwargs):
        in_call.set()
        assert release.wait(2.)
        return check
    monkeypatch.setattr(solver, "decide", delayed)
    q = Review(2, 3, 30000, .6)
    q.start(s,a)
    try:
        assert in_call.wait(2.)
        found, log = q.stop()
        assert not release.is_set() and found is None and not log["ready"]
    finally:
        release.set()
        q.worker.join(2.)
    assert not q.worker.is_alive() and q.answer is None
    other=Review(3,3,30000,.5)
    assert other.stop()==(None,None)
    other.start(s,a)
    assert other.worker is None and other.answer is None
    no_time=Review(4,3,30000,0.)
    no_time.start(s,a)
    assert no_time.worker is None


def test_failed_review_cannot_replace_main(monkeypatch):
    s,a,_ = position()
    def fail(*args, **kwargs):
        raise OSError()
    monkeypatch.setattr(solver,"decide",fail)
    q=Review(1,2,1000,.5)
    q.start(s,a)
    q.worker.join(2.)
    found, log=q.stop()
    assert found is None and log["error"]=="OSError" and not log["ready"]


def test_stop_interrupts_only_the_private_process(monkeypatch):
    s,a,_ = position()
    entered, terminated = Event(), Event()
    class Private:
        returncode = -15
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def communicate(self, text, timeout):
            entered.set()
            assert terminated.wait(2.)
            return "", ""
        def terminate(self): terminated.set()
    monkeypatch.setattr("ponder.subprocess.Popen", lambda *args,**kw: Private())
    review = Review(8,3,100000,.7)
    review.start(s,a)
    assert entered.wait(2.)
    answer, log=review.stop()
    assert terminated.is_set() and not log["ready"] and answer is None
    review.worker.join(2.)
    assert not review.worker.is_alive()


def test_measure_overlap_once():
    events = [dict(event="start",elapsed_ms=0,schema=2),
              dict(event="request",elapsed_ms=4,decision=1),
              dict(event="answer",elapsed_ms=8,decision=1,spans=[["solver",4,8]]),
              dict(event="release",elapsed_ms=40,decision=1),
              dict(event="review",elapsed_ms=40,decision=1,ms=29,ready=True,runs=95,error=None,changed=True),
              dict(event="plan",elapsed_ms=41,decision=1,spans=[["wait",7,40]]),
              dict(event="end",elapsed_ms=44)]
    info = breakdown(events)
    assert info["after_answer_ms"]==33 and info["releases"]==1
    assert info["review"]==dict(started=1,finished=1,changed=1,errors=0,runs=95,overlap_ms=29)
    assert sum(info["parts_ms"].values())==44 and info["gross"]["solver"]["total_ms"]==4


def tray():
    p=Player(SimpleNamespace(clock=lambda: .9,gentle=False),moves=0,undos=0,shuffles=0)
    p.eye.rail=(330.,50.)
    p.eye.bar=Face(25,339,46,48)
    p.world=SimpleNamespace(bar=[1,1,4])
    p.clearing=[(3,.1)]
    p.beat=p.at=.9
    p.tapped=.4
    p.settled=False
    empty=np.zeros((440,400,3),dtype=np.uint8)
    empty[338:388,24:376]=(150,90,27)
    p.learn_tray(empty)
    def row(kinds):
        img=empty.copy()
        frames=[]
        for i,k in enumerate(kinds):
            f=Face(27+i*50,338,46,47,k)
            img[338:385,int(f.x):int(f.x)+46]=(210,230,185)
            frames.append(f)
        return Frame([Face(100,105,36,37,1)],frames),img
    old, a=row([1,1,3,3,3,4])
    now, b=row([1,1,4])
    p.eye.look=lambda *args,**kwargs: old
    p.glance(a)
    return p,old,a,now,b


def test_wood_requires_real_landing_and_free_surface():
    p,old,a,now,b=tray()
    assert p.last_landing == (3,.1,[1,1,4])
    assert p.released(old,a,now,b)
    p.last_landing=None
    old.bar.pop(2)
    p.glance(a)
    assert not p.released(old,a,now,b)
    p.last_landing = (3,.1,[1,1,4])
    assert not p.released(old,a,now,a)
    b[350:370,245:275]=255
    assert not p.released(old,a,now,b)


@pytest.mark.parametrize("condition", ["frozen","offset","uncertain","changed","wrong","moving","obscured",
                                        "multiple","unlearned","shape","reordered","loose","stale"])
def test_never_infer_a_clear_from_time_or_missing_tiles(condition):
    p,old,a,now,b=tray()
    if condition=="frozen":p.beat=p.tapped
    if condition=="offset":now.bar[1].x+=20
    if condition=="uncertain":now.bar[0].sure=False
    if condition=="changed":now.faces[0].kind=9
    if condition=="wrong":now.bar[0].kind=9
    if condition=="moving":b[100:144,120:180]=104
    if condition=="obscured":b[350:380,220:259]=0
    if condition=="multiple":p.clearing.append((8,.4))
    if condition=="stale":p.clearing=[(3,.2)]
    if condition=="unlearned":p.learn_tray(a)
    if condition=="shape":b=b[:-8]
    if condition=="reordered":now.bar.reverse()
    if condition=="loose":now.loose.append(now.faces[0])
    assert not p.released(old,a,now,b)



def test_local_solver_process_returns_recorded_same_position():
    # 最小的真实求解请求。只输入本步可见项，检查序号、预算、原始收发及进程清理。
    s,a,_=position()
    solver.build()
    q=Review(29,3,400,.5)
    q.start(s,a)
    q.worker.join(3.)
    check, log=q.stop()
    assert not q.worker.is_alive() and q.proc is None
    assert log["ready"] and not log["error"] and check is not None
    header=log["text"].splitlines()[0].split()
    assert header[:5]==["15","0","0","0","-1"]
    assert int(header[8])==29+104729 and header[9:11]==["64","1"]
    assert "left" in log["reply"]


def test_confirm_only_uses_the_clear_transition_in_brief_mode():
    for brief, expected in ((True,2),(False,3)):
        p,old,a,now,b=tray()
        p.last_landing=None
        p.frame=now
        p.clearing=[(3,.10)]
        p.beat=p.at=.9
        calls=[]
        p.phone.sleep=lambda x:None
        def shoot():
            calls.append(len(calls))
            assert len(calls)<=3
            return a if len(calls)==1 else b
        p.shoot=shoot
        p.eye.look=lambda image,**kw: old if image is a else now
        assert p.confirm(brief) is None and p.settled and p.last_landing is None
        assert len(calls)==expected and p.world.bar==[1,1,4] and not p.clearing


def test_changed_screen_discards_a_review_before_replanning(monkeypatch):
    s,a,c=position()
    p=Player(SimpleNamespace(clock=lambda:0.,gentle=False),moves=0,shuffles=0,undos=0)
    p.session=object()
    p.eye.bar=Face(1,1,1,1)
    p.world=SimpleNamespace(layout=SimpleNamespace(spots=[]),situation=lambda *args:(s,[]),bar=s.bar)
    p.frame=Frame([],[])
    p.eye.below=lambda *args:([],{})
    p.clearing=[(4,0.)]
    p.settled=False
    p.ask=lambda *args:a
    rows=[]
    p.trace=SimpleNamespace(event=lambda name,**kw:rows.append((name,kw)),
                            measure=lambda stage,fn,*args,**kw:fn(*args,**kw))
    class Ready:
        def __init__(self,*args):pass
        def stop(self):return c,dict(ms=10,ready=True)
    monkeypatch.setattr("player.Review",Ready)
    def changed(brief):
        p.clearing=[]
        p.settled=True
        return np.zeros((2,2,3),np.uint8)
    p.confirm=changed
    out,*_=p.think(None)
    assert out is a and rows[0][1]["discarded"] and not rows[0][1]["changed"]
    assert rows[1][0]=="discarded" and p.world.mind==("main",)
