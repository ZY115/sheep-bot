"""Offline tests for the fast capture path. No solver or device calls."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from matchlog import MatchLog
from player import Player
from test_window_stream import live_pairs, tiles
from vision import Eye, Face, Frame, Grid


def test_budget_uses_own_clock(live_pairs, tmp_path):
    p, _, sit, answer, _ = live_pairs
    p.log = tmp_path
    p.trace = MatchLog(p, None, [2, 2], "offline")
    try:
        with patch("solver.decide", return_value=answer):
            p.ask(sit, 0)
        assert not p.trace.dropped
        data = json.loads((tmp_path / "对局.jsonl").read_text().splitlines()[-1])
        assert data["event"] == "search_budget"
        assert 0 <= data["search_ms"] <= data["elapsed_ms"] + .01
    finally:
        p.trace.file.close()
        p.trace = None


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tray_shrinks_while_last_target_is_still_visible(n):
    # 09:07 step 112: the last tray card disappears behind an animation.
    # Two identical frames look like a completed clear while a target remains.
    t = [0.]
    phone = SimpleNamespace(clock=lambda: t[0], gentle=False, stream=None)
    p = Player(phone, moves=0, undos=0, shuffles=0, say=lambda *_:None)
    p.require_board = True
    p.live = lambda: True
    p.soothe = lambda *_:None
    p.calm = p.left = lambda *_: True
    p.strays = lambda *_:False
    p.eye.bar = Face(0, 400, 70, 70)
    p.tapped = 0.
    base = [0, 7, 5, 4]
    p.world = SimpleNamespace(bar=base + [12]*(3-n))
    def row(kinds):
        return [Face(i*90,400,70,70,k) for i,k in enumerate(kinds)]
    hits = [Face(i*90,60,70,70,12) for i in range(n)]
    other = Face(330,60,70,70,7)
    p.taken = hits
    p.pending = [(f,False) for f in hits]
    p.frame = Frame(hits+[other], row(p.world.bar))
    def advance(_):
        t[0] += .024
        return np.zeros((12, 12, 3), np.uint8)
    p.next_animation = advance
    p.glance = lambda _:Frame(([hits[-1]] if t[0] < .06 else [])+[other], row(base))
    verdict, _, accepted = p.watch(p.pending)
    assert verdict == "点中" and accepted == p.pending
    assert .09 <= t[0] < .15


def tips():
    eye = Eye()
    eye.grid = Grid(0,0,10.,78.,80.)
    img = np.zeros((200,240,3), np.uint8)
    fs = [Face(x,15,78,80,-1,i==0,3.27,False) for i,x in enumerate((12,124))]
    for f in fs:
        box = img[15:95, f.x:f.x+78]
        box[:] = (245,245,173)
        box[15:60,15:58] = (150,40,30)
        for j,r in enumerate([3,5,7]):
            box[-2-j,39-r:40+r] = (120,50,20)
    return eye, img, fs


@pytest.mark.parametrize("issue", ["single","side","banner","different","uncertain","covered"])
def test_inset_requires_independent_evidence(issue):
    eye, img, fs = tips()
    assert not eye.clean(img, fs[0])
    assert eye.paired_tips(img, fs)
    if issue=="single":
        fs.pop()
    elif issue=="side":
        img[45:52,14] = 0
    elif issue=="banner":
        img[92:94,20:70] = 0
    elif issue=="different":
        img[35:70,30:65] = (60,150,120)
    elif issue=="uncertain":
        fs[0].fit = 2.3
    else:
        fs[0].whole = False
    assert not eye.paired_tips(img, fs)


def test_inset_live_requires_repeated_known_template():
    eye, img, fs = tips()
    f = fs[0]
    f.kind, f.sure = 0, True
    eye.album.kinds = [eye.album.crop(img,f,eye.grid)]
    eye.album.whole = [True]
    eye.album.count = [1]
    assert not eye.confirmed_tip(img, f)
    eye.album.count = [2]
    assert eye.confirmed_tip(img, f)
    img[35:70,30:65] = (60,150,120)
    assert not eye.confirmed_tip(img, f)


@pytest.mark.parametrize("changed", [False, True])
def test_opening_edges_rechecked_before_learning(changed):
    from dataclasses import replace
    eye, img, fs = tips()
    blocked = img.copy()
    blocked[92:94,20:70] = 0
    t = [0.]
    def sleep(delay):
        t[0] += delay
    phone = SimpleNamespace(clock=lambda:t[0], sleep=sleep, capture=img.copy,
                            gentle=False, stream=None)
    p = Player(phone, moves=0, undos=0, shuffles=0, say=lambda *_:None)
    p.eye = eye
    p.require_board = True
    seen = []
    def look(picture, learn=True):
        if learn:
            assert np.array_equal(picture, img)
            seen.append(t[0])
            return Frame([replace(f, sure=True, kind=0) for f in fs], [])
        return Frame(fs, [])
    eye.look = look
    frames = [img, blocked] if changed else [img]
    p.settle = lambda *_:frames.pop().copy()
    p.study(img)
    assert seen == pytest.approx([.4 if changed else .2])
