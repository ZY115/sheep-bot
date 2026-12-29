"""Stand-alone UI checks. All observations are scripted, without a solver or device."""
import io
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from panel import Panel, State, board_view


def sample():
    top = [NS(sure=True, kind=k) for k in [5, 1, 2]]
    aside = [NS(sure=True, kind=8), NS(sure=True, kind=0)]
    tiles = [NS(x=x, y=y, kind=f.kind, lit=True)
             for f, (x,y) in zip(top+aside, [(0,16),(36,24),(24,48),(1000,0)])]
    sit = NS(bar=[0,1,1,2,3,4], tiles=tiles, held=-1)
    dims = [NS(col=4, row=8, kind=2, depth=0), NS(col=20, row=28, kind=-1, depth=1)]
    return sit, top+aside[:1], dims, (top[1], False), aside


def test_grid_coordinates_and_no_unknown_or_reserve_in_dim_map():
    p = Panel()
    p.pipe = io.BytesIO()
    p.progress("terminal", steps=105, left=135, groups=33, observation=sample())
    packet = json.loads(p.pipe.getvalue())
    board = packet["now"]["board"]
    assert board["bright"] == [[0,16,0],[36,24,1],[24,48,0]]
    assert board["dark"] == [[4,8,0]] and board["marker"] == [36,24]
    assert board["clears"] == 1 and board["unique"]
    s = State()
    s.take(packet, packet["stamp"])
    assert s.mode(packet["stamp"]) == "map"
    assert not s.activity.recent(packet["stamp"])
    assert s.activity.bounds == (0,8,36,48)


def test_undo_uncertain_and_reserve_targets():
    sit, faces, dims, target, aside = sample()
    sit.held = 1
    def view():
        return board_view(sit, faces, dims, target, aside)
    assert not view()["unique"] and view()["clears"] == 0
    sit.held = -1
    faces[1].sure = False
    assert not view()["unique"] and view()["marker"] is None
    sit.bar = [0,1,2,3,8,8]
    target = (aside[0], True)
    assert view()["unique"] and view()["aside"] and view()["clears"] == 1
    assert view()["marker"] is None


def test_real_accepts_only_and_priority_then_level_reset():
    s = State()
    board = board_view(*sample())
    s.take({"now":dict(level="第二关",reset=True,steps=0,groups=0,left=240,
                       board=dict(board, unique=False))}, 0)
    for i in range(1, 13):
        packet = {"now":dict(steps=i,groups=i//3), "stamp":i*.7}
        s.take(packet, i*.7)
        s.take(packet, i*.7+.01)
    assert len(s.activity.moves)==12 and len(s.activity.recent(8.5)) == 4
    assert s.mode(8.5) == "map" and s.mode(11) == "map"
    s.take({"now":dict(steps=12, board=board)}, 9)
    assert s.mode(9) == "map"
    s.take({"say":"正在观看复活广告，到账后自动关闭。"}, 9.1)
    assert s.mode(9.2) == "action" and s.mode(12) == "action"
    s.take({"say":"\a需要帮助"}, 12)
    assert s.mode(12) == "notice"
    s.take({"now":dict(won=True, steps=12, left=0)}, 13)
    assert s.mode(13) == "won"
    s.take({"now":dict(level="第一关",reset=True)}, 14)
    assert s.mode(14) == "wait" and s.activity.bounds is None and not s.activity.moves


def test_no_observation_work_when_disabled_and_isolate_malformed_messages():
    p = Panel()
    with patch("panel.board_view", side_effect=AssertionError("disabled")):
        p.progress("terminal", observation=sample())
    p.pipe = io.BytesIO()
    p.show(steps=object())
    assert p.pipe is None


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit offscreen drawing")
def test_native_cache_transition_and_reduce_motion():
    import hud
    s = State()
    r = hud.Renderer()
    board = board_view(*sample())
    def draw(t, reduced=False):
        return hud.bitmap(hud.W,hud.H,2,lambda ctx:r.draw(s,t,0,(.5,0),True,reduced))
    s.take({"now":dict(level="第二关",steps=10,left=99,board=dict(board,unique=False))},1)
    draw(1)
    first = r.current
    draw(1.3)
    assert r.current is first and not r.active(1.3)
    s.take({"now":dict(steps=11)},1.9)
    assert not s.revealed
    new = dict(board, bright=[(4,8,0)], bright_ids=[2], icons=[0,1,2], dark=[], dark_ids=[])
    s.take({"now":dict(steps=11,board=new)},2)
    draw(2)
    rising = r.current
    draw(2.13)
    assert r.active(2.13) and r.current is rising and rising is not first
    assert s.recap == (11, ((4,8,2),))
    draw(2.2,True)
    assert not r.active(2.2)
    draw(3.4)
    assert not r.active(3.4)
    s.take({"say":"正在观看复活广告"},4)
    draw(4)
    assert not s.recap and not s.revealed
    s.take({"say":"\a需要帮助"},5)
    draw(5)
    s.take({"now":dict(won=True, steps=12, left=0)},6)
    draw(6)


def test_compare_only_confirmed_consecutive_moves_and_keep_recap_readable():
    s = State()
    def take(step,x,k,time):
        b = dict(bright=[(x,8,0)],bright_ids=[k],dark=[(x+4,8,0)],dark_ids=[2])
        s.take({"now":dict(steps=step,board=b,left=40)},time)
    take(0,0,2,0)
    take(1,4,3,1)
    assert not s.recap
    take(2,8,2,2)
    take(3,12,2,2.6)
    assert s.recap[0] == 2 and s.revealed == ((12,8,2),)
    take(5,16,2,3)
    assert not s.revealed
    take(6,20,2,5.)
    assert s.recap[0] == 6
    s.take({"now":dict(reset=True)},6)
    assert not s.revealed and not s.recap


def test_panel_fits_or_hides_without_covering_phone():
    from panel import fit, GAP
    rect = (0,0,900,495)
    assert fit((180,0,570,490),rect) is None
    (x,y),(w,h) = fit((350,100,450,390),rect)
    assert x+w+GAP <= 350 and y+h <= 495


def test_dynamic_album_numbers_and_neutral_unknown():
    import numpy as np
    from panel import signatures, symbol_map
    kinds = list(np.random.default_rng(12).random((15,40,40,3),dtype=np.float32))
    reference = signatures(kinds)
    assert symbol_map(NS(kinds=[kinds[7],kinds[0],kinds[1]*0]),reference) == [7,0,-1]

