"""真实对局回归，只读公开状态及离线裁判。测试不会连接镜像。"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import solver
from auto_rescue import definite, revive_face
from player import Player
from vision import Dim, Eye, Face, Frame
from verification.blind.check import verify
from verification.blind.continue_round import HERE, load_start, run
from verification.blind.witness import replay, search


def test_overlap_only_defers_a_conflicting_unknown():
    both = (1.62, 0, None, Dim(0, 48, -1, .975))
    milk = (2.02, 1, None, Dim(0, 52, 4, .475))
    other = (1.5, 2, None, Dim(8, 48, -1, .975))
    weak = (1.85, 3, None, Dim(0, 52, 4, .475))
    assert Eye._split_overlaps([both, milk, other]) == [milk, other]
    assert Eye._split_overlaps([both, weak]) == [both, weak]
    assert Eye._split_overlaps([milk]) == [milk]


def test_no_duplicate_photo_when_writer_lags(tmp_path):
    # 不启动后台录像，用替身模拟尚未落盘。
    photos = []
    p = Player(SimpleNamespace(), say=lambda *_: None)
    p.log = tmp_path
    p.steps = 174
    p.tape = SimpleNamespace(photo=lambda filename, img: photos.append(filename))
    for tag in ('', '', '-卡住', '-卡住'):
        p.note(None, tag=tag)
    assert photos == ['174.jpg', '174-2.jpg', '174-卡住.jpg', '174-卡住-2.jpg']
    assert [json.loads(s)['image'] for s in (tmp_path/'log.jsonl').read_text().splitlines()] == photos


def test_rescue_does_not_take_a_loose_card_or_click_an_unverified_face():
    def f(x,k):
        return Face(x,0,80,80,k,fit=3.1)
    a, b, loose = f(0,3), f(80,9), f(160,1)
    p = SimpleNamespace(world=SimpleNamespace(bar=[0,1,2,3,4,5]),
                        frame=Frame([a,b],[],[loose]), last_straw=loose)
    assert revive_face(p) is a
    p.last_straw = b
    assert revive_face(p) is b
    b.sure = False
    assert revive_face(p) is None
    p.last_straw = None
    assert revive_face(p) is None
    p.world.bar = [3,3,4,4,5,5]
    p.last_straw = a
    assert revive_face(p) is None


def test_solution_and_exhaustion_disagree_only_before_157():
    data = json.loads((HERE/'round234.json').read_text())
    assert verify(data) == (156,48,25286)
    assert search(data['cards'],157)[1] is None
    assert search(data['cards'],156)[1] == data['order']
    bad = data['order'].copy()
    bad[156], bad[159] = bad[159], bad[156]
    with pytest.raises(AssertionError):
        replay(data['cards'], bad)


def test_visible_alternatives_without_board_or_items():
    v = load_start('corrected')
    assert v.hidden == -1 and not v.moves and not v.shuffles and not v.undos
    assert not any(v.out) and len(v.past)==156
    a = solver.decide(v, seconds=0, rollouts=240, seed=157, threads=1)
    i = a.line[0]
    t = v.tiles[i]
    assert i == a.options[0].tile and t.lit and (t.x,t.y,t.kind)==(0,56,10)
    assert all(k<0 for k in (a.move_out,a.undo,a.shuffle))


@pytest.mark.parametrize("most", [1, 12])
def test_blind_suffix_does_not_need_the_witness(monkeypatch, most):
    data = json.loads((HERE/'round234.json').read_text())
    # 只改变裁判文件里的参考答案，不会改变公开帧。
    native = Path.read_text
    def without_order(p,*a,**k):
        if p == HERE/'round234.json':
            return json.dumps({'cards':data['cards']})
        return native(p,*a,**k)
    monkeypatch.setattr(Path, 'read_text', without_order)
    with solver.Session() as session:
        r=run(session,240,1,most=most)
    assert r['won'] and r['step']==234 and r['order'][4:7]==[168,174,218]
    peak, _ = replay(data['cards'], list(range(1,157)) + r['order'])
    assert peak<=6


def test_new_round_last_position():
    v = json.loads((HERE/'positions/new174.json').read_text())['situation']
    assert definite(v['bar'], [t['kind'] for t in v['tiles'] if t['lit']])


def test_rescue_and_ad_are_separate_and_overlap_is_counted_once():
    from pace import breakdown
    rows = [dict(event="start", elapsed_ms=0, schema=2)]
    for t, action in [(20,"try"),(30,"sent_self"),(50,"applied"),(70,"try"),
                       (80,"ad_started"),(100,"ad_closed"),(120,"applied")]:
        rows.append(dict(event="rescue", elapsed_ms=t, action=action))
    rows.append(dict(event="end", elapsed_ms=140, spans=[["capture", 100, 110]]))
    stats = breakdown(rows)
    assert stats["rescue"] == dict(ms=60, ad_ms=20, applied=2, shares=1, ads=1)
    assert stats["parts_ms"] == dict(other=60, ad=20, rescue=50, **{"capture+rescue":10})

