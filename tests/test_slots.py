"""槽里的动画：凑齐的三张在消失之前，还占不占格子。"""

import contextlib
import json

import pytest

from fakegame import FakePhone, Look, daily_shape, deal
from player import Stop
from slots import Slots
from test_player import LOOK, player


def bar(*kinds):
    """槽里的牌，None = 空格。"""
    return [[60 + 97 * i, k] for i, k in enumerate(kinds) if k is not None]


def watch(s, start, kept, fly=0.6, fade=0.6, dropped=False, late=0.1, blurry=False):
    """演一段给它看：槽里是 5 1 1 2，点第三张 1，紧接着（late 秒后）点一张 3。"""
    s.look(start - 0.05, bar(5, 1, 1, 2))
    s.click(start, 1, [5, 1, 1, 2])
    s.click(start + late, 3, [5, 2])
    for i in range(1, 50):
        t = i * 0.05
        there = t >= late + fly and not dropped
        if t < fly:
            row = bar(5, 1, 1, None, 2)
        elif t < fly + fade:
            left = None if blurry else 5
            row = bar(left, 1, 1, 1, 2, 3) if there and kept else bar(left, 1, 1, 1, 2) if kept else bar(left, 1, 1, 1)  # 让出来的格子上，新的牌被三张盖着
        else:
            row = bar(5, 2, 3) if there else bar(5, 2)
        s.look(start + t, row)
    s.judge()


@pytest.mark.parametrize("kept", [True, False], ids=["占", "不占"])
@pytest.mark.parametrize("fly, fade", [(0.3, 0.3), (0.6, 0.6), (0.6, 0.35), (0.3, 1.0)])
def test_tells_whether_a_full_triple_still_takes_room(kept, fly, fade):
    s = Slots()
    for i in range(8):
        watch(s, 10 * i, kept, fly, fade, late=0.04)
    assert (s.kept, s.freed) == ((8, 0) if kept else (0, 8))
    assert abs(s.fade[0] - fade) < 0.06
    if kept:
        assert s.hold is None
    else:
        assert fly < s.hold < fly + 0.25


def test_missed_click_proves_nothing():
    """后面那一下没点上，三张后面当然没有牌，不能当成“让出来了”。"""
    s = Slots()
    for i in range(8):
        watch(s, 10 * i, True, dropped=True)
    assert (s.kept, s.freed, s.hold) == (0, 0, None)


def test_empty_does_not_count_when_the_view_is_blurry():
    """动画太花，连旁边本来就有的牌都看不清：后面“空着”不能说明什么。"""
    s = Slots()
    for i in range(8):
        watch(s, 10 * i, False, blurry=True)
    assert s.freed == 8 and s.dim == 8 and s.hold is None


def test_one_contrary_sight_is_enough_to_wait_again():
    s = Slots()
    for i in range(8):
        watch(s, 10 * i, False)
    assert s.hold
    watch(s, 100, True)
    assert s.hold is None


def test_remembers_between_games(tmp_path):
    f = tmp_path / "motion.json"
    s = Slots(f)
    for i in range(8):
        watch(s, 10 * i, False)
    s.save()
    again = Slots(f)
    assert again.hold == pytest.approx(s.hold, abs=0.01)
    again.distrust()  # 按“不占”打，却输了
    assert again.hold is None and Slots(f).hold is None
    f.write_text("{坏")
    assert Slots(f).hold is None


def test_learns_to_stop_waiting(tmp_path):
    """游戏一落定就让出格子的话：头一局自己看出来，下一局就不用等了，明显更快；槽里从来没有挤到 7 张。"""
    spent = []
    for _ in range(2):
        phone = FakePhone(deal(daily_shape(), seed=1, neat=True), Look(**LOOK), fly=0.5, vanish=0.7, lag=0.06)
        phone.swift = True
        shoot, phone.capture = phone.capture, lambda shoot=phone.capture, phone=phone: phone.sleep(0.03) or shoot()
        with contextlib.suppress(Stop):
            player(phone, home=tmp_path, rollouts=200).play(60)
        spent.append(phone.now)
        assert phone.status == "playing" and phone.crowd <= 6
    d = json.loads((tmp_path / "motion.json").read_text())
    assert d["kept"] == 0 and d["freed"] >= Slots.ENOUGH
    assert spent[1] < 0.93 * spent[0], spent


def test_wrong_belief_is_corrected_while_playing(tmp_path):
    """记着“不占”，其实一直占到消失（游戏改了，或者上次看错了）：马上看出来，改回去。"""
    (tmp_path / "motion.json").write_text(json.dumps({"kept": 0, "freed": 9, "clear": 9, "dim": 0, "fly": [0.55] * 10, "fade": []}))
    phone = FakePhone(deal(daily_shape(), seed=1, neat=True), Look(**LOOK), fly=0.5, vanish=0.7, lag=0.06)
    shoot, phone.capture = phone.capture, lambda: phone.sleep(0.03) or shoot()
    p = player(phone, home=tmp_path, rollouts=200)
    with contextlib.suppress(Stop):
        p.play(40)
    assert p.slots.kept and p.slots.hold is None
