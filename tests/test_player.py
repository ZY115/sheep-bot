"""主循环：在仿真手机上完整地玩，并模拟实机会遇到的各种意外。"""

import contextlib
import json
import pickle
import random

import cv2
import numpy as np
import pytest
from PIL import ImageDraw

from fakegame import REAL, FakePhone, Look, daily_shape, deal
from player import Blocked, NoBoard, Player, Stop
from solver import Answer
from vision import Face, Frame
from world import Layout, Shelf

LOOK = dict(unit=9.77, left=86.0, jpeg=88)


def small(seed: int, groups: int = 8, kinds: int = 4) -> list:
    """几十张牌的小关：三层，层层错开半张。"""
    rng = random.Random(seed)
    spots = []
    for z in range(3):
        o = 4 * (z % 2)
        spots += [(x + o + 8, y + o + 8, z) for x in range(0, 40, 8) for y in range(0, 32, 8)]
    shape = sorted(rng.sample(spots, groups * 3), key=lambda s: s[2])
    return deal(shape, kinds, seed)


def player(phone, tmp_path=None, **kw) -> Player:
    # 单线程、按次数限制，每次运行的选择都一样
    kw = dict(seconds=20.0, rollouts=600, threads=1, say=lambda *a: None) | kw
    if tmp_path is not None:
        kw |= dict(home=tmp_path, shelf=Shelf(tmp_path / "shelf"))
    return Player(phone, **kw)


@pytest.mark.parametrize("seed", range(4))
def test_wins_and_every_click_counts(seed, tmp_path):
    phone = FakePhone(small(seed), Look(**LOOK), seed)
    p = player(phone, tmp_path)
    assert p.play() == "won" == phone.status
    assert phone.wasted == 0  # 从不点空，也从不点被压住的牌
    assert p.steps == phone.clicks == len(phone.tiles)


@pytest.mark.parametrize("seed, total", [(1, None), (2, None), (3, 228)])
def test_full_size_level_without_knowing_the_layout(seed, total):
    """两百多张的大关，不知道布局：玩一段，步步点中，对剩余张数心里有数。"""
    phone = FakePhone(deal(daily_shape(random.Random(seed)), seed=seed), Look(unit=9.4, left=88.0, jpeg=88), seed)
    p, off = player(phone, rollouts=200, total=total), []
    think = p.think

    def spy(img):
        answer, faces, sit = think(img)
        assert [t.lit for t in sit.tiles] == [True] * len(faces) + [False] * (len(sit.tiles) - len(faces))
        assert (sit.hidden < 0) == (total is None)
        assert len(sit.past) == p.steps
        assert bool(sit.mind) == (p.steps > 0) and answer.mind  # 上一步推断出的结构，这一步接着用
        off.append(answer.left - phone.left())
        return answer, faces, sit

    p.think = spy
    assert p.play(16) == "paused"
    assert phone.wasted == 0 and p.steps == phone.clicks == 16
    assert max(map(abs, off)) < 70, off


def test_lost_clicks_are_retried():
    phone = FakePhone(small(1), Look(**LOOK), seed=1)
    phone.drop_clicks = 0.2
    p = player(phone)
    assert p.play() == "won" == phone.status
    assert phone.wasted > 0 and p.steps == len(phone.tiles)


@pytest.mark.parametrize("lag, neat", [(0.0, True), (0.12, True), (0.3, True), (0.12, False)])
def test_clicks_several_tiles_per_look(lag, neat):
    """想一次连着点好几张；画面有延迟也不会点空，槽里也不会因为来不及消除而挤满。"""
    phone = FakePhone(deal(daily_shape(random.Random(7)), seed=7, neat=neat), Look(unit=9.4, left=88.0, jpeg=88), 7, lag=lag)
    p, looks = player(phone, rollouts=400), []
    think = p.think
    p.think = lambda img: looks.append(p.steps) or think(img)
    assert p.play(30) == "paused"
    assert phone.wasted == 0 and p.steps == phone.clicks == 30
    assert len(looks) <= 24, looks  # 点一张看一眼就是 30。换过几副牌，30 张要看 14～22 眼
    assert phone.crowd < 7 and len(p.eye.album.kinds) <= 15  # 没有把飞着的、半明半暗的牌学成新图案


def in_one_go(p) -> list[int]:
    """每次一口气点了几张。"""
    sizes, press = [], p.press
    p.press = lambda *a: sizes.append(len(done := press(*a))) or done
    return sizes


@pytest.mark.parametrize("lag", [0.0, 0.3])
def test_tiles_already_lit_are_clicked_in_one_go(lag):
    phone = FakePhone([(10 * (i % 6), 10 * (i // 6), 0, i // 3 % 4) for i in range(24)], Look(**LOOK), lag=lag)
    p = player(phone)
    sizes = in_one_go(p)
    assert p.play() == "won" == phone.status
    assert phone.wasted == 0 and p.steps == phone.clicks == sum(sizes) == 24
    assert max(sizes) >= 3 and len(sizes) <= 20 and not any(p.pace["一口气"]), sizes


@pytest.mark.parametrize("deaf, single", [(0.03, True), (0.5, False)])
def test_slows_down_when_the_phone_cannot_keep_up(deaf, single):
    """点中一张之后一小段时间内的点击都不理会：先改成慢慢点，还是老漏就换点法，照样打完，槽里的账也不会乱。"""
    phone = FakePhone(small(3), Look(**LOOK), seed=3, lag=0.05, deaf=deaf, fly=0.6)
    p = player(phone)
    sizes = in_one_go(p)
    assert p.play() == "won" == phone.status
    assert p.steps == len(phone.tiles) == phone.clicks - phone.wasted
    assert phone.gentle and p.slow("一口气") and p.slow("接着点") != single
    assert sum(n > 1 for n in sizes) <= 8 and phone.wasted <= 32, sizes  # 点得快漏三次，慢慢点又漏四次，以后就一张一张来


@pytest.mark.parametrize("hasty", [0.0, 0.4])
def test_clicks_more_gently_when_quick_clicks_get_lost(hasty):
    """点得又快又短，手机没理会：漏了三次就改成慢慢点，之后还是一口气点好几张。"""
    phone = FakePhone([(10 * (i % 6), 10 * (i // 6), 0, i // 3 % 4) for i in range(36)], Look(**LOOK), seed=1, lag=0.1)
    phone.hasty = hasty
    p = player(phone)
    sizes = in_one_go(p)
    assert p.play() == "won" == phone.status and p.steps == 36
    assert phone.gentle == bool(hasty) and (phone.wasted <= 9 if hasty else phone.wasted == 0)
    assert max(sizes[-6:]) > 1 and not p.slow("一口气"), sizes


def test_a_rare_miss_does_not_slow_everything_down():
    """偶尔丢一下（真机上大约一百下里有一下）：补上就好，不能从此一张一张看着点。"""
    phone = FakePhone(deal(daily_shape(), seed=4, neat=True), Look(unit=9.4, left=88.0, jpeg=88), seed=4, lag=0.05)
    touch, count = phone._touch, []

    def lossy(*a):
        count.append(a)
        if len(count) % 15:
            touch(*a)
        else:
            phone.wasted += 1

    phone._touch = lossy
    p = player(phone, rollouts=200)
    sizes = in_one_go(p)
    assert p.play(60) == "paused" and phone.wasted >= 4 and phone.crowd < 7
    assert not p.naps and sum(sizes) / len(sizes) > 1.4, sizes


@pytest.mark.parametrize("seed", range(4))
def test_missed_clicks_at_the_end_do_not_hide_the_next_level(seed):
    """第一关最后几下没点上、补点，游戏随即换到第二关：要看出这一关已经打完了，不能当成同一关接着打。屏幕边上的黑边也不能当成牌。"""
    kinds = [0, 0, 0, 1, 1, 1, 2, 2, 2] * 2
    random.Random(seed).shuffle(kinds)
    first = [(12 * (i % 3), 14 * (i // 3 % 3) + 3 * (i // 9), 1 - i // 9, k) for i, k in enumerate(kinds)]
    phone = FakePhone(first, REAL, seed, lag=0.05, fly=0.4)
    phone.drop_clicks, phone.next_level = 0.15, deal(daily_shape(), seed=seed, neat=True)
    p, odd = player(phone, rollouts=200), []
    think = p.think
    p.think = lambda img: (r := think(img)) and odd.extend(d for d in p.dims if not (-8 <= d.col <= 32 and -8 <= d.row <= 40)) or r
    assert p.play(30) == "won" and p.steps == 18
    assert not odd, odd


@pytest.mark.parametrize("seed", range(4))
def test_lost_clicks_never_fill_the_bar(seed):
    """每五下就丢一下：一口气点的时候，不管丢的是哪一下，都不会因此把槽点满。"""
    phone = FakePhone(deal(daily_shape(random.Random(seed)), seed=seed), Look(unit=9.4, left=88.0, jpeg=88), seed, lag=0.1)
    phone.drop_clicks = 0.2
    p = player(phone, rollouts=300)
    with contextlib.suppress(Stop):  # 走不下去是可以的，点到输不行
        p.play(24)
    assert phone.status == "playing" and phone.crowd < 7
    assert p.steps == phone.clicks - phone.wasted


def test_does_not_rush_the_fourth_of_a_kind():
    """全是同一种图案：凑齐的三张还没消失时，不去点第四张。"""
    phone = FakePhone([(8 * (i % 6), 8 * (i // 6), 0, 0) for i in range(24)], Look(**LOOK), lag=0.1, vanish=0.6)
    assert player(phone).play() == "won" == phone.status
    assert phone.wasted == 0 and phone.crowd == 2  # 第三张进来就算凑齐，不计入


@pytest.mark.parametrize("at", range(2, 8))
def test_lost_click_in_the_middle_of_a_run(at):
    """连着点的时候丢了一次点击：发现那张还在原处，补点，后面的照样对得上。"""
    phone = Interrupted(small(1), Look(**LOOK), seed=1, at=at, event=lambda phone, x, y: None, lag=0.1)
    p = player(phone)
    assert p.play() == "won" == phone.status
    assert phone.wasted == 0 and p.steps == phone.clicks == len(phone.tiles)


def test_plan_is_dropped_when_the_wrong_tile_lands():
    """本来是凑三张的一下，牌在半路变了图案：槽里反而多了一张。后面几张不能再照着点，否则可能点到输。"""

    class Trick(FakePhone):
        entered = 0

        def _enter_bar(self, i):
            self.entered += 1
            if self.entered == 3:
                self.tiles[i]["t"] = (self.tiles[i]["t"] + 1) % 5
            super()._enter_bar(i)

    phone = Trick([(10 * (i % 6), 10 * (i // 6), 0, i // 3 % 5) for i in range(18)], Look(**LOOK), lag=0.1)
    p = player(phone, moves=0, shuffles=0, undos=0)
    p.begin()
    line = [(f, False) for f in sorted(p.frame.faces, key=lambda f: (f.kind, f.y, f.x))]
    img, over = p.run(line, False)
    assert not over and p.steps == phone.clicks == 3 < len(line)
    assert p.settled and len(p.world.bar) == len(phone.bar) == 3


def test_same_picture_underneath_is_not_a_missed_click():
    # 每摞上下两张图案相同：点完后原位置看起来一模一样
    tiles = [(8 * i + 8, 8, z, i % 2) for i in range(6) for z in (1, 0)]
    phone = FakePhone(tiles, Look(**LOOK))
    assert player(phone).play() == "won"
    assert phone.clicks == len(tiles)


def test_dead_phone_stops_after_three_tries():
    phone = FakePhone(small(1), Look(**LOOK))
    phone.drop_clicks = 1.0
    with pytest.raises(Stop, match="没有反应"):
        player(phone).play()
    assert phone.clicks == 3


class Interrupted(FakePhone):
    """第 n 次点击时出点事。"""

    def __init__(self, *a, at: int, event, **kw):
        super().__init__(*a, **kw)
        self.at, self.event, self.count = at, event, 0

    def click(self, x, y):
        self.count += 1
        if self.count == self.at:
            self.event(self, x, y)
        else:
            super().click(x, y)


def banner(seconds, height=420):
    def event(phone, x, y):
        FakePhone.click(phone, x, y)
        phone.banner_height, phone.banner_until = height, phone.now + seconds

    return event


def test_notification_passes_by():
    phone = Interrupted(small(2), Look(**LOOK), at=5, event=banner(4))
    assert player(phone).play() == "won"
    assert phone.wasted == 0


@pytest.mark.parametrize("at", [4, 5, 6, 7])
def test_popup_that_stays_stops_the_game_and_can_be_resumed(at, tmp_path):
    phone = Interrupted(small(2), Look(**LOOK), at=at, event=banner(60))
    p = player(phone, tmp_path)
    with pytest.raises(Stop, match="弹窗"):
        p.play()
    assert p.steps == phone.clicks - len(p.pending) and phone.clicks >= at  # 最后点的一两张可能刚点中就被挡住，没法核对
    phone.sleep(60)  # 用户关掉弹窗
    q = player(phone, tmp_path)
    assert q.play() == "won"
    assert q.steps == len(phone.tiles) and phone.wasted == 0


def test_same_kind_underneath_is_not_a_missed_click():
    """三张一样的点掉、消失了，下面露出来的正好又是一样的图案。在槽里见过它们，或者压在它们下面的那张也点中了，就不是没点上。"""
    at = lambda x, y, kind: Face(x, y, 80, 80, kind)
    trio = [(at(100, 300, 1), False), (at(300, 300, 1), False), (at(500, 300, 1), False)]
    now = Frame([f for f, _ in trio], [at(60, 900, 7)], [])
    assert Player.landed(trio, [7], now) == Player.landed(trio, [7], now, {1: 0}) == []  # 一直没在槽里见过：真的没点上
    assert Player.landed(trio, [7], now, {1: 3}) == Player.landed(trio, [7], now, {1: 1}) == trio
    # 真机那副牌上的一次：10 6 10 10 6 全点中了，只剩 6 6，露出来的又是 10 6 10。最后那张 6 原来压在第一张 10 下面
    line = [(at(500, 700, 1), False), (at(100, 800, 6), False), (at(100, 700, 1), False), (at(145, 745, 1), False), (at(455, 655, 6), False)]
    now = Frame([f for f, _ in line[:3]], [at(60, 900, 7), at(150, 900, 6), at(240, 900, 6)], [])
    assert Player.landed(line, [7], now) == Player.landed(line, [7], now, {1: 3, 6: 2}) == line
    # 漏了一张，别的都中了
    now = Frame([line[1][0]], [at(60, 900, 7), at(150, 900, 6)], [])
    assert Player.landed(line, [7], now, {1: 3, 6: 1}) == [line[0], *line[2:]]


@pytest.mark.parametrize("same_underneath", [False, True])
def test_triple_must_not_accept_two_cards_still_waiting_to_fly(same_underneath):
    """槽位没变，前两帧相同，只有第一张离开。后两张不能重复入账。"""
    class Clock:
        gentle = False
        at = 0.0

        def clock(self):
            return self.at

        def sleep(self, delay):
            self.at += delay

    clock = Clock()
    p = Player(clock, moves=0, shuffles=0, undos=0)
    trio = [Face(90*i, 100, 80, 80, 0) for i in range(3)]
    other = Face(360, 100, 80, 80, 2)
    bar = [Face(0, 900, 80, 80, 7)]
    p.frame = Frame([*trio, other], bar)
    p.taken = trio
    p.eye.bar = bar[0]
    p.world = type("State", (), {"bar": [7]})()
    p.shoot = lambda: np.zeros((1, 1, 3), dtype=np.uint8)
    p.live = lambda: True
    p.calm = lambda *_: True
    p.strays = lambda _: False
    p.glance = lambda _: Frame([*trio[1:], other] if clock.at < .55 or same_underneath else [other], bar)
    clicked = [(t, False) for t in trio]
    verdict, _, went = p.watch(clicked)
    assert verdict == "点中" and went == clicked
    assert .55 <= clock.at < 1.8
    assert (clock.at >= 1.5) == same_underneath


def test_tile_under_a_missed_one_has_not_landed():
    """三张同图案的一起点，全都没点上：最后一张压在第一张下面，本来就看不见，不能当成三张都进了槽、又消掉了。"""
    top, other, below, bar = Face(0, 0, 80, 80, 3), Face(300, 0, 80, 80, 3), Face(45, 0, 80, 80, 3), [Face(0, 900, 80, 80, 2)]
    clicked = [(top, False), (other, False), (below, False)]
    assert Player.landed(clicked, [2], Frame([top, other], bar, [])) == []
    assert Player.landed(clicked, [2], Frame([], bar, [])) == clicked  # 都看不见了，才是真的消掉了
    assert Player.landed(clicked, [2], Frame([other, below], [*bar, Face(90, 900, 80, 80, 3)], [])) == clicked[:1]


@pytest.mark.parametrize("at", [5, 6, 7, 8])
@pytest.mark.parametrize("landed", [False, True])
def test_mouse_moved_then_resume(landed, at, tmp_path):
    """停下的那一刻，可能正好在一口气点几张的中间；那一下点没点上，要靠画面分辨。"""

    def event(phone, x, y):
        if landed:
            FakePhone.click(phone, x, y)
        raise Stop("检测到你动了鼠标，已停止。")

    phone = Interrupted(small(3), Look(**LOOK), at=at, event=event)
    with pytest.raises(Stop, match="鼠标"):
        player(phone, tmp_path).play()
    phone.sleep(2)
    q = player(phone, tmp_path)
    assert q.play() == "won"
    assert q.steps == len(phone.tiles) and phone.wasted == 0


def test_stopping_twice_still_resumes(tmp_path):
    phone, steps = FakePhone(small(1), Look(**LOOK)), []
    for _ in range(3):
        p = player(phone, tmp_path)
        assert p.play(limit=3) == "paused"
        steps.append(p.steps)
    assert steps == [3, 6, 9]


def test_old_progress_is_ignored_on_another_board(tmp_path):
    first = FakePhone(small(3), Look(**LOOK))
    assert player(first, tmp_path).play(limit=4) == "paused"
    other = FakePhone(small(9), Look(**LOOK))
    q = player(other, tmp_path)
    assert q.play() == "won" and q.steps == len(other.tiles)


def forced(kinds: int = 7) -> list:
    """一层 4 张、一层 1 张交替，互相压死，只能按固定顺序拿；连续 7 张图案都不同，必然卡住。"""
    out, z = [], 100
    while len(out) < kinds * 3:
        for spot in ([(8, 8), (16, 8), (8, 16), (16, 16)] if z % 2 == 0 else [(12, 12)]):
            if len(out) < kinds * 3:
                out.append((*spot, z, len(out) % kinds))
        z -= 1
    return out


STUCK = forced()


def use(phone, advice):
    """代替用户按下建议的道具。"""
    {"移出": phone.use_move_out, "洗牌": phone.use_shuffle, "撤回": phone.use_undo}[advice]()


def test_items_until_it_is_solved():
    phone, used = FakePhone(STUCK, Look(**LOOK)), []

    def stuck(p, advice):
        assert len(p.world.bar) == 6
        assert advice == p.advice[0] and len(set(p.advice)) == len(p.advice)
        used.append(advice)
        use(phone, advice)
        return advice if len(used) % 2 else ""  # 说不说用了什么都一样

    p = player(phone, on_stuck=stuck, moves=19, shuffles=1, undos=1)
    assert p.play() == "won" == phone.status
    assert phone.wasted == 0
    assert (p.moves, p.shuffles, p.undos) == (19 - used.count("移出"), 1 - used.count("洗牌"), 1 - used.count("撤回"))
    assert used


def test_pressing_enter_without_using_an_item_costs_nothing():
    phone, calls = FakePhone(STUCK, Look(**LOOK)), []

    def stuck(p, advice):
        calls.append(p.shuffles)
        if len(calls) == 2:
            phone.use_shuffle()
        return "" if len(calls) < 3 else None

    with contextlib.suppress(Stop):
        player(phone, on_stuck=stuck, moves=0, shuffles=3).play()
    assert calls[:3] == [3, 3, 2][: len(calls)] and len(calls) >= 2


def test_no_items_left_stops():
    phone = FakePhone(STUCK, Look(**LOOK))
    with pytest.raises(Stop, match="走不下去"):
        player(phone, moves=0, shuffles=0).play()
    assert len(phone.bar) == 6 and phone.status == "playing"  # 停在还能救的地方，没有点到输


def test_undo_by_the_user_is_understood():
    phone, calls = FakePhone(STUCK, Look(**LOOK)), []

    def stuck(p, advice):
        calls.append(p.world.taken)
        if len(calls) == 1:
            phone.use_undo()
        else:
            phone.use_move_out()
        return ""

    p = player(phone, on_stuck=stuck, moves=19, shuffles=0)
    assert p.play() == "won"
    assert p.moves == 19 - (len(calls) - 1)
    assert p.world.taken == len(STUCK)


def tap(p, phone, i):
    """让程序点第 i 张牌。返回点完的画面。"""
    x, y = phone._place(i)
    loose = phone.tiles[i]["where"] == "out"
    p.run([(min(p.frame.loose if loose else p.frame.faces, key=lambda f: abs(f.x - x) + abs(f.y - y)), loose)], False)
    p.confirm()
    return p.canvas


def press(p, phone, item, img):
    """用户按了道具，程序重新读画面。"""
    p.on_stuck = lambda *_: item() or ""
    p.count_items(img)
    return p.rescue(img, Answer([]), [])


# 两摞盲堆（每张只错开 1 个单位），旁边四张单牌。图案都不一样，点 6 张就卡住
PILES = [(x, 8 + k, k, (t + 8 - k) % 17) for x, t in ((24, 0), (32, 9)) for k in range(9)] + [(8 * i, 40, 0, 13 + i) for i in range(4)]


def test_undo_on_a_blind_pile():
    phone = FakePhone(PILES, Look(**LOOK))
    p = player(phone)
    p.begin()
    for i in (8, 7, 17, 16, 15, 6):  # 从两摞的顶上往下点
        img = tap(p, phone, i)
    answer, _, _ = p.think(img)
    assert answer.options == [] and answer.undo >= 0
    kind = p.world.last.kind

    img = press(p, phone, phone.use_undo, img)
    assert (p.undos, p.moves, p.shuffles) == (0, 2, 1) and p.world.taken == 5
    answer, faces, sit = p.think(img)
    back = sit.tiles[sit.held]
    assert back.lit and back.kind == kind
    below = next(t for t in sit.tiles if (t.x, t.y) == (back.x, back.y - 1))
    assert not below.lit and below.kind >= 0  # 看见过底下那张，还记得
    assert len(sit.tiles) + sum(max(0, t.pile) for t in sit.tiles) == phone.left()  # 每张牌正好算一次
    assert answer.options and sit.held not in [o.tile for o in answer.options]

    img = tap(p, phone, 6)  # 又拿走它，再洗牌：以前记得的图案不能再用
    press(p, phone, phone.use_shuffle, img)
    assert p.shuffles == 0 and p.world.taken == 6
    bright = {p.eye.cell(f): f.kind for f in p.frame.faces}
    assert all(s.kind == bright.get((s.x, s.y), -1) for s in p.world.layout.spots if not s.gone)


def test_undo_of_a_tile_that_had_been_moved_out():
    phone = FakePhone([(8 * (i % 6), 8 * (i // 6), 0, i % 12) for i in range(24)], Look(**LOOK))
    p = player(phone, moves=2)
    p.begin()
    for first in (0, 6):  # 移出两次，第二次的三张叠在第一次的上面
        for i in range(first, first + 3):
            img = tap(p, phone, i)
        img = press(p, phone, phone.use_move_out, img)
    assert p.moves == 0 and len(p.world.buried) == 3
    top = next(i for i, t in enumerate(phone.tiles) if t["where"] == "out" and i >= 6)
    img = tap(p, phone, top)
    assert len(p.world.buried) == 2 and len(p.world.bar) == 1
    _, _, sit = p.think(img)
    assert sit.last == -1  # 不知道实机会把它放回哪里，所以不建议撤回
    img = press(p, phone, phone.use_undo, img)
    assert len(p.world.buried) == 3 and p.world.bar == [] and p.world.taken == 6 and p.undos == 0
    p.on_stuck = None
    _, _, sit = p.think(img)
    assert sum(t.x >= 1000 for t in sit.tiles) == 6


def test_items_left_are_remembered_unless_told_otherwise(tmp_path, monkeypatch):
    phone = FakePhone(small(1), Look(**LOOK))
    assert player(phone, tmp_path, moves=1, shuffles=0).play(limit=2) == "paused"
    p = player(phone, tmp_path)
    p.begin()
    assert (p.steps, p.moves, p.shuffles, p.undos) == (2, 2, 1, 1)  # 没说的话，看按钮
    monkeypatch.setattr("player.buttons", lambda img: {})
    p = player(phone, tmp_path)
    p.begin()
    assert (p.steps, p.moves, p.shuffles, p.undos) == (2, 1, 0, 1)  # 按钮也认不出，就按上次的
    q = player(phone, tmp_path, undos=0, moves=2)
    q.begin()
    assert (q.steps, q.moves, q.shuffles, q.undos) == (2, 2, 0, 0)


def test_revive_by_the_user_is_understood():
    phone, calls = FakePhone(STUCK, Look(**LOOK)), []

    def stuck(p, advice):
        calls.append(len(p.world.bar))
        phone.use_revive()
        return "复活" if len(calls) % 2 else ""

    p = player(phone, on_stuck=stuck, moves=19, shuffles=0)
    assert p.play() == "won" == phone.status
    assert p.moves == 19 - len(calls)
    assert p.world.taken == len(STUCK) and phone.wasted == 0


def test_layout_is_remembered(tmp_path):
    shape = [t[:3] for t in small(4)]
    first = FakePhone(deal(shape, 4, seed=1), Look(**LOOK))
    p = player(first, tmp_path)
    assert p.play() == "won"
    assert len(p.world.layout.spots) == len(shape)

    heard = []
    second = FakePhone(deal(shape, 4, seed=2), Look(**LOOK))
    q = player(second, tmp_path, say=heard.append)
    img = q.begin()
    assert any("见过这个布局" in h and "完整" in h for h in heard)
    _, _, sit = q.think(img)
    assert len(sit.tiles) == len(shape) and sit.hidden == 0  # 一开局就知道下面所有的位置
    # 位置和压盖关系都要对
    ox = min(t[0] for t in shape) - min(t.x for t in sit.tiles)
    oy = min(t[1] for t in shape) - min(t.y for t in sit.tiles)
    assert sorted((t.x + ox, t.y + oy) for t in sit.tiles) == sorted((x, y) for x, y, _ in shape)
    assert player(second, tmp_path).play() == "won"


def test_a_tile_found_between_two_known_ones():
    """记过的两张中间又露出一张：下面的依次往下挪，上下顺序不乱。"""
    lay = Layout([])
    lay.add_bright(0, 0).gone = True
    lay.add_bright(4, 0).gone = True  # 被 (0, 0) 压着，已经拿走
    for x in (8, 12, 16):  # 停下时看得见的暗牌，一张压着一张
        lay.add_dim(x, 0)
    middle = lay.add_bright(10, 0)
    level = {s.x: s.level for s in lay.spots}
    assert middle.level == 3 and level == {0: 1, 4: 2, 10: 3, 8: 4, 12: 5, 16: 6}


def test_wrong_memory_does_not_break_the_game(tmp_path):
    # 开局看起来一样，下面的牌却不同
    top = [(8 * i + 8, 8 * j + 8, 5, (i + j) % 3) for i in range(5) for j in range(3)]
    a = top + [(8 * i + 12, 12, 1, i % 3) for i in range(3)]
    b = top + [(8 * i + 8, 20, -z, i % 3) for i in range(3) for z in range(4)]
    assert player(FakePhone(a, Look(**LOOK)), tmp_path).play() == "won"
    phone = FakePhone(b, Look(**LOOK))
    try:
        result = player(phone, tmp_path).play()
    except Stop as e:
        result = str(e)
    assert result == phone.status == "won"


def test_stops_before_the_next_level():
    phone = FakePhone(small(5, groups=5, kinds=3), Look(**LOOK))
    phone.next_level = small(6)
    p = player(phone)
    assert p.play() == "won"
    assert phone.status == "playing" and phone.clicks == 15  # 新的一关一张都没点


def test_next_level_starts_afresh(tmp_path):
    """下一关的牌和这一关对不齐也没关系：过关后不接着用上一关的网格和记录。"""
    first = small(5, groups=5, kinds=3)
    phone = FakePhone(first, Look(**LOOK))
    phone.next_level = [(x + 0.45, y + 2.6, z, t) for x, y, z, t in small(6)]
    p = player(phone, tmp_path)
    assert p.play() == "won"
    phone.sleep(3)
    q = player(phone, tmp_path)
    assert len(json.loads(p.path.read_text())["spots"]) == len(first)
    assert q.play() == "won" == phone.status
    assert q.steps == len(phone.tiles) and q.path != p.path and phone.wasted == 0


@pytest.mark.parametrize("seed", range(3))
def test_colour_changing_tiles(seed):
    phone = FakePhone(small(seed, groups=12), Look(**LOOK), seed)
    phone.change_kind = True
    try:
        result = player(phone, moves=0, shuffles=0).play()
    except Stop as e:
        result = str(e)
    assert (result == "won") == (phone.status == "won")
    assert phone.wasted == 0 and phone.status != "lost"


def test_not_in_a_level():
    phone = FakePhone(small(1), Look(**LOOK))
    phone.tiles = []
    phone.order = []
    with pytest.raises(Stop, match="没认出牌"):
        player(phone).play()
    assert phone.clicks == 0


def test_step_limit():
    phone = FakePhone(small(1), Look(**LOOK))
    assert player(phone).play(limit=3) == "paused"
    assert phone.clicks == 3


@pytest.mark.parametrize("extra", [{}, dict(buttons=((120, 1560), (600, 1560))), dict(bar_scale=0.88), dict(bar_scale=1.12)])
def test_starting_in_the_middle_of_a_game(extra):
    phone = FakePhone(small(2), Look(**LOOK, **extra))
    side = 8 * phone.look.unit
    for _ in range(4):  # 用户自己先点了几张
        i = next(i for i in reversed(phone.order) if phone.tiles[i]["where"] == "board" and not phone.covered(i))
        x, y = phone._place(i)
        phone.click(x + side / 2, y + side / 2)
        phone.sleep(1)
    held = len(phone.bar)
    assert held
    p = player(phone, moves=0, shuffles=0)
    p.begin()
    assert len(p.world.bar) == held and not p.frame.loose
    p.say = print
    try:
        result = player(phone, moves=0, shuffles=0).play()
    except Stop as e:
        result = str(e)
    assert result == "won" or "走不下去" in result
    assert phone.wasted == 0


@pytest.mark.parametrize("scale", [0.85, 0.94, 1.07, 1.15])
def test_tiles_in_the_bar_may_be_smaller_or_larger(scale):
    phone = FakePhone(small(1), Look(**LOOK, bar_scale=scale))
    assert player(phone).play() == "won" == phone.status
    assert phone.wasted == 0


def test_buttons_that_look_like_tiles_are_ignored():
    phone = FakePhone(small(1), Look(**LOOK, buttons=((60, 1560), (360, 1560), (640, 180))))
    p = player(phone)
    assert p.play() == "won" == phone.status
    assert phone.wasted == 0 and len(p.eye.album.kinds) == 4


# ---------------------------------------------------------------- 镜像卡住、求解器出错、被强行关掉


def frozen(phone, after: int, seconds: float, late: float = 0.0) -> None:
    """点了 after 下、再过 late 秒以后，镜像的画面卡住 seconds 秒：手机那边照常，只是看不见。"""
    click = phone.click

    def tap(x, y):
        click(x, y)
        if phone.clicks >= after and phone.freeze[0] < 0:
            phone.freeze = phone.now + late, phone.now + late + seconds

    phone.click = tap


@pytest.mark.parametrize("after, late", [(3, 0), (6, 0.1), (9, 0.2), (12, 0.3), (5, 0.15), (8, 0.25), (11, 0.05)])
@pytest.mark.parametrize("seconds", [1.5, 3.5, 6.0])
def test_frozen_mirror_is_not_a_missed_click(after, late, seconds):
    """画面冻住几秒，有时正好牌还飞在半空，点击其实都生效了：不能急着再点一次，不然就点到下面的牌了；也不能把半空的牌当成停稳了。"""
    phone, said = FakePhone(small(2), Look(**LOOK), seed=2, lag=0.05), []
    frozen(phone, after, seconds, late)
    p = player(phone, say=said.append)
    assert p.play() == "won" == phone.status and not any("不一样" in s for s in said)
    assert phone.freeze[0] > 0 and phone.wasted == 0 and phone.clicks == p.steps == len(phone.tiles)


@pytest.mark.parametrize("known, hold", [(True, 2.0), (False, 0.2)])
def test_a_tile_stuck_in_the_air_is_not_the_bar(known, hold, tmp_path):
    """点第一张的时候画面卡住，牌停在半空：不能把那里当成槽，不管以前记没记过槽在哪里。认错了，这一局后面全乱。"""
    learn = FakePhone(small(3), Look(**LOOK), 3)
    player(learn, tmp_path).play(4)
    (tmp_path / "session.pkl").unlink()
    if not known:
        (tmp_path / "screen.json").unlink()
    phone = FakePhone(small(2), Look(**LOOK), seed=2, fly=0.8)
    frozen(phone, 1, hold, 0.55)
    p = player(phone, tmp_path)
    assert p.play() == "won" == phone.status and phone.freeze[0] > 0 and phone.wasted == 0
    assert abs(json.loads((tmp_path / "screen.json").read_text())["bar"][1] - phone.look.bar_top) < 12


def test_says_so_when_the_picture_does_not_keep_up():
    """点完好几秒画面都没跟上：说一声，免得用户以为死机了，去碰鼠标。"""
    phone, said = FakePhone(small(2), Look(**LOOK), seed=2, fly=0.8), []
    frozen(phone, 5, 7.0, 0.05)
    assert player(phone, say=said.append).play() == "won" and sum("先别动鼠标" in t for t in said) == 1
    phone, said = FakePhone(small(2), Look(**LOOK), seed=2, fly=0.8), []
    assert player(phone, say=said.append).play() == "won" and not any("先别动鼠标" in t for t in said)


@pytest.mark.parametrize("dy", [0, 1, 3])
def test_a_pile_right_under_the_last_tile(dy):
    """最后一张底下还正好压着几张没算到的：接着打，不能宣布打完了。"""
    flat = [(8 * (i % 3) + 24, 8 * (i // 3) + 8, 0, 3 + i // 3) for i in range(9)]
    phone = FakePhone(flat + [(8, 8 + dy * i, i, [1, 1, 1, 0, 0, 0][i]) for i in range(6)], Look(**LOOK))
    assert player(phone).play() == "won" == phone.status


@pytest.mark.parametrize("seconds", [9.0, 20.0])
def test_frozen_for_very_long(seconds):
    """两层牌，一口气点了好几张，画面冻住很久：补点的话正好点到下面那张，槽就满了。没有把握就一直等。"""
    tiles = [(10 * (i % 6), 10 * (i // 6), 1, i % 8) for i in range(24)] + [(10 * (i % 6), 10 * (i // 6), 0, (i + 3) % 8) for i in range(24)]
    phone, said = FakePhone(tiles, Look(unit=9.77, left=86.0, jpeg=100), 1, lag=0.1, fly=0.7, vanish=0.4), []
    frozen(phone, 2, seconds, 0.02)
    p = player(phone, rollouts=150, say=said.append)
    assert p.play(16) == "paused" and phone.status == "playing" and phone.wasted == 0 and phone.clicks == p.steps == 16
    assert not any("没有生效" in t for t in said)


def test_tiles_in_the_air_are_not_cleared():
    """槽里比预想的少了三张，可它们各不一样：那是还在飞，不是消掉了。只有一张变了图案，才算数。"""
    p = player(FakePhone(ROW, Look(**LOOK), 1))
    bar = lambda *kinds: Frame([], [Face(60.0 * i, 0.0, 50.0, 50.0, k) for i, k in enumerate(kinds)], [])
    assert p.lacking([4, 0, 1], bar()) and p.lacking([4, 0, 1], bar(4)) and p.lacking([5, 5, 1], bar(1))
    assert not p.lacking([4, 0, 1], bar(4, 0, 1)) and not p.lacking([4, 0, 1], bar(4, 0, 2)) and not p.lacking([5, 5, 1, 3], bar(1))  # 最后一种：点的其实是第三张 5


@pytest.mark.parametrize("seed", [7, 8, 9])
@pytest.mark.parametrize("seconds", [3.5, 5.0])
def test_frozen_on_three_of_a_kind(seed, seconds):
    """正好冻在槽里摆着三张一样的那一刻：那不是停稳了，不能当真。"""
    phone, bars = FakePhone(deal(daily_shape(random.Random(seed)), seed=seed, neat=True), Look(unit=9.4, left=88.0, jpeg=88), seed, lag=0.05), []
    look = phone.capture

    def capture():
        if phone.freeze[0] < 0 and phone.fading and len(phone.bar) >= 4:
            phone.freeze = phone.now, phone.now + seconds
        return look()

    phone.capture, p = capture, player(phone, rollouts=200)
    think = p.think
    p.think = lambda img: bars.append(list(p.world.bar)) or think(img)
    assert p.play(45) == "paused" and phone.freeze[0] > 0
    assert all(b.count(k) < 3 for b in bars for k in b) and phone.wasted == 0 and phone.crowd < 7


def test_solver_trouble_is_tried_again(monkeypatch, tmp_path):
    """求解器偶尔崩一次：换个种子再想，照样打完。一直崩就停下来说清楚，进度留着。"""
    import solver

    real, calls = solver.decide, []

    def shaky(sit, *a, **kw):
        calls.append(sit.mind)
        if len(calls) % 3:
            raise RuntimeError("求解器异常退出（-11）")
        return real(sit, *a, **kw)

    monkeypatch.setattr(solver, "decide", shaky)
    phone = FakePhone(small(0), Look(**LOOK), seed=0)
    p = player(phone, tmp_path, log=tmp_path / "log")
    assert p.play() == "won" and not any(m for m in calls[1::3]) and list((tmp_path / "log").glob("求解器出错*.pkl"))

    monkeypatch.setattr(solver, "decide", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("坏了")))
    phone = FakePhone(small(1), Look(**LOOK), seed=1)
    with pytest.raises(Blocked, match="求解器出错了（坏了）"):
        player(phone, tmp_path).play()


def test_last_resort_when_the_solver_keeps_failing(monkeypatch):
    """同一个局面怎么都让求解器出错，多半是之前记下来的东西有矛盾：最后只告诉它眼前的牌，再试一次。"""
    import solver

    real, seen = solver.decide, []

    def picky(sit, *a, **kw):
        seen.append(sit)
        if sit.past:
            raise RuntimeError("求解器异常退出（-11）")
        return real(sit, *a, **kw)

    monkeypatch.setattr(solver, "decide", picky)
    phone = FakePhone(small(0), Look(**LOOK), seed=0)
    assert player(phone).play() == "won" == phone.status
    assert any(s.past for s in seen) and all(s.last == -1 and not s.mind for s in seen if not s.past)


def test_too_many_pictures_only_warns(tmp_path):
    phone, said = FakePhone(small(0), Look(**LOOK), seed=0), []
    p = player(phone, say=said.append)
    p.begin()
    more = lambda n: [v.extend([v[0]] * n) for v in (p.eye.album.kinds, p.eye.album.count, p.eye.album.whole)]
    more(24)
    assert p.think(phone.capture())[0].options and p.think(phone.capture())[0].options
    assert sum("明显偏多" in s for s in said) == 1
    more(12)
    with pytest.raises(Stop, match="肯定有问题"):
        p.think(phone.capture())


class Killed(BaseException):
    """进程被强行关掉：什么都来不及收拾。"""


@pytest.mark.parametrize("at", [4, 7, 10])
def test_killed_without_warning_then_resume(at, tmp_path, monkeypatch):
    """被强行关掉，来不及存进度：每一步都存着，下次照样接着玩。"""

    def event(phone, x, y):
        raise Killed

    phone = Interrupted(small(4), Look(**LOOK), seed=4, at=at, event=event)
    p = player(phone, tmp_path)
    monkeypatch.setattr(p, "save", lambda: None)
    with pytest.raises(Killed):
        p.play()
    phone.sleep(3)
    said = []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and "接着上次的进度" in said[0]
    assert p.steps == len(phone.tiles) and not (tmp_path / "session.tmp").exists()


def test_resumes_after_the_notification_leaves(tmp_path):
    """重新开始的时候，上次那副牌正被通知挡着几张：等它走开再接着玩，不能当成新的一局。"""
    phone = FakePhone(small(4), Look(**LOOK), seed=4)
    assert player(phone, tmp_path).play(6) == "paused"
    phone.banner_height, phone.banner_until, said = 330, phone.now + 6, []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status
    assert "接着上次的进度继续（已走 6 步）" in said[0] and p.steps == len(phone.tiles)


def test_resumes_after_the_user_played_on(tmp_path):
    """停下以后用户自己点了三张消掉：看得出来，接着玩，账也不乱。"""
    phone = FakePhone([(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(15)], Look(**LOOK))
    assert player(phone, tmp_path).play(3) == "paused"
    left = [i for i, t in enumerate(phone.tiles) if t["where"] == "board"]
    kind = phone.tiles[left[0]]["t"]
    for i in [i for i in left if phone.tiles[i]["t"] == kind][:3]:
        x, y = phone._place(i)
        phone.click(x + 40, y + 40)
        phone.sleep(0.6)
    said = []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status
    assert "停下以后你自己点过几张牌" in said[0] and "接着上次的进度" in said[1] and p.world.taken == 15


def test_stopped_just_before_the_next_level(tmp_path):
    """第一关最后一张刚点出去，还没核对就停了；再运行时已经是第二关：不能接着第一关的进度玩。"""
    phone = FakePhone([(10 * (i % 6), 10 * (i // 6), 0, i // 3) for i in range(12)], Look(**LOOK), 1, lag=0.05)
    phone.next_level, click = small(6), phone.click

    def tap(x, y):
        click(x, y)
        if phone.clicks == 12:
            raise Stop("检测到你动了鼠标，已停止。")

    phone.click = tap
    with pytest.raises(Stop, match="鼠标"):
        player(phone, tmp_path).play()
    phone.click = click
    phone.sleep(5)
    said = []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and p.steps == len(phone.tiles) and not p.used
    assert not any("接着上次" in t for t in said) and phone.wasted == 0


ROW = [(10 * (i % 6), 10 * (i // 6), 0, i // 3) for i in range(12)]


def test_progress_of_a_finished_level_is_not_the_next_one(tmp_path):
    """上次停下时场上已经没有牌、槽里还剩两张（旧版漏记了移出的最后一张，留下的就是这样）：今天的新牌不能当成“用过移出”接着玩。"""
    phone = FakePhone(ROW, Look(**LOOK), 1)
    p = player(phone, tmp_path)
    assert p.play(11) == "paused" and len(p.world.bar) == 2
    file = tmp_path / "session.pkl"
    old = pickle.loads(file.read_bytes())
    old["frame"].faces.clear()
    file.write_bytes(pickle.dumps(old))
    phone, said = FakePhone(small(6), Look(**LOOK), 6), []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and not p.used and p.steps == len(phone.tiles)
    assert not any("接着上次" in t or "停下以后" in t for t in said)


def test_a_sea_of_new_tiles_is_not_an_item(tmp_path):
    """移出来的只有三张：凭空多了一大片牌，就不是用过道具。"""
    phone = FakePhone(ROW, Look(**LOOK), 1)
    p = player(phone, tmp_path)
    p.play(11)
    new = p.eye.look(FakePhone(small(6), Look(**LOOK), 6).capture(), learn=False)
    p.frame = Frame([], p.frame.bar, [])
    assert len(new.faces) + len(new.loose) >= 5 and p.item_used(new) == ""
    few = Frame([], [], [Face(f.x, f.y, f.w, f.h, k) for f, k in zip(new.faces[:2], p.world.bar)])
    assert p.item_used(few) == "移出"


def test_tiles_under_the_last_clicks_are_not_out_of_nowhere(tmp_path):
    """停下的那一刻点掉了几张，它们下面露出来的牌不算凭空多出来的：移出、复活过还是看得出来。"""
    phone = FakePhone(small(6), Look(**LOOK), 6)
    p = player(phone, tmp_path)
    p.play(3)
    side, tall = p.frame.faces[0].w, p.frame.faces[0].h
    at = lambda x, y, k=-1: Face(x, y, side, tall, k)
    tiles = [at(100 + 2 * side * i, 300) for i in range(3)]  # 刚点掉的三张，每张下面都露出两张
    under = [at(t.x + d, t.y + side / 2) for t in tiles for d in (-side / 2, side / 2)]
    p.frame, p.world.bar = Frame([], [], []), [0, 1, 2]
    out = Frame(under, [], [at(100 + 2 * side * i, 1000, i) for i in range(3)])
    assert p.item_used(out, tiles) == "移出" and p.item_used(out) == ""


def test_next_level_starts_with_every_item_unused(tmp_path):
    """按钮有一个是暗的，就不是新的一关：是这一局用过道具，场上才忽然多出几张。"""
    phone = FakePhone(ROW, Look(**LOOK), 1)
    p = player(phone, tmp_path)
    p.play(11)
    old, phone = dict(eye=p.eye, frame=Frame([], [], []), pending=[]), FakePhone(small(6), Look(**LOOK), 6)
    assert Player.next_board(phone.capture(), old)
    phone.items["移出"] = 0
    assert not Player.next_board(phone.capture(), old)


def test_unreadable_board_keeps_the_progress(tmp_path, monkeypatch):
    """进度接不上，新的牌局又没认出来（只露出一两张）：旧进度先留着，下次再试，别收走了事。"""
    phone = FakePhone(small(6), Look(**LOOK), 6)
    player(phone, tmp_path).play(3)
    p = player(phone, tmp_path)
    monkeypatch.setattr(p, "pick_up", lambda img, old: None)
    monkeypatch.setattr(p, "study", lambda img: (img, Frame([], [])))
    with pytest.raises(NoBoard):
        p.begin()
    assert (tmp_path / "session.pkl").exists() and not (tmp_path / "session-old.pkl").exists()


@pytest.mark.parametrize("scene", ["用户点掉了最后一张", "过关动画还在放"])
def test_next_level_shows_up_while_away(scene, tmp_path):
    """停下时只差一点就过关了。再运行时：剩的那张用户自己点掉了，或者过关动画还在放，过一会儿才摆出第二关。"""
    phone = FakePhone(ROW, Look(**LOOK), 1, lag=0.05)
    if scene == "用户点掉了最后一张":
        phone.next_level = small(6)
        assert player(phone, tmp_path).play(11) == "paused"
        x, y = phone._place(next(i for i, t in enumerate(phone.tiles) if t["where"] == "board"))
        phone.click(x + 40, y + 40)
        phone.sleep(5)
    else:
        click, settle, won = phone.click, phone._settle, []

        def tap(x, y):
            click(x, y)
            if phone.clicks == 12:
                raise Stop("检测到你动了鼠标，已停止。")

        def slow():
            settle()
            if phone.status == "won" and not won:
                won.append(phone.now)
            if len(won) == 1 and phone.now > won[0] + 2.5:
                won.append(phone.now)
                phone._load(small(6))

        phone.click, phone._settle = tap, slow
        with pytest.raises(Stop, match="鼠标"):
            player(phone, tmp_path).play()
        phone.click = click
        phone.sleep(1)
    p, said = None, []
    for _ in range(4):  # 画面上还没有牌的时候会停下来说一声，带路的看到牌再叫它
        p = player(phone, tmp_path, say=said.append)
        with contextlib.suppress(NoBoard):
            assert p.play() == "won" == phone.status
            break
        phone.sleep(1)
    assert p.steps == len(phone.tiles) == 24 and not p.used and phone.wasted == 0 and not any("接着上次" in t for t in said)


def test_restarted_before_the_screen_catches_up(tmp_path):
    """刚点完就断了，马上又重新开始：画面慢了一秒，看着像没点上，不能急着再点一次。"""

    def event(phone, x, y):
        FakePhone.click(phone, x, y)
        phone.freeze = phone.now, phone.now + 2.5
        raise Killed

    phone = Interrupted(small(4), Look(**LOOK), seed=4, at=7, event=event)
    p = player(phone, tmp_path)
    with pytest.raises(Killed):
        p.play()
    p = player(phone, tmp_path)
    assert p.play() == "won" == phone.status and phone.wasted == 0 and p.steps == phone.clicks == len(phone.tiles)


def test_one_failure_does_not_throw_the_progress_away(tmp_path, monkeypatch):
    """接着玩的时候碰巧出了一次错（比如截图失败了一下）：再试一次，进度不能丢。"""
    phone, said, real, calls = FakePhone(small(4), Look(**LOOK), seed=4), [], Player.pick_up, []
    player(phone, tmp_path).play(6)

    def shaky(self, img, old):
        calls.append(1)
        out = real(self, img, old)  # 已经换成存下来的进度了，才出错
        if len(calls) == 1:
            raise OSError("截图失败")
        return out

    monkeypatch.setattr(Player, "pick_up", shaky)
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and "接着上次的进度继续（已走 6 步）" in said[0] and p.steps == len(phone.tiles)


@pytest.mark.parametrize("what, n", [("study", 2), ("study", 3), ("capture", 9), ("capture", 11), ("capture", 34), ("capture", 71), ("click", 1), ("click", 4), ("click", 9)])
def test_interrupted_anywhere_then_resume(what, n, tmp_path):
    """Ctrl+C 按在哪一刻都行：再运行一次，走过几张、槽里有什么都对得上，不会多记也不会少记，更不会当成用过道具。"""
    phone, count = FakePhone(small(n % 7), Look(**LOOK), n % 7, lag=0.05), []
    p = player(phone, tmp_path)
    who = p if what == "study" else phone
    real = getattr(who, what)

    def cut(*a):
        out = real(*a) if what == "click" else None
        count.append(1)
        if len(count) == n:
            raise KeyboardInterrupt
        return out if what == "click" else real(*a)

    setattr(who, what, cut)
    with pytest.raises(KeyboardInterrupt):
        p.play()
    setattr(who, what, real)
    phone.sleep(3)
    q = player(phone, tmp_path)
    q.begin()
    assert q.world.taken == phone.clicks and not q.used and sorted(q.world.bar) == sorted(f.kind for f in q.eye.look(phone.capture(), learn=False).bar)
    assert q.play() == "won" == phone.status and phone.wasted == 0


def test_unusable_progress_does_not_crash(tmp_path):
    """存的进度读得出来，却是用不了的（比如别的版本存的）：说一声，重新认一遍。"""
    phone, said = FakePhone(small(4), Look(**LOOK), seed=4), []
    player(phone, tmp_path).play(4)
    file = tmp_path / "session.pkl"
    old = pickle.loads(file.read_bytes())
    del old["eye"].album.kinds
    file.write_bytes(pickle.dumps(old))
    phone.sleep(3)
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and any("上次的进度用不了" in t for t in said)


def test_snowflakes_are_not_new_pictures():
    """冬天的皮肤：画面上一直飘着雪花，压过哪张牌，哪张就变一点样子。不能一会儿学成一种新图案，也不能老停下来等。"""

    class Snow(FakePhone):
        def capture(self):
            img, r = np.array(super().capture()), random.Random(5)
            h, w = img.shape[:2]
            for _ in range(40):
                x, y, v, s = r.uniform(0, w), r.uniform(0, h), r.uniform(60, 160), r.uniform(0.6, 1.2)
                cv2.circle(img, (int(x + 12 * np.sin(self.now + y)), int((y + v * self.now) % h)), round(4 * s), (255, 255, 255), -1, cv2.LINE_AA)
            return img

    phone = Snow(deal(daily_shape(random.Random(3)), seed=3, neat=True), REAL, seed=1)
    p, shown = player(phone, rollouts=200), set()  # shown：露出来过的有哪几种
    think = p.think
    p.think = lambda img: shown.update(t["t"] for i, t in enumerate(phone.tiles) if t["where"] != "board" or not phone.covered(i)) or think(img)
    assert p.play(30) == "paused" and phone.clicks == p.steps == 30 and phone.clock() < 60
    assert len(p.eye.album.kinds) <= len(shown)


def test_unmatched_progress_is_kept_aside(tmp_path):
    phone = FakePhone(small(4), Look(**LOOK), seed=4)
    player(phone, tmp_path).play(4)
    assert player(FakePhone(small(5), Look(**LOOK), seed=5), tmp_path).play() == "won"
    assert (tmp_path / "session-old.pkl").exists() and not (tmp_path / "session.pkl").exists()


@pytest.mark.parametrize("off", [-70, 60, 0])
def test_bar_is_not_where_it_used_to_be(off, tmp_path):
    """记着的槽的位置不对了（游戏改了版面），或者那个文件坏了：第一张点下去就看出来，重新找。"""
    phone = FakePhone(small(3), Look(**LOOK), seed=3)
    b = json.loads(((player(phone, tmp_path).play(3) and tmp_path) / "screen.json").read_text())
    (tmp_path / "session.pkl").unlink()
    (tmp_path / "screen.json").write_text(json.dumps({**b, "bar": [b["bar"][0], b["bar"][1] + off, *b["bar"][2:]]}) if off else "{")
    phone = FakePhone(small(3), Look(**LOOK), seed=3)
    p = player(phone, tmp_path)
    assert p.play() == "won" == phone.status and p.steps == phone.clicks == len(phone.tiles)


def test_shuffle_shows_up_late():
    """洗牌：按钮先变暗，牌面过一会儿才换。要等换完了再看，不能照旧图案判死刑。"""
    phone, late = FakePhone(STUCK, Look(**LOOK)), []
    p = player(phone, rollouts=300, moves=0, undos=0, shuffles=1)
    real = phone.use_shuffle

    def stuck(p, advice):
        if late:
            return None  # 只看第一次
        settle, done = phone._settle, []

        def slowly():
            settle()
            if phone.now > late[0] and not done:
                done.append(1)
                real()

        late.append(phone.now + 1.5)
        phone._settle, phone.items["洗牌"] = slowly, 0
        return "洗牌"

    p.on_stuck = stuck
    before = []
    done = p.item_done
    p.item_done = lambda item, now: before.append((item, p.changed(now))) or done(item, now)
    with contextlib.suppress(Stop):
        p.play()
    assert ("洗牌", True) in before, before


def test_two_pictures_that_differ_only_in_the_middle(monkeypatch):
    """两种图案整体几乎一样，只有中间一小块的颜色不同：不能当成一种。"""
    import fakegame

    draw = fakegame._icon.__wrapped__

    def icon(ch, size):
        im = draw("🥕", size).copy()
        if ch == "🌽":
            ImageDraw.Draw(im).ellipse([im.width * 0.38, im.height * 0.38, im.width * 0.62, im.height * 0.62], fill=(40, 90, 235, 255))
        return im if ch in "🥕🌽" else draw(ch, size)

    monkeypatch.setattr(fakegame, "_icon", icon)
    fakegame._tile.cache_clear()
    try:
        phone = FakePhone([(10 * (i % 6), 10 * (i // 6), 0, i % 3) for i in range(18)], Look(**LOOK))
        p = player(phone)
        assert p.play() == "won" == phone.status and len(p.eye.album.kinds) == 3
    finally:
        fakegame._tile.cache_clear()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("corner", [(-1, -1), (1, -1), (-1, 1), (0, -1)])
def test_toast_over_a_corner_is_not_a_new_picture(seed, corner):
    """“只剩一半了！”的提示条压着几张牌的一角，两秒后消失：那不是新图案，牌也没有变。"""
    phone = FakePhone(small(seed), Look(**LOOK), seed=seed)
    click = phone.click

    def tap(x, y):
        click(x, y)
        lit = [i for i in phone.order if phone.tiles[i]["where"] == "board" and not phone.covered(i)]
        if phone.clicks >= 5 and not phone.toast and lit:
            x, y = phone._place(lit[-1])
            side, (a, b) = 8 * LOOK["unit"], corner
            left = x - 420 + 0.28 * side if a < 0 else x + 0.72 * side if a > 0 else x - 100
            phone.toast = left, y - 80 + 0.28 * side if b < 0 else y + 0.72 * side, 420, 80, phone.now + 0.2, phone.now + 2.4

    phone.click = tap
    p = player(phone)
    assert p.play() == "won" == phone.status and phone.toast
    assert len(p.eye.album.kinds) == len({t["t"] for t in phone.tiles}) and phone.wasted == 0


def test_toast_at_the_very_beginning():
    """一开局就有提示条压着：等它走开再认牌。"""
    phone = FakePhone(small(1), Look(**LOOK), seed=1)
    x, y = phone._place(phone.order[-1])
    phone.toast = x - 200, y - 60, 420, 80, 0.0, 2.5
    p = player(phone)
    assert p.play() == "won" == phone.status and len(p.eye.album.kinds) == len({t["t"] for t in phone.tiles})


def test_flickering_card_is_still_clicked():
    """要点的牌上一直有东西在闪：认得出还是那张牌，就照点，不会没完没了地等。"""
    phone = FakePhone(small(2), Look(**LOOK), seed=2)
    look = phone.capture

    def capture():
        img = np.array(look())
        for i in range(len(phone.tiles)):
            if phone.tiles[i]["where"] == "board" and not phone.covered(i):
                x, y = phone._place(i)
                img[int(y + 30) : int(y + 46), int(x + 30) : int(x + 46)] = 255 if int(phone.now * 10) % 2 else 120
        return img

    p = player(phone)
    p.begin()
    phone.capture = capture
    f = p.frame.faces[0]
    phone.sleep(1)
    p.balked = 2
    assert [g for g, _ in p.press([(f, False)], p.canvas)] == [f] and phone.clicks == 1


def test_a_card_that_was_never_there_is_forgotten(tmp_path):
    """存下的进度里多记了一张不存在的牌，槽里都对：以看到的为准接着玩，不能说成“你用过洗牌”。"""
    phone = FakePhone(small(4), Look(**LOOK), seed=4)
    p = player(phone, tmp_path)
    assert p.play(6) == "paused"
    f = p.frame.faces[0]
    p.frame.faces.append(Face(f.x + 9.5 * LOOK["unit"] * 8, f.y, f.w, f.h, f.kind))
    p.store()
    said = []
    p = player(phone, tmp_path, say=said.append)
    assert p.play() == "won" == phone.status and "接着上次的进度继续（已走 6 步）" in said[0] and not p.world.mixed
