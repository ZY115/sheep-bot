"""确定性反例。独立穷举只看各列顶牌，消除用计数法实现，对照 C++ 的选择。"""
from collections import Counter
from dataclasses import replace
from functools import lru_cache

import pytest

from player import Player
from solver import Tile, Situation, decide, push
from world import Layout, World


def columns(values, width):
    # 相邻层错开半张，每张牌至少露出一半。没有跨列遮挡。
    return [Tile(12 * (i % width), 4 * (i // width), 10 - i // width, k, lit=i < width)
            for i, k in enumerate(values)]


def winning_starts(values, width, bar, revive=False):
    @lru_cache(None)
    def win(cols, row):
        if len(row) >= 7:
            return False
        if not any(cols):
            return not row
        for i, col in enumerate(cols):
            if col:
                k = col[0]
                new = tuple(t for t in row if t != k) if row.count(k) == 2 else tuple(sorted((*row, k)))
                if win(cols[:i] + (col[1:],) + cols[i + 1:], new):
                    return True
        return False

    starts = []
    for i in range(width):
        cols = tuple(tuple(values[j::width][int(j == i):]) for j in range(width))
        k, row = values[i], list(bar)
        if row.count(k) == 2:
            row = [t for t in row if t != k]
        else:
            row.insert(row.index(k) + 1 if k in row else len(row), k)
        if revive:
            assert len(row) == 7
            cols += tuple((t,) for t in row[:3])
            row = row[3:]
        if win(cols, tuple(sorted(row))):
            starts.append(i)
    return starts


def answer(s, most=12):
    return decide(s, seconds=2, rollouts=500, threads=1, most=most)


def replay(s):
    # 每次按返回的整串实际走，检查出现次序、压盖、移出牌编号、槽容量与最终清空。
    for _ in range(100):
        if not s.tiles and not any(s.out):
            assert not s.bar
            return
        plan = answer(s)
        assert plan.line
        keep = dict(enumerate(s.tiles))
        for i in plan.line:
            if i < 0:
                t = -1 - i
                assert s.out[t] > 0
                s.out[t] -= 1
            else:
                here = keep.pop(i)
                assert not any(o.z > here.z and abs(o.x - here.x) < 8 and abs(o.y - here.y) < 8 for o in keep.values())
                t = here.kind
            s.bar = push(s.bar, t)
            assert len(s.bar) < 7
        s.tiles = [replace(t, lit=not any(o.x == t.x and o.z > t.z for o in keep.values())) for t in keep.values()]
    pytest.fail("没有走完")


@pytest.mark.parametrize("tag", [4, 15, 16, 39])
def test_a_high_id_does_not_change_the_winning_move(tag):
    values = [tag if k == 4 else k for k in map(int, "1040433204102")]
    s = Situation(columns(values, 3), [2, 0, 0, 3, 1], tag + 1)
    assert winning_starts(values, 3, s.bar) == [0]
    assert answer(s, most=1).line == [0]
    replay(s)


@pytest.mark.parametrize("tag", [16, 39])
def test_high_id_on_the_side_is_returned_in_external_numbering(tag):
    # 右列顶牌改放在一旁，点回时负数编号必须仍然对应它的真实图案。
    tiles = columns([tag if k == 4 else k for k in map(int, "1040433204102")], 3)
    tiles.pop(2)
    tiles[4].lit = True
    s = Situation(tiles, [2, 0, 0, 3, 1], tag + 1, out=[0] * tag + [1])
    replay(s)


@pytest.mark.parametrize("tag", [1, 39])
def test_choose_the_seventh_tile_even_when_revive_is_the_only_item(tag):
    values = [tag if k == 1 else k for k in map(int, "115504235421")]
    s = Situation(columns(values, 2), [0, 0, 2, 3, 3, 4], max(values) + 1, moves=1)
    assert winning_starts(values, 2, s.bar, revive=True) == [1]
    plan = answer(s)
    assert not plan.options and plan.after == 1
    full = push(s.bar, s.tiles.pop(plan.after).kind)
    s.tiles[2].lit = True
    s.bar, s.moves = full[3:], 0
    s.out = [full[:3].count(t) for t in range(s.kinds)]
    replay(s)


def test_insert_before_removing_three_when_reviving():
    # 点左列的 0 会插到槽的前三张中间，复活时跟着被移出。
    values = list(map(int, "014335152014"))
    s = Situation(columns(values, 2), [2, 2, 0, 3, 4, 5], 6, moves=1)
    assert winning_starts(values, 2, s.bar, revive=True) == [1]
    assert answer(s).after == 1


def test_explicit_total_wins_over_surface_triples():
    world = World(Layout([]), total=6)
    tiles = columns([0, 0, 0], 3)
    hidden, _ = world._hidden(tiles, [], False)
    assert hidden == 3
    assert answer(Situation(tiles, [], 2, hidden=hidden)).left == 6
    world.taken = 3
    assert world._hidden(tiles, [], False)[0] == 0


def test_resume_respects_the_new_total_even_if_the_saved_layout_was_complete():
    world = World(Layout([], complete=True), total=3)
    player = Player(None, total=276)
    player.adopt(dict(eye=None, world=world, frame=None, pending=None, moves=1,
                      shuffles=0, undos=0, steps=0, path=[]))
    assert player.world._hidden(columns([0, 0, 0], 3), [], False) == (273, True)


def test_not_a_win_with_unmatched_tiles_left_in_bar():
    for row, out in [([0], [1]), ([0, 0], [1, 1]), ([1, 1], [1])]:
        s = Situation([], row, 2, out=out)
        assert answer(s).options[0].win != 1
    assert answer(Situation([], [0, 0], 2, out=[1])).options[0].win == 1


def test_item_route_is_identified_explicitly():
    s = Situation(columns([3, 4, 0, 1, 2, 2, 4, 4, 3, 3], 1), [0, 0, 1, 1, 2], 5, moves=1)
    assert answer(s).options[0].route_moves == 1


def test_slot_order_matters_when_a_move_remains():
    # 牌面和槽内图案相同，移出的前三张不同，移出后的可解性也不同。
    values = [6, 6, 0, 0, 6, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    a, b = [0, 1, 2, 3, 4, 5], [3, 4, 5, 0, 1, 2]
    assert Counter(a) == Counter(b)
    assert winning_starts(values, 1, a, revive=True) == []
    assert winning_starts(values, 1, b, revive=True) == [0]
