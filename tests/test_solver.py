"""求解器：小牌局上和穷举的最优解对照；几百张的大关上，只给屏幕看得见的信息。"""

import random
import subprocess
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

import solver
from fakegame import daily_shape, deal
from solver import Situation, Tile, decide, push


def solvable(tiles, bar, slots=7):
    """全部牌已知时，穷举判断能不能赢。"""

    def over(a, b):
        return abs(a[0] - b[0]) < 8 and abs(a[1] - b[1]) < 8

    above = [[j for j, o in enumerate(tiles) if o[2] > t[2] and over(o, t)] for t in tiles]

    @lru_cache(maxsize=None)
    def win(gone, bar):
        if len(gone) == len(tiles):
            return not bar
        for i, t in enumerate(tiles):
            if i not in gone and all(j in gone for j in above[i]):
                b = push(list(bar), t[3])
                if len(b) < slots and win(gone | {i}, tuple(sorted(b))):
                    return True
        return False

    return win(frozenset(), tuple(sorted(bar)))


def tiny(rng, kinds):
    bag = [k for k in range(kinds) for _ in range(3)]
    rng.shuffle(bag)
    # 几摞窄塔，露出的牌很少，容易走死
    spots = [(x * 8, 4 * (z % 2), z) for x in range(2) for z in range(len(bag))]
    spots = sorted(spots, key=lambda s: -s[2])[: len(bag)]
    return [(*s, k) for s, k in zip(spots, bag)]


def play(tiles, seconds=1.0, rollouts=4000, most=1):
    """打完一局。返回 (赢了没有, 想了几次)。"""
    left, bar, kinds, looks = list(tiles), [], max(t[3] for t in tiles) + 1, 0
    while left:
        ordered = sorted(left, key=lambda t: -t[2])
        answer = decide(Situation([Tile(*t) for t in ordered], bar, kinds), seconds, rollouts, threads=2, most=most)
        looks += 1
        if not answer.options:
            return False, looks
        # 最看好的那张多半第一个点；它要是正好凑齐三张，也可能挪到最后
        assert answer.options[0].tile in (answer.line[0], answer.line[-1]) and len(set(answer.line)) == len(answer.line) <= most
        for i in answer.line:
            t = ordered[i]
            assert not any(o[2] > t[2] and abs(o[0] - t[0]) < 8 and abs(o[1] - t[1]) < 8 for o in left), "选了被压住的牌"
            left.remove(t)
            bar = push(bar, t[3])
            assert len(bar) < 7
    return not bar, looks


@pytest.mark.parametrize("most", [1, 12])
def test_wins_what_can_be_won(most):
    """一张一张想，或者一次给出一串照着点，都几乎不该漏掉能赢的牌局。"""
    rng, won, possible, looks, tiles = random.Random(5), 0, 0, 0, 0
    for _ in range(25):
        level = tiny(rng, 5)
        if solvable(level, []):
            win, n = play(level, most=most)
            possible, won, looks, tiles = possible + 1, won + win, looks + n, tiles + len(level)
    assert possible >= 8
    assert won >= possible - 1  # 全部已知的小牌局
    assert looks == tiles if most == 1 else looks < tiles / 3, (looks, tiles)


def test_stops_to_look_when_an_unknown_tile_turns_up():
    """点掉 0 号会露出一张没见过的牌，剩下几张又差不多好。洗过牌、得靠运气的局：先看清再决定，但接着能消的，不看也该点。

    照规律发的牌多半怎么点都能过：不停下来看，省时间。
    """
    tiles = [Tile(0, 0, 1, 0), Tile(0, 0, 0, -1, lit=False), Tile(16, 0, 1, 1), Tile(32, 0, 1, 2), Tile(48, 0, 1, 3)]
    line = lambda bar, mixed: decide(Situation(tiles, bar, 4, mixed=mixed), 20, 500, threads=1).line
    assert line([0, 0], True) == [0]
    assert sorted(line([0, 0, 1, 1], True))[:2] == [0, 2]
    assert len(line([0, 0], False)) > 1


def test_new_tile_behind_another_one_is_noticed_too():
    """没见过的牌和 0 号之间还隔着一张，但那张只挡住一角：点掉 0 号，它的图案一样看得见了。槽里牌多，要看清了再点。"""
    tiles = [Tile(0, 0, 2, 0), Tile(4, 4, 1, 1, lit=False), Tile(0, 0, 0, -1, lit=False)]
    assert decide(Situation(tiles, [2, 2, 3, 3], 4), 20, 500, threads=1).line == [0]
    tiles[2].kind = 3  # 早就认得的牌，就不用停
    assert decide(Situation(tiles, [2, 2, 3, 3], 4), 20, 500, threads=1).line == [0, 1, 2]


def test_completes_the_triple_last_when_the_bar_is_crowded():
    """凑齐的三张消失之前还占着地方。先点一张别的，再凑齐，就不用干等；槽里最多 6 张，点下去的第 7 张正好是第三张。"""
    kinds = [0, 1, 1, 2, 2, 3, 3]
    tiles = [Tile(16 * i, 0, 0, t) for i, t in enumerate(kinds)]
    answer = decide(Situation(tiles, [0, 0, 1, 2, 3], 4), 20, 500, threads=1)
    assert answer.options[0].tile == 0 and len(answer.line) == 2 and answer.line[1] == 0
    # 别的牌正压在它下面：只能先点它，等三张消失了再说
    stack = [Tile(0, 0, 6 - i, t, lit=i == 0) for i, t in enumerate(kinds)]
    assert decide(Situation(stack, [0, 0, 1, 2, 3], 4), 20, 500, threads=1).line == [0]
    assert decide(Situation([Tile(t.x, t.y, t.z, t.kind) for t in stack], [0, 0, 1, 2, 3], 4), 20, 500, threads=1).line == [0]  # 没说哪些是暗的，也不能弄错


def test_finishes_a_triple_first():
    answer = decide(Situation([Tile(0, 0, 1, 0), Tile(8, 0, 1, 1)], [1, 1, 0, 2], 3), 0.1, 500)
    assert [o.tile for o in answer.options] == [1]


def test_stuck_gives_item_advice():
    tiles = [Tile(8 * i, 0, 1, k) for i, k in enumerate([0, 1, 2, 3, 4, 5])]
    s = Situation(tiles, [6, 6, 7, 7, 8, 8], 9, moves=1, shuffles=1)
    answer = decide(s, 0.2, 2000)
    assert answer.options == [] and answer.move_out >= 0 and answer.shuffle >= 0
    s.moves = 0
    assert decide(s, 0.2, 2000).move_out == -1


# 槽里 0 0 1 1 2 3，刚点的是 3，眼前只有一张 4，再点就满了。它底下正好是 0 和 1
TOWER = [Tile(16, 0, 9 - i, k, lit=not i) for i, k in enumerate([4, 0, 1, 2, 2, 4, 4, 3, 3])]


def after_a_bad_pick(x: int, **items) -> Situation:
    return Situation(TOWER, [0, 0, 1, 1, 2, 3], 5, past=[(x, 0, 10, 3)], last=0, last_kind=3, **items)


def test_undo_is_suggested_when_another_tile_saves_the_game():
    answer = decide(after_a_bad_pick(0, shuffles=1, undos=1), 1, 2000, threads=1)
    assert answer.options == []
    assert answer.undo > 0.99 > answer.shuffle >= 0 > answer.move_out
    assert decide(after_a_bad_pick(0, undos=1), 1, 2000).undo == 0  # 只有这一种道具：能用，不用比较


def test_undo_is_not_suggested_when_it_cannot_help():
    # 刚点的那张正压着唯一的一张亮牌：撤回以后除了它没有别的可点
    answer = decide(after_a_bad_pick(16, moves=1, undos=1), 1, 2000, threads=1)
    assert answer.options == [] and answer.undo == -1 < answer.move_out
    s = after_a_bad_pick(0, moves=1, shuffles=1, undos=1)
    assert decide(replace(s, undos=0), 1, 2000).undo == -1  # 用完了
    assert decide(replace(s, last=-1, last_kind=-1), 1, 2000).undo == -1  # 刚消掉一组，没有能撤回的


def test_tile_just_put_back_is_not_picked_again():
    s = Situation([Tile(0, 0, 10, 3), *TOWER], [0, 0, 1, 1, 2], 5)
    assert {o.tile for o in decide(s, 1, 500).options} == {0, 1}
    assert [o.tile for o in decide(replace(s, held=0), 1, 500).options] == [1]


def test_moved_out_tile_can_be_taken_back():
    # 槽里两张 0，第三张 0 已被移出：应该把它点回来
    answer = decide(Situation([Tile(0, 0, 1, 1), Tile(8, 0, 1, 2)], [0, 0], 3, out=[1, 0, 0]), 0.1, 500)
    assert answer.options[0].tile == -1


def test_time_limit_is_respected():
    """平时想多久由 seconds 定；看着不太稳的时候，每想一次最多 10 倍。"""
    import time

    tiles = [Tile(8 * i, 0, 1, i % 6) for i in range(18)]
    decide(Situation(tiles, [], 6), 0.01, 10)  # 排除首次编译的时间
    t = time.time()
    answer = decide(Situation(tiles, [], 15, hidden=180), 0.05)
    assert answer.options and 0.04 < time.time() - t < 0.05 * 10 * len(answer.line) + 1.5


def test_bad_input_is_reported():
    with pytest.raises(RuntimeError, match="图案"):
        decide(Situation([Tile(0, 0, 1, 0)], [7], 3), 0.1, 10)
    assert decide(replace(after_a_bad_pick(0, undos=1), last_kind=4), 0.1, 10).undo < 0  # 说是刚点的，槽里却没有：当作没有可以撤回的


def test_push():
    assert push([1, 2, 2, 3], 1) == [1, 1, 2, 2, 3]
    assert push([1, 2, 2, 3], 2) == [1, 3]
    assert push([], 4) == [4]


def screen(seed: int, taken: int) -> tuple[Situation, int]:
    """造一个近期套路的大关，随便拿走几张，只留下屏幕上看得见的信息。返回 (局面, 真正还剩几张)。"""
    rng = random.Random(seed)
    live = deal(daily_shape(rng), seed=seed)
    past, cleared = [], [0] * 15

    def tops():  # 每个小格最上面是哪张牌
        top = {}
        for n, (x, y, z, _) in enumerate(live):
            for c in ((x + a, y + b) for a in range(8) for b in range(8)):
                if c not in top or live[top[c]][2] < z:
                    top[c] = n
        return top

    for _ in range(taken):
        shown = Counter(tops().values())
        x, y, z, k = live.pop(rng.choice([n for n in shown if shown[n] == 64]))
        past.append((x, y, z, k))
        cleared[k] += 1
    top, tiles, fog = tops(), [], []
    shown = Counter(top.values())
    for n, (x, y, z, k) in enumerate(live):
        lit = shown[n] == 64
        blind = sum(o[0] == x and o[2] < z and 57 <= o[1] < y for o in live) if x in (24, 32) and y >= 57 else 0
        if lit or shown[n] >= 26:
            tiles.append(Tile(x, y, z, k, blind, lit))
        elif y < 56:  # 露出的部分太小，只看得出有暗牌
            fog += [(x + a, y + b) for a in (0, 4) for b in (0, 4) if all(top[x + a + i, y + b + j] == n for i in range(4) for j in range(4))]
    return Situation(tiles, [], 15, cleared, hidden=-1, moves=2, shuffles=1, past=past, fog=fog), len(live)


@pytest.mark.parametrize("taken, error", [(0, 60), (80, 30), (150, 25)])
def test_guesses_how_many_tiles_are_left(taken, error):
    # screen 只认得露出四成以上的牌，主堆看上去会断成很多小块，不能因此以为快打完了
    off = []
    for seed in range(8):
        s, left = screen(seed, taken)
        answer = decide(s, 20, 200, threads=1)
        assert s.tiles[answer.options[0].tile].lit
        off.append(answer.left - left)
    assert max(map(abs, off)) < error, off


def test_one_miscounted_pile_does_not_hide_the_main_pile():
    for seed in range(4):
        s, left = screen(seed, 20)
        middle = min((i for i, t in enumerate(s.tiles) if t.lit), key=lambda i: abs(s.tiles[i].x - 28) + abs(s.tiles[i].y - 24))
        fine = decide(s, 20, 100, threads=1).left
        s.tiles[middle].pile = 1  # 误认成下面露着一条边
        wrong = decide(s, 20, 100, threads=1).left
        assert abs(wrong - fine) < 10 and abs(wrong - left) < 60


def test_where_the_picture_starts_does_not_matter():
    s, _ = screen(1, 40)
    moved = replace(
        s,
        tiles=[replace(t, x=t.x - 13, y=t.y + 22) for t in s.tiles],
        past=[(x - 13, y + 22, z, k) for x, y, z, k in s.past],
        fog=[(x - 13, y + 22) for x, y in s.fog],
    )
    a, b = (decide(q, 20, 300, threads=1) for q in (s, moved))
    assert (a.left, [vars(o) for o in a.options]) == (b.left, [vars(o) for o in b.options])


def test_what_was_inferred_is_carried_to_the_next_step():
    """推断出的结构带到下一步；带来的东西不对（比如是另一局的），也不能变得更糟。"""
    for seed in range(3):
        s, left = screen(seed, 80)
        first = decide(s, 20, 100, threads=1)
        assert sum(int(m.split()[1]) for m in first.mind if m.startswith("tower")) == 128
        other = decide(screen(seed + 20, 80)[0], 20, 100, threads=1).mind
        junk = ["tower 5 9999 -9999 0 20 12 0 1 0 4 0 0 0", "tower 3 20 12 77 20 28 -5 9 3 90 8 7 6"]
        for mind in (first.mind, other, junk, []):
            assert abs(decide(replace(s, mind=mind), 20, 100, threads=1, seed=2).left - left) < 30
    for bad in ("tower 1 2 3", "law"):
        with pytest.raises(RuntimeError, match="mind"):
            decide(replace(s, mind=[bad]), 20, 100, threads=1)


def test_total_is_respected():
    s, left = screen(2, 30)
    piles = sum(t.pile for t in s.tiles)
    exact = replace(s, hidden=left - len(s.tiles) - piles)
    assert decide(exact, 20, 100, threads=1).left == left


@pytest.mark.parametrize("seed", range(3))
def test_run_on_a_big_level_is_playable(seed):
    """大关上给出的一串：每张都亮着、或者压着它的前面已经点掉了；槽里从来不满。"""
    s, _ = screen(seed, 60)
    answer = decide(s, 20, 1500, threads=4)
    assert answer.line[0] == answer.options[0].tile and len(answer.line) <= 12
    left, bar = dict(enumerate(s.tiles)), s.bar
    for i in answer.line:
        assert i >= 0  # 这一局没有移出的牌
        t = left.pop(i)
        assert t.kind >= 0 and not any(o.z > t.z and abs(o.x - t.x) < 8 and abs(o.y - t.y) < 8 for o in left.values())
        bar = push(bar, t.kind)
        assert len(bar) < 7


def test_dark_tile_is_never_picked():
    # 槽里两张 0，眼前那张 0 是暗的：压着它的牌没认出来，但它确实点不了
    s = Situation([Tile(0, 0, 1, 0, lit=False), Tile(24, 0, 1, 1), Tile(40, 0, 1, 2)], [0, 0], 3, fog=[(4, 4)])
    answer = decide(s, 0.1, 500)
    assert {o.tile for o in answer.options} <= {1, 2} and answer.options
    assert answer.left > 3  # 知道上面还有一张没认出来的


# ------------------------------------------------------------------ 网络和共用的搜索树


def compile_strict(tmp_path, name):
    """打开越界和未定义行为检查再编译。"""
    exe = tmp_path / name
    checks = ["-fsanitize=undefined", "-fno-sanitize-recover=undefined", "-D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG"]
    subprocess.run(["clang++", "-O1", "-std=c++20", "-march=native", *checks, "-o", exe, solver.HERE / f"{name}.cpp"], check=True)
    return exe


def test_shortcuts_match_full_recomputation(tmp_path):
    done = subprocess.run([compile_strict(tmp_path, "check"), solver.NET], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_nothing_goes_out_of_bounds(tmp_path, monkeypatch):
    exe = compile_strict(tmp_path, "decide")
    monkeypatch.setattr(solver, "build", lambda: exe)
    for seed, taken in enumerate((0, 60, 120, 180)):
        s, _ = screen(seed + 40, taken)
        for bar in ([], [1, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]):  # 最后一种多半走不下去，要比较道具
            decide(replace(s, bar=bar, undos=1, last=-1), 20, 300, threads=4, guesses=8)


CRASH = sorted((Path(__file__).parent / "data" / "crash").glob("*.txt"))


@pytest.mark.parametrize("strict", [False, True], ids=["平时", "查越界"])
def test_positions_that_once_crashed_it(strict, tmp_path):
    """没有大片的小关，刚点过一张，下面还有看不见的牌：以前猜出来的牌会压在刚点的那张上面，推演时把已经拿走的牌又拿一次，就崩了。"""
    exe = compile_strict(tmp_path, "decide") if strict else solver.build()
    assert len(CRASH) == 4
    for file in CRASH:
        head, rest = file.read_text().split("\n", 1)
        for seed in range(1, 7):
            words = head.split()
            words[5], words[7], words[8] = "2000" if strict else "20000", "4", str(seed)  # 推演几次、几个线程、种子
            done = subprocess.run([exe, solver.NET], input=" ".join(words) + "\n" + rest, capture_output=True, text=True)
            assert done.returncode == 0 and "line" in done.stdout, (file.name, seed, done.stderr[-300:])


def test_missing_network_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(solver, "NET", tmp_path / "none.bin")
    with pytest.raises(RuntimeError, match="权重"):
        decide(Situation([Tile(0, 0, 1, 0)], [0], 3), 0.1, 10)


def test_threads_work_on_the_same_tree():
    s, _ = screen(3, 90)
    one, many = (decide(s, 30, 4000, threads=n) for n in (1, 6))
    for answer in (one, many):
        assert sum(o.runs for o in answer.options) == 4000
        assert all(0 <= o.value <= 1 and 0 <= o.win <= 1 for o in answer.options)
    value = {o.tile: o.value for o in one.options}
    assert abs(many.options[0].value - value[many.options[0].tile]) < 0.03  # 几个线程一起想，估的分要和一个线程的差不多


@pytest.mark.parametrize("tool", ["bench", "train"])
def test_offline_tools_still_compile(tool):
    subprocess.run(["clang++", "-std=c++20", "-march=native", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", solver.HERE / f"{tool}.cpp"], check=True)
