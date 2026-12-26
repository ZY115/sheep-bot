"""增量推断、限时接口和暗牌残局的独立回归。全程使用合成局面。"""
import argparse
import random
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import solver
from fakegame import daily_shape, deal
from play import think_seconds
from solver import Situation, Tile
from test_solver import screen


def solve(s, **kw):
    return solver.decide(s, seconds=10, threads=1, rollouts=80, **kw)


@pytest.mark.parametrize("program", ["fast_check", "hidden_check"])
def test_independent_reference(tmp_path, program):
    src = Path(__file__).with_name(program + ".cpp")
    exe = tmp_path / program
    subprocess.run(["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", solver.HERE, src, "-o", exe], check=True)
    subprocess.run([exe], check=True, timeout=45)


def test_stale_mind_cannot_replace_real_evidence():
    here, _ = screen(2, 80)
    other, _ = screen(22, 80)
    foreign = solve(other).mind
    assert any(x.startswith("anchor ") for x in foreign)
    fresh = solve(here, seed=2)
    after = solve(replace(here, mind=foreign), seed=2)
    assert after == fresh
    # 老格式允许读取；过大的重复数、损坏的记录都明确报错。
    old = [x for x in fresh.mind if not x.startswith("anchor ")]
    assert solve(replace(here, mind=old)).options
    tower = next(x for x in old if x.startswith("tower "))
    too_many = ["tower 800 " + tower.split(" ",2)[2]] * 2
    for bad in (too_many, ["anchor 1 3 4"], ["anchor 0 401"]):
        with pytest.raises(RuntimeError, match="mind"):
            solve(replace(here, mind=bad))


def test_workers_give_the_same_estimate():
    s, _ = screen(3, 90)
    prev = solver.decide(s, seconds=1, threads=1, rollouts=0).mind
    pos = replace(s, mind=prev)
    answers = [solver.decide(pos, threads=n, seed=174, rollouts=0, most=1) for n in (1, 3, 6)]
    assert answers[0].mind == answers[1].mind == answers[2].mind
    assert len({a.left for a in answers}) == 1


@pytest.mark.parametrize("seed", [2, 7, 16])
def test_no_speculative_dark_click_on_unknown_layout(seed):
    pos, _ = screen(seed, 80)
    plan = solve(pos)
    for i in plan.line:
        assert i < 0 or pos.tiles[i].lit and pos.tiles[i].kind >= 0


def columns(digits, width, highest):
    cards = [highest if x == "4" else int(x) for x in digits]
    cards[-1] = -1
    return [Tile(12 * (i % width), 4 * (i // width), 10 - i // width, t, lit=i < width)
            for i, t in enumerate(cards)]


@pytest.mark.parametrize("tag", [4, 16, 39])
def test_infer_last_unknown_and_do_not_pre_click_it(tag):
    # 牌面只有一个图案未知，按三张一组能推出它是 2。先消 0 会堵死，先翻左列才有解。
    tiles = columns("1040433204102", 3, tag)
    s = Situation(tiles, [2, 0, 0, 3, 1], tag + 1)
    plan = solve(s)
    assert plan.line == [0]
    assert plan.options[0].route_moves == 0
    assert plan.options[0].win == 1


def test_revive_with_a_hidden_picture():
    tiles = columns("115504235421", 2, 4)
    plan = solve(Situation(tiles, [0, 0, 2, 3, 3, 4], 6, moves=1))
    assert not plan.options and plan.after == 1


def test_submillisecond_budget_is_never_unlimited(monkeypatch):
    seen = []
    monkeypatch.setattr(solver, "build", lambda: "decide")
    def record(*_, **kwargs):
        seen.append(int(kwargs["input"].splitlines()[0].split()[6]))
        return SimpleNamespace(stdout="left 0\n", returncode=0)
    monkeypatch.setattr(solver.subprocess, "run", record)
    for x in (0, 0.000001, 0.0005, 0.02):
        solver.decide(Situation([], [], 1), seconds=x)
    assert seen == [0, 1, 1, 20]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_cli_think_time_is_positive(value):
    with pytest.raises(argparse.ArgumentTypeError):
        think_seconds(value)
    assert think_seconds("0.02") == .02


def test_reported_total_is_not_a_prior_for_search():
    game, _ = screen(2, 80)
    first = solve(game)
    old = [line for line in first.mind if not line.startswith("progress ")]
    assert len(old) == len(first.mind) - 1
    answers = [solve(replace(game, mind=old + [f"progress 80 {total}"])) for total in (180, 300)]
    assert answers[0].left < answers[1].left
    for a in answers:
        assert a.options == answers[0].options and a.line == answers[0].line
        assert a.left >= len(game.tiles) + sum(max(0, t.pile) for t in game.tiles)
        assert (a.left + len(game.past)) % 3 == 0
    with pytest.raises(RuntimeError, match="mind"):
        solve(replace(game, mind=["progress 17 3"]))
    tiny = Situation([Tile(0, 0, 1, 0)], [0, 0], 1, mind=first.mind)
    assert solve(tiny).left == 1


@pytest.mark.parametrize("seed", [2, 7, 37, 1123])
def test_unequal_counts_do_not_invent_deep_columns(seed):
    # 上层的图案明显多于下层的图案。位置来自项目的独立 Python 模拟器。
    # 只保留 21 张，遮挡仍由位置计算。只给亮牌的图案，不向求解器提供总数。
    cards = deal(daily_shape(random.Random(seed)), seed=seed, neat=True)
    cards.sort(key=lambda card: -card[2])
    past, live = cards[:-21], cards[-21:]
    counts = Counter(t for x, y, z, t in past)
    bar = [t for t in range(15) for _ in range(counts[t] % 3)]
    cleared = [3 * (counts[t] // 3) for t in range(15)]
    assert len(bar) <= 6
    tiles = []
    for x, y, z, t in live:
        lit = not any(h > z and abs(x - u) < 8 and abs(y - v) < 8 for u, v, h, _ in live)
        tiles.append(Tile(x, y, z, t if lit else -1, lit=lit))
    s = Situation(tiles, bar, 15, cleared, hidden=-1, past=past)
    assert solver.decide(s, rollouts=0, threads=1, seed=22).left == len(live)
    # 明确给出的剩余张数始终优先。
    known = replace(s, hidden=30)
    assert solver.decide(known, rollouts=0, threads=1, seed=22).left == len(live) + 30


def test_session_isolated_reusable_and_reaps_child():
    a, _ = screen(6, 40)
    b, _ = screen(7, 80)
    reference = [solve(s, seed=9) for s in (a, b)]
    with solver.Session() as session:
        solver.warm(session)
        child = session._proc
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda s: solve(s, seed=9, session=session), [a, b] * 3))
        assert results == reference * 3
        assert session._proc is child and child.poll() is None
        with pytest.raises(RuntimeError, match="mind"):
            solve(replace(a, mind=["bad"]), session=session)
        assert child.poll() is not None
        assert solve(b, seed=9, session=session) == reference[1]
        child = session._proc
        child.kill()
        child.wait()
        assert solve(a, seed=9, session=session) == reference[0]
        child = session._proc
    assert child.poll() == 0
    session.close()


def test_session_time_limit_resets_before_retry():
    a, _ = screen(12, 90)
    with solver.Session() as session:
        solver.warm(session)
        child = session._proc
        with pytest.raises(TimeoutError):
            session.request("bad", 1e-12)
        assert child.poll() is not None
        assert solve(a, session=session) == solve(a)


@pytest.mark.parametrize("threads", [1, 4, 2, 8])
def test_session_keeps_layout_deterministic(threads):
    with solver.Session() as session:
        for seed in (4, 7, 14):
            s, _ = screen(seed, 50)
            expected = solver.decide(s, threads=1, rollouts=0, most=1)
            assert solver.decide(s, threads=threads, rollouts=0, most=1, session=session) == expected
