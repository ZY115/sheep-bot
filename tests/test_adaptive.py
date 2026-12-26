"""零道具模式、出牌合法性与抽样模型。所有用例离线运行。"""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

import play
import solver
from test_solver import screen


def test_conditional_sampling_and_risk_bounds(tmp_path):
    cpp = Path(__file__).with_name("adaptive_check.cpp")
    exe = tmp_path / "adaptive_check"
    subprocess.run(
        ["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", solver.HERE, cpp, "-o", exe], check=True,
    )
    subprocess.run([exe], check=True, timeout=45)


@pytest.mark.parametrize("seed,taken", [(14, 0), (76, 64), (97, 120)])
def test_adaptive_no_items_does_not_carry_hidden_information_across_games(seed, taken):
    visible, _ = screen(seed, taken)
    visible = replace(visible, moves=0, shuffles=0, undos=0)
    kwargs = dict(seed=101, rollouts=64, threads=1, seconds=0, guesses=12)
    first = solver.decide(visible, **kwargs)
    other, _ = screen(seed+1000, 40)
    with solver.Session() as session:
        solver.decide(other, session=session, **kwargs)
        again = solver.decide(visible, session=session, **kwargs)
    assert first == again
    assert first.line and visible.tiles[first.line[0]].lit
    assert len(first.line) == len(set(first.line))
    assert all(i >= 0 and visible.tiles[i].kind >= 0 for i in first.line)
    assert first.move_out == first.undo == first.shuffle == -1
    assert all(x.tile >= 0 and x.route_moves <= 0 for x in first.options)


@pytest.mark.parametrize("groups", [50, 160])
def test_no_deal_assumption_even_if_given_a_stale_rule(groups):
    visible, _ = screen(41, 55)
    visible = replace(visible, moves=0, shuffles=0, undos=0)
    assert visible.hidden == -1
    config = dict(seed=101, rollouts=80, threads=1, seconds=0, guesses=10)
    ordinary = solver.decide(visible, **config)
    changed = solver.decide(replace(visible, mind=[f"law 1 {groups} 2"]), **config)
    assert ordinary == changed
    assert not any(text.startswith("law ") for text in ordinary.mind)


def test_no_items_option_disables_all_counts(monkeypatch):
    calls = []
    monkeypatch.setattr(play, "cmd_go", calls.append)
    monkeypatch.setattr(sys, "argv", ["play.py", "go", "--no-items", "--tries", "1"])
    play.main()
    args, = calls
    assert args.no_items
    assert args.move_out == args.shuffle == args.undo == 0
    assert args.total is None and args.tries == 1


@pytest.mark.parametrize("key", ["--move-out", "--shuffle", "--undo"])
def test_conflicting_item_options_do_not_launch_anything(monkeypatch, key):
    monkeypatch.setattr(play, "cmd_go", lambda args: pytest.fail("unexpected launch"))
    monkeypatch.setattr(sys, "argv", ["play.py", "go", "--no-items", key, "1"])
    with pytest.raises(SystemExit) as err:
        play.main()
    assert err.value.code == 2


def test_blind_run_cannot_open_item_helper_or_old_layout(monkeypatch, tmp_path):
    from types import SimpleNamespace

    parsed = []
    monkeypatch.setattr(play, "cmd_go", parsed.append)
    monkeypatch.setattr(sys, "argv", ["play.py", "go", "--blind"])
    play.main()
    args, = parsed
    assert args.no_items and args.tries == 1 and args.total is None
    assert args.move_out == args.shuffle == args.undo == 0
    old = tmp_path / "old"
    old.mkdir()
    (old / "session.pkl").write_bytes(b"never read this")
    monkeypatch.setattr(play, "DATA", old)
    monkeypatch.setattr(play.subprocess, "Popen", lambda *a, **k: None)
    for name in ("Shelf", "Helper"):
        monkeypatch.setattr(play, name, lambda *a, **k: pytest.fail("persistent layout or item helper"))
    homes = []

    def guide(*a, home, **k):
        assert home != old and not list(home.iterdir())
        homes.append(home)

    class ReachedPlayer(Exception):
        pass

    def player(phone, shelf, moves, shuffles, undos, seconds, **kwargs):
        assert shelf is kwargs["on_stuck"] is kwargs["total"] is None
        assert (moves, shuffles, undos) == (0, 0, 0)
        assert kwargs["home"] == homes[-1]
        (kwargs["home"] / "session.pkl").write_bytes(b"temporary")
        raise ReachedPlayer

    monkeypatch.setattr(play, "Guide", guide)
    monkeypatch.setattr(play, "Player", player)
    for _ in range(2):
        with pytest.raises(ReachedPlayer):
            play.run(args, SimpleNamespace(fast=False), None, lambda message: None)
        assert not homes[-1].exists()
    assert (old / "session.pkl").read_bytes() == b"never read this"


def test_blind_total_conflict_stops_before_launch(monkeypatch):
    monkeypatch.setattr(play, "cmd_go", lambda args: pytest.fail("unexpected launch"))
    monkeypatch.setattr(sys, "argv", ["play.py", "go", "--blind", "--total", "240"])
    with pytest.raises(SystemExit) as err:
        play.main()
    assert err.value.code == 2
