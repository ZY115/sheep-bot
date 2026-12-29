"""Device-free checks of the field UI with scripted decisions. No inference."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

import field_start
import play
import solver
from firstlook_kit import Advice
from firstlook_kit.guard import SlotGuard
from plan48.rescue import PlannedRescue
from player import Blocked, Player, Stop
from vision import Face, Frame


def test_start_only_after_enter(monkeypatch):
    monkeypatch.setattr("sys.argv", ["field_start.py"])
    monkeypatch.setattr("sys.stdin", NS(isatty=lambda: True))
    with patch("field_start.os.umask"), patch("builtins.input", side_effect=["cancel", ""]), \
            patch.object(play, "main") as go, patch.object(play, "connect") as phone:
        field_start.main()
        go.assert_not_called()
        field_start.main()
        go.assert_called_once_with(field_start.ARGS)
        assert isinstance(play.slot_guard(field_start.config()), SlotGuard)
        phone.assert_not_called()


def test_guard_required_for_desktop(monkeypatch):
    monkeypatch.setattr(field_start, "ARGS", tuple(x for x in field_start.ARGS if x != "--slot-guard"))
    with pytest.raises(Stop):
        field_start.config()
    with pytest.raises(SystemExit):
        play.parse_args(["go", "--slot-guard"])


def screen():
    p = object.__new__(Player)
    p.steps = 0
    p.trace = p.tape = p.log = None
    p.used, p.clearing, p.pending = [], [], []
    p.settled = True
    p.eye = NS(grid=None, cell=lambda f: (f.x, f.y))
    p.world = NS(bar=[], layout=NS(spots=[]))
    p.canvas = np.zeros((64, 64, 3), np.uint8)
    p.frame = Frame([Face(0, 0, 10, 10, 5), Face(20, 0, 10, 10, 1)], [],
                    [Face(0, 30, 10, 10, 0)])
    p.pile_cells = set()
    p.slot_guard, p.on_stuck = Mock(), Mock()
    p.begin = Mock(return_value=p.canvas)
    p.say = Mock(spec=[])
    p.run, p.save, p.mark, p.note = Mock(), Mock(), Mock(), Mock()
    p.confirm = Mock(return_value=None)
    p.finished = p.dealt = Mock(return_value=False)
    sit = solver.Situation([solver.Tile(f.x, f.y, 1, f.kind) for f in p.frame.faces],
                           [], 6, out=[1, 0, 0, 0, 0, 0])
    answer = solver.Answer([solver.Option(i, 0., 0., 0) for i in [0, 1, -1]], [0, 1, -1])
    p.think = Mock(return_value=(answer, p.frame.faces, sit))
    return p, sit, answer


@pytest.mark.parametrize("pick,status", [(0, "keep"), (1, "replace"), (-1, "replace")])
def test_exactly_one_target_then_reobserve(pick, status):
    p, s, a = screen()
    p.slot_guard.advise.return_value = Advice(pick, status, "mock", suggested=0, pair_alternatives=(1, -1))
    fresh = p.canvas.copy()
    p.run.return_value = fresh, False
    p.think.side_effect = [(a, p.frame.faces, s), Stop("new frame")]
    with pytest.raises(Stop, match="new frame"):
        p.play()
    p.slot_guard.advise.assert_called_once_with(s, a, 0)
    expected = p.frame.faces[pick] if pick >= 0 else p.frame.loose[0]
    p.run.assert_called_once_with([(expected, pick < 0)], False)
    assert p.think.call_args.args[0] is fresh
    assert a.line == [0, 1, -1]


def test_endgame_line_starts_before_the_ranked_clear():
    # A delayed triple leaves only tile 3 scored, while the executable order starts at 0.
    p, s, a = screen()
    cells = [(20, 16, 11), (28, 16, 11), (12, 24, 14), (36, 24, 13), (24, 48, 14)]
    s.tiles = [solver.Tile(x, y, 1000, k) for x, y, k in cells]
    s.kinds, s.out = 15, [0] * 15
    p.world.bar = s.bar = [11, 13, 13, 14]
    p.frame.faces[:] = [Face(x, y, 8, 8, k) for x, y, k in cells]
    p.frame.loose = []
    a.options, a.line, a.left = [solver.Option(3, 1., 1., 1, 0)], [0, 1, 3], 5
    p.slot_guard.advise.return_value = Advice(0, "keep", "original")
    fresh = p.canvas.copy()
    p.run.return_value = fresh, False
    p.confirm.side_effect = AssertionError("valid line head incorrectly rejected")
    p.think.side_effect = [(a, p.frame.faces, s), Stop("read next frame")]
    with pytest.raises(Stop, match="read next frame"):
        p.play()
    p.run.assert_called_once_with([(p.frame.faces[0], False)], False)
    p.confirm.assert_not_called()
    assert p.think.call_args.args[0] is fresh
    assert a.line == [0, 1, 3] and [o.tile for o in a.options] == [3]
    assert p.note.call_args.kwargs["runs"] == 0


@pytest.mark.parametrize("status,pick", [("keep", 1), ("replace", 1), ("replace", -1)])
def test_missing_score_does_not_authorize_other_targets(status, pick):
    p, s, a = screen()
    a.options = a.options[:1]
    p.slot_guard.advise.return_value = Advice(pick, status, "mock")
    assert p.guarded_line(a, p.frame.faces, s) == ([], None, "defer")


def test_unranked_reserve_keeps_physical_and_held_checks():
    p, s, a = screen()
    a.options = a.options[1:2]
    a.line = [-1, 1]
    p.slot_guard.advise.return_value = Advice(-1, "keep", "original")
    line, option, status = p.guarded_line(a, p.frame.faces, s)
    assert line == [(p.frame.loose[0], True)] and status == "keep" and not option.runs
    s.out[0] = 0
    assert p.guarded_line(a, p.frame.faces, s) == ([], None, "defer")
    a.line, s.held = [0, 1], 0
    p.slot_guard.advise.return_value = Advice(0, "keep", "original")
    assert p.guarded_line(a, p.frame.faces, s) == ([], None, "defer")


def test_no_click_on_review_even_with_suggested_zero():
    p, s, a = screen()
    p.slot_guard.advise.return_value = Advice(None, "review", "six_distinct", suggested=0)
    p.on_stuck.review_slots.side_effect = Stop("review")
    with pytest.raises(Stop, match="review"):
        p.play()
    p.on_stuck.review_slots.assert_called_once_with(p, s, a, p.frame.faces)
    p.run.assert_not_called()


def test_defer_is_bounded_and_never_uses_diagnostic_target():
    p, _, _ = screen()
    p.slot_guard.advise.return_value = Advice(None, "defer", "unsupported_observation", suggested=1)
    p.confirm.return_value = p.canvas
    with pytest.raises(Stop, match="重新读盘"):
        p.play()
    assert p.think.call_count == 3 and p.confirm.call_count == 2
    p.run.assert_not_called()
    p.on_stuck.review_slots.assert_not_called()


@pytest.mark.parametrize("case", ["held", "stale", "unsure", "reserve", "missing", "six"])
def test_stale_or_unavailable_face_never_reaches_click(case):
    p, s, a = screen()
    pick = 0
    if case == "held":
        s.held = 0
    elif case == "stale":
        p.world.bar = [2]
    elif case == "unsure":
        p.frame.faces[0].sure = False
    elif case == "reserve":
        pick, s.out[0] = -1, 0
    elif case == "missing":
        pick = 7
    else:
        p.world.bar = s.bar = list(range(6))
    p.slot_guard.advise.return_value = Advice(pick, "replace", "mock")
    assert p.guarded_line(a, p.frame.faces, s) == ([], None, "defer")


def test_miss_never_reuses_old_coordinates():
    p, _, _ = screen()
    line = [(p.frame.faces[0], False)]
    p.burst = Mock(return_value=1)
    p.press = Mock(return_value=line)
    p.watch = Mock(return_value=("没点中", p.canvas, []))
    p.slow = Mock(return_value=False)
    p.paced = False
    p.tally, p.accept = Mock(), Mock()
    for _ in range(2):
        assert Player.run(p, line, False)[1] is False
    assert p.press.call_count == 2
    with pytest.raises(Blocked):
        Player.run(p, line, False)
    assert p.press.call_count == 3


def test_existing_rescue_and_early_shuffle_have_priority():
    p, s, a = screen()
    p.used = ["移出"]
    p.on_stuck.early_shuffle.return_value = True
    p.rescue = Mock(side_effect=Stop("item"))
    with pytest.raises(Stop, match="item"):
        p.play()
    p.used = []
    p.world.bar = s.bar = list(range(6))
    a.options = []
    with pytest.raises(Stop, match="item"):
        p.play()
    assert p.rescue.call_count == 2
    p.slot_guard.advise.assert_not_called()
    p.run.assert_not_called()


@pytest.mark.parametrize("available,route", [(True, True), (True, False), (False, True)])
def test_five_slots_rechecks_permissions_and_effect(available, route):
    p, s, a = screen()
    p.frame.loose = []
    s.out[0] = 0
    p.world.bar = s.bar = list(range(5))
    p.frame.bar = [Face(10*k, 30, 10, 10, k) for k in s.bar]
    h = PlannedRescue(None, Mock())
    h.available = Mock(return_value={"移出"} if available else set())
    p.rescue = lambda img, answer, faces, sit: h.evaluate(p, sit, img)
    with patch("plan48.rescue.lifeline.routes", side_effect=[{}, {0: (0,)} if route else {}]), \
            patch("plan48.rescue.inventory.move_left"), patch("solver.decide") as solve:
        if available and route:
            result = h.review_slots(p, s, a, p.frame.faces)
            assert result.move_out == 0 and result.shuffle < 0 and result.undo < 0
        else:
            with pytest.raises(Stop):
                h.review_slots(p, s, a, p.frame.faces)
        assert not h.final_attempt and not h.early_move and h.reviewing is None
        solve.assert_not_called()



@pytest.mark.parametrize("ad_in_first", [True, False])
def test_desktop_through_two_mock_screens(monkeypatch, tmp_path, ad_in_first):
    """Keep the same guard and recording ID. Never reset an ad grant on level change."""
    args = field_start.config()
    phone = Mock(win=None, fast=True)
    phone.clock.return_value = 1.0
    monkeypatch.setattr(play, "HERE", tmp_path)
    monkeypatch.setattr(play, "OUT", tmp_path / "out")
    monkeypatch.setattr(play, "connect", lambda: phone)
    monkeypatch.setattr(play, "stage", Mock(side_effect=[(1, 2), (2, 2)]))
    monkeypatch.setattr(play, "Reader", Mock())
    monkeypatch.setattr(play, "Panel", Mock())
    monkeypatch.setattr(play, "open_plan48", lambda: nullcontext(Mock()))
    monkeypatch.setattr(play, "stack_advisor", Mock())
    monkeypatch.setattr(play.subprocess, "Popen", Mock())
    monkeypatch.setattr(solver, "warm", Mock())
    monkeypatch.setattr(solver, "decide", Mock(side_effect=AssertionError("no inference")))
    players = [Mock(steps=0, first=0), Mock(steps=0, first=0)]
    monkeypatch.setattr(play, "ItemPlayer", Mock(side_effect=players))

    def show_first(_):
        h = players[0].on_stuck
        assert h.share and h.allow_ad and h.allow_revive
        h.ad_started = ad_in_first
        return "won"

    players[0].play.side_effect = show_first
    players[1].play.return_value = "won"
    report = dict.fromkeys(("accepted", "sent", "lost_frames", "errors", "gaps", "pending", "conflicts"), 0)
    with patch("play.Guide") as guide, patch("matchlog.MatchLog") as log, \
            patch("plan48.capture.save", return_value=(tmp_path / "mock.json", report)) as capture:
        play.cmd_go(args)
        assert isinstance(players[0].slot_guard, SlotGuard)
        assert players[0].slot_guard is players[1].slot_guard
        assert players[0].stack_advisor is players[1].stack_advisor
        assert players[1].on_stuck.share
        assert players[1].on_stuck.allow_ad is not ad_in_first
        assert players[1].on_stuck.allow_revive is not ad_in_first
        guide.return_value.next_level.assert_called_once_with()
        guide.return_value.reach.assert_not_called()
        assert log.return_value.finish.call_count == capture.call_count == 2
        assert [c.args[3] for c in capture.call_args_list] == [1, 2]
        assert capture.call_args_list[0].args[2] == capture.call_args_list[1].args[2]
        phone.guarded_click.assert_not_called()
        phone.click.assert_not_called()


def test_changed_position_cannot_become_tap():
    p, s, a = screen()
    p.slot_guard.advise.return_value = Advice(0, "keep", "mock")
    p.frame.faces[0].x += 1
    assert p.guarded_line(a, p.frame.faces, s) == ([], None, "defer")


def test_target_disappears_between_selection_and_press():
    p, s, a = screen()
    p.slot_guard.advise.return_value = Advice(0, "keep", "mock")
    line, _, _ = p.guarded_line(a, p.frame.faces, s)
    assert line
    p.require_board = True
    p.phone = Mock()
    p.shoot = Mock(return_value=p.canvas)
    p.eye.look = Mock(return_value=Frame([], []))
    p.covered_up = Mock(return_value=False)
    p.timed = lambda stage, fn, *args, **kw: fn(*args, **kw)
    with patch("player.lit_playfield", return_value=True):
        assert not p.press(line, p.canvas)
    p.phone.guarded_click.assert_not_called()
    p.phone.click.assert_not_called()
