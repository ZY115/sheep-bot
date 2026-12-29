"""Local, synthetic checks. Never open the mirror or upload a capture."""
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from plan48 import POLICY, capture, field, scout
import play
import solver


def fixture():
    s = solver.Situation([solver.Tile(2, 4, 1000, 3, 4)], [], 15, fog=[[5, 7]])
    f = dict(x=1040, y=2080, kind=3, sure=True, extra="SENSITIVE")
    plan = dict(event="plan", situation={**vars(s), "tiles": [vars(s.tiles[0])], "mind": ["SENSITIVE"]},
                answer=dict(line=[0], options=[dict(tile=0, route_moves=-1, extra="SENSITIVE")]),
                grid=dict(x0=1000, y0=2000, unit=20), faces=[f])
    raw = [
        dict(event="start", time="SENSITIVE", level=[2, 2], run_id="SENSITIVE", items=True),
        dict(event="policy", name=POLICY, binary="SENSITIVE"),
        dict(event="item_policy", name="inventory-v1"),
        dict(event="stack_policy", name="stack-v1"),
        dict(event="stack_choice", original=1, candidate=0, selected=0, gains=[500]*5),
        dict(event="request", text="SENSITIVE"), plan, dict(event="sent", center=[1040, 2080]),
        dict(event="accepted", face=f, loose=False, bar=[3]),
        dict(event="rescue", action="try", item="洗牌"),
        dict(event="rescue", action="applied", item="洗牌"),
        dict(event="end", result="stopped", first=0, pending=[], conflicts=0, lost_frames=0,
             log_errors=0, layout=dict(complete=False, opening="SENSITIVE"), error="SENSITIVE")]
    return [dict(seq=j, step=int(j > 8), path="SENSITIVE", **e) for j, e in enumerate(raw, 1)]


KEY = ("2026-12-28", "01ab2345cd67")


@pytest.mark.parametrize("name,expected",[("inventory-v1",True),("inventory-v2",True),("other",False)])
def test_inventory_policy_versions_keep_legacy_packets_readable(name,expected):
    rows=fixture()
    next(e for e in rows if e["event"]=="item_policy")["name"]=name
    assert capture.packet(rows,*KEY,1)["inventory"] is expected


def test_export_excludes_raw_content_and_never_overwrites(tmp_path):
    (tmp_path / "对局.jsonl").write_text("\n".join(map(json.dumps, fixture())), encoding="utf8")
    dest, end = capture.save(tmp_path, tmp_path / "out", KEY, 1)
    text = dest.read_text(encoding="utf8")
    assert all(v not in text for v in ("SENSITIVE", "1040", "2080", "run_id", "time", "path", "mind", "binary"))
    data = json.loads(text)
    res = field.inspect(data)
    assert end["sent"] == end["accepted"] == 1 and res["warnings"] == []
    assert res["plan48"] and res["inventory"] and res["stack"] and res["changes"] == 1
    assert res["applied"] == {"洗牌": 1}
    assert res["compared"] == 1 and res["board_taps"] == 1 and res["reserve_taps"] == 0
    clicks = [e for e in field.events(data) if e["event"] == "accepted"]
    assert clicks[0]["cell"] == [2, 4]
    with pytest.raises(FileExistsError):
        capture.save(tmp_path, tmp_path / "out", KEY, 1)


def test_reserve_taps_are_not_counted_twice_on_the_board():
    raw = fixture()
    raw[8]["loose"] = True
    data = capture.packet(raw, *KEY, 1)
    info = field.inspect(data)
    assert info["accepted"] == 1 and info["reserve_taps"] == 1 and info["board_taps"] == 0
    assert next(e for e in field.events(data) if e["event"] == "accepted")["cell"] is None


def test_undo_and_mixed_preserve_exact_public_state():
    raw = fixture()
    past = [[], [[1, 4, 2999, 5]], [[1, 4, 2999, 5], [2, 4, 2998, 4]], [[1, 4, 2999, 5]], []]
    for rows in past[1:]:
        p = raw[6]
        raw.insert(-1, {**p, "situation": {**p["situation"], "past": rows, "mixed": True}})
    data = capture.packet(raw, *KEY, 2)
    boards = [e["situation"] for e in field.events(data) if e["event"] == "plan"]
    assert [s["past"] for s in boards] == past
    assert [s["mixed"] for s in boards] == [False, True, True, True, True]
    assert "gaps" in field.inspect(data)["warnings"]


def test_incomplete_corrupt_and_unexpected_fields_fail_closed():
    raw = fixture()
    with pytest.raises(ValueError):
        capture.packet(raw[:-1], *KEY, 1)
    with pytest.raises(ValueError):
        capture.packet(raw, KEY[0], "../../private", 1)
    data = capture.packet(raw, *KEY, 1)
    data["end"]["result"] = "won"
    with pytest.raises(ValueError):
        field.inspect(data)
    data["rows"][1][2]["private"] = "SENSITIVE"
    data["sha256"] = capture.checksum({k: v for k, v in data.items() if k != "sha256"})
    with pytest.raises(ValueError):
        field.inspect(data)
    raw[6]["situation"]["tiles"][0]["kind"] = "SENSITIVE"
    with pytest.raises(ValueError):
        capture.packet(raw, *KEY, 1)


def choose():
    p = NS(on_stuck=None, trace=Mock(), pending=[], clearing=[])
    s = solver.Situation([solver.Tile(0, 0, 1000, 4), solver.Tile(10, 0, 1000, 5, 4)], [0, 1, 2], 15)
    a = solver.Answer([solver.Option(i, 0, 0, 1) for i in (0, 1)], line=[0, 1])
    f = [NS(kind=t.kind, sure=True) for t in s.tiles]
    model = Mock()
    model.rates.return_value = ("blind", {0: .2, 1: .26}, 3)
    return scout.Advisor(model), p, s, a, f


def test_stack_taps_once_only_after_all_five_agree():
    adv, p, s, a, f = choose()
    out = adv.review(p, s, a, f)
    assert out.line == [1] and out.options[0].tile == 1 and a.line == [0, 1]
    assert adv.engine.rates.call_count == 5 and p.trace.event.call_args.kwargs["selected"] == 1
    adv.engine.rates.side_effect = [("blind", {0: .2, 1: v}, 1) for v in (.27, .3, .4, .35, .24)]
    assert adv.review(p, s, a, f) is a
    assert b"__declspec" not in scout.source()


@pytest.mark.parametrize("reason", ["known", "fog", "unsure", "pending", "clearing", "held", "item", "route", "unranked"])
def test_stack_never_overrides_guards(reason):
    adv, p, s, a, f = choose()
    if reason == "known":
        adv.engine.rates.return_value = ("known", {}, 0)
    if reason == "fog":
        s.fog = [(2, 4)]
    if reason == "unsure":
        f[1].sure = False
    if reason in ("pending", "clearing"):
        setattr(p, reason, [1])
    if reason == "held":
        s.held = 1
    if reason == "item":
        p.on_stuck = NS(proposed=s)
    if reason == "route":
        a.options[0].route_moves = 0
    if reason == "unranked":
        a.options.pop()
    assert adv.review(p, s, a, f) is a


def parse(flags):
    with patch.object(sys, "argv", ["play.py", "go", *flags.split()]), patch.object(play, "cmd_go") as go:
        play.main()
        return go.call_args.args[0]


def test_capture_has_no_implicit_grants():
    for cfg in ("--plan48", "--plan48-items --auto-rescue"):
        for opt in ("", "--stack-first"):
            args = parse(f"{cfg} --capture-round {opt}")
            assert args.capture_round and args.blind and args.tries == 1
            assert not (args.auto_revive or args.share_self or args.revive_ad)
            assert args.no_items == (cfg == "--plan48")
    for bad in ("--blind", "--plan48 --tries 2", "--plan48-items --auto-rescue --share-self",
                "--plan48-items --auto-rescue --auto-revive", "--plan48-items --auto-rescue --resume-stuck x"):
        with pytest.raises(SystemExit):
            parse(f"--capture-round {bad}")


def test_native_load_failure_precedes_connection():
    args = parse("--capture-round --stack-first --plan48")
    with patch.object(play, "open_plan48"), patch.object(play, "connect") as connect, \
            patch.object(scout, "load", side_effect=OSError("missing")), pytest.raises(play.Stop):
        play.cmd_go(args)
    connect.assert_not_called()


def test_stopped_round_exports_locally_without_retry(tmp_path):
    args = parse("--plan48 --capture-round")
    phone, session = Mock(fast=False), Mock(fingerprint="local")
    phone.clock.return_value = 1.0
    out = tmp_path / "out"
    with patch.object(play, "OUT", out), patch.object(play, "HERE", tmp_path), \
            patch.object(play.subprocess, "Popen"), patch.object(play, "stage", return_value=(2, 2)), \
            patch.object(play, "Guide") as guide, \
            patch.object(play.Plan48Player, "play", side_effect=play.NoBoard("blocked")), \
            pytest.raises(play.NoBoard):
        play.run(args, phone, None, Mock(), session)
    files = list((out / "field-review").glob("*.json"))
    assert len(files) == 1
    result = field.inspect(json.loads(files[0].read_bytes()))
    assert result["result"] == "blocked" and result["plan48"] and not result["inventory"]
    assert result["decisions"] == 0 and result["warnings"]
    phone.click.assert_not_called()
    guide.return_value.reach.assert_not_called()
