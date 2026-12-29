"""Local-only field packets. Build every field from a closed vocabulary or bounded numbers."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import secrets

from . import POLICY

SCHEMA = "sheep-field-v1"
ITEMS = {"移出": "M", "撤回": "U", "洗牌": "S", "复活": "R"}
RESULTS = ("won", "lost", "blocked", "stopped", "paused", "revived", "broken")
TILE = ("x", "y", "z", "kind", "pile", "lit")
CHOICES = ("early", "second_clear", "setup_move", "setup_shuffle", "revive_route", "solver")
SITUATION = ("kinds", "hidden", "moves", "shuffles", "undos", "last", "last_kind", "held")


def new_game():
    day = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    return day, secrets.token_hex(6)


def number(value, lo=-4096, hi=4096):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("invalid numeric field")
    return value


def flag(value):
    if type(value) is not bool:
        raise ValueError("invalid flag")
    return value


def vector(values, size=None):
    if type(values) is not list or len(values) > 1024 or (size is not None and len(values) != size):
        raise ValueError("invalid vector")
    return [number(v) for v in values]


def board(s, past):
    # Keep only changes to the already removed cards. Undo and relabelling can replace a suffix.
    history = [vector(row, 4) for row in s["past"]]
    common = 0
    for a, b in zip(past, history):
        if a != b:
            break
        common += 1
    frame = {k: number(s[k]) for k in SITUATION}
    frame.update(mixed=flag(s["mixed"]), bar=vector(s["bar"]), cleared=vector(s["cleared"]),
                 out=vector(s["out"]), fog=[vector(pair, 2) for pair in s["fog"]],
                 keep=common, add=history[common:],
                 tiles=[[number(t[k]) for k in TILE[:-1]] + [flag(t["lit"])] for t in s["tiles"]])
    return frame, history


def cell(face, grid):
    if grid is None:
        return None
    xy = [face["x"], face["y"], grid["x0"], grid["y0"], grid["unit"]]
    if not all(type(v) in (float, int) and isfinite(v) for v in xy) or xy[-1] <= 0:
        raise ValueError("invalid grid")
    return [number(round((xy[i] - xy[i+2]) / xy[-1]), -256, 256) for i in (0, 1)]


def checksum(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def packet(events, day, game, segment):
    """Return a new JSON tree. Never serialize arbitrary event keys, values, messages or filenames."""
    if date.fromisoformat(day).isoformat() != day or not re.fullmatch("[0-9a-f]{12}", game):
        raise ValueError("invalid anonymous id")
    data = dict(schema=SCHEMA, day=day, game=game, segment=number(segment, 1, 999),
                level=None, plan48=False, inventory=False, stack=False, items=False)
    rows, past, grid = [], [], None
    sent = accepted = gaps = 0
    started = finished = False
    for n, e in enumerate(events, 1):
        tag = e["event"]
        if finished or (tag == "start") != (n == 1):
            raise ValueError("expected exactly one segment")
        gaps += e.get("seq") != n
        step = number(e["step"], 0, 9999)
        if tag == "start":
            started = True
            if e["level"]:
                data["level"] = number(e["level"][0], 1, 9)
            data["items"] = flag(e["items"])
        elif tag == "policy":
            data["plan48"] = e["name"] == POLICY
        elif tag == "item_policy":
            data["inventory"] = e["name"] in ("inventory-v1", "inventory-v2")
        elif tag == "stack_policy":
            data["stack"] = e["name"] == "stack-v1"
        elif tag == "stack_choice":
            gains = [number(d, -10000, 10000) for d in e["gains"]]
            if len(gains) != 5:
                raise ValueError("missing stack estimates")
            rows.append(["B", step, number(e["original"]), number(e["candidate"]), number(e["selected"]), gains])
        elif tag == "item_plan" or (tag == "rescue" and e.get("action") == "item_compare"):
            reason = e.get("reason")
            rows.append(["I", step, reason if reason in CHOICES else "other",
                         sorted(ITEMS[v] for v in e.get("available", []) if v in ITEMS)])
        elif tag == "plan":
            grid = e["grid"]
            s, past = board(e["situation"], past)
            faces = [[number(f["kind"]), flag(f["sure"])] for f in e["faces"]]
            ans = e["answer"]
            ranks = [[number(o["tile"]), number(o["route_moves"])] for o in ans["options"]]
            rows.append(["P", step, s, faces, vector(ans["line"]), ranks])
        elif tag == "sent":
            sent += 1
        elif tag == "accepted":
            accepted += 1
            f = e["face"]
            loose = flag(e["loose"])
            rows.append(["A", step, None if loose else cell(f, grid), number(f["kind"]),
                         flag(f["sure"]), loose, vector(e["bar"])])
        elif tag == "rescue" and e.get("action") in ("try", "applied", "unavailable"):
            rows.append([{"try": "T", "applied": "D", "unavailable": "X"}[e["action"]],
                         step, ITEMS[e["item"]]])
        elif tag == "end":
            finished = True
            layout = e["layout"] or {}
            data["end"] = dict(result=e["result"] if e["result"] in RESULTS else "unknown",
                               step=step, first=number(e["first"], 0, 9999), sent=sent, accepted=accepted,
                               complete=flag(layout.get("complete", False)), gaps=gaps,
                               conflicts=None if e["conflicts"] is None else number(e["conflicts"], 0, 99999),
                               pending=len(e["pending"]), lost_frames=number(e["lost_frames"], 0, 9999999),
                               errors=number(e["log_errors"], 0, 9999999))
    if not (started and finished):
        raise ValueError("incomplete local log")
    data["rows"] = rows
    return {**data, "sha256": checksum(data)}


def save(folder: Path, out: Path, key, segment: int):
    with (folder / "对局.jsonl").open(encoding="utf8") as stream:
        data = packet((json.loads(line) for line in stream), *key, segment)
    dest = out / "field-review"
    if dest.resolve().parent != out.resolve() or dest.is_symlink():
        raise ValueError("invalid review folder")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = dest / f"{data['day']}-{data['game']}-{segment:02d}.json"
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8", newline="\n") as f:
        f.write(payload)
    return path, data["end"]
