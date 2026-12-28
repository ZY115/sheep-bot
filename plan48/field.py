"""Inspect anonymized field packets without access to images, the solver, or a phone."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re

from .capture import CHOICES, ITEMS, RESULTS, SCHEMA, SITUATION, TILE, checksum, flag, number, vector


def require(condition):
    if not condition:
        raise ValueError("采集文件结构或校验和不匹配")


def events(data):
    """Validate the closed packet format. Yield the public coordinates needed by evidence.partial."""
    fields = "schema day game segment level plan48 inventory stack items end rows sha256".split()
    require(set(data) == set(fields) and data["schema"] == SCHEMA)
    require(checksum({k: v for k, v in data.items() if k != "sha256"}) == data["sha256"])
    require(date.fromisoformat(data["day"]).isoformat() == data["day"])
    require(re.fullmatch("[0-9a-f]{12}", data["game"]))
    number(data["segment"], 1, 999)
    if data["level"] is not None:
        number(data["level"], 1, 9)
    for field in ("plan48", "inventory", "stack", "items"):
        flag(data[field])
    end = data["end"]
    require(set(end) == set("result step first sent accepted complete gaps conflicts pending lost_frames errors".split()))
    require(end["result"] in (*RESULTS, "unknown"))
    flag(end["complete"])
    for key in end.keys() - {"result", "complete"}:
        if key != "conflicts" or end[key] is not None:
            number(end[key], 0, 9999999)
    yield dict(event="start", level=data["level"], items=data["items"])
    item = {v: k for k, v in ITEMS.items()}
    past, count = [], 0
    for tag, step, *args in data["rows"]:
        number(step, 0, 9999)
        if tag == "P":
            frame, faces, line, ranks = args
            require(set(frame) == set(SITUATION) | {"mixed", "bar", "out", "cleared", "tiles", "fog", "keep", "add"})
            keep = number(frame["keep"], 0, len(past))
            past = past[:keep] + [vector(v, 4) for v in frame["add"]]
            tiles = []
            for row in frame["tiles"]:
                values = [*vector(row[:-1], 5), flag(row[-1])]
                tiles.append(dict(zip(TILE, values)))
            s = {k: number(frame[k]) for k in SITUATION}
            s.update(tiles=tiles, past=past, bar=vector(frame["bar"]), mixed=flag(frame["mixed"]),
                     out=vector(frame["out"]), cleared=vector(frame["cleared"]),
                     fog=[vector(v, 2) for v in frame["fog"]])
            opts = [dict(tile=number(i), route_moves=number(r)) for i, r in ranks]
            yield dict(event="plan", step=step, situation=s, answer=dict(line=vector(line), options=opts),
                       faces=[dict(kind=number(k), sure=flag(b)) for k, b in faces])
        elif tag == "A":
            point, kind, sure, loose, bar = args
            if point is not None:
                vector(point, 2)
            count += 1
            yield dict(event="accepted", step=step, cell=point, kind=number(kind), sure=flag(sure),
                       loose=flag(loose), bar=vector(bar))
        elif tag in ("T", "D", "X"):
            code, = args
            yield dict(event="rescue", step=step, item=item[code],
                       action={"T": "try", "D": "applied", "X": "unavailable"}[tag])
        elif tag == "B":
            a, b, c, gain = args
            require(len(gain) == 5)
            yield dict(event="stack_choice", step=step, original=number(a), candidate=number(b),
                       selected=number(c), gains=[number(g, -10000, 10000) for g in gain])
        elif tag == "I":
            reason, codes = args
            require(reason in (*CHOICES, "other") and type(codes) is list)
            yield dict(event="item_plan", step=step, reason=reason, available=[item[c] for c in codes])
        else:
            raise ValueError("未知记录类型")
    require(count == end["accepted"])
    yield dict(event="end", **end)


def inspect(data):
    records = list(events(data))
    plans = [e for e in records if e["event"] == "plan"]
    choices = [e for e in records if e["event"] == "stack_choice"]
    changes = sum(e["original"] != e["selected"] for e in choices)
    loose = sum(e["loose"] for e in records if e["event"] == "accepted")
    used = Counter(e["item"] for e in records if e["event"] == "rescue" and e["action"] == "applied")
    end = data["end"]
    warnings = [k for k in ("errors", "gaps", "pending", "conflicts", "lost_frames") if end[k]]
    if end["sent"] != end["accepted"]:
        warnings.append("点击数不一致")
    if (not plans or plans[0]["step"] or plans[0]["situation"]["past"] or plans[0]["situation"]["bar"]
            or plans[0]["situation"]["mixed"] or end["first"]):
        warnings.append("未确认完整开局")
    if not data["level"]:
        warnings.append("关卡未知")
    return dict(game=data["game"], day=data["day"], segment=data["segment"], level=data["level"],
                plan48=data["plan48"], stack=data["stack"], inventory=data["inventory"], decisions=len(plans),
                compared=len(choices), changes=changes, applied=dict(used), result=end["result"],
                accepted=end["accepted"], board_taps=end["accepted"]-loose, reserve_taps=loose,
                sent=end["sent"], warnings=warnings)


def main():
    parser = ArgumentParser(description="只读检查本机待分享的单局文件，不联网、不操作手机。")
    parser.add_argument("files", type=Path, nargs="+")
    seen = set()
    for path in parser.parse_args().files:
        try:
            summary = inspect(json.loads(path.read_bytes()))
            key = summary["game"], summary["segment"]
            require(key not in seen)
            seen.add(key)
        except (ValueError, OSError, TypeError, IndexError, KeyError, OverflowError):
            parser.error("内容损坏、格式错误或分段重复，请勿分享。")
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
