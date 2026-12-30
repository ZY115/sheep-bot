"""Recompute the archived synthetic win rates and paired intervals. No solver or build needed."""
from collections import defaultdict
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
import csv
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ("H2", "C2", "R2", "L2", "A2", "G2")
FAMILIES = ("urn", "split", "path6", "split6", "path3", "split3")
COLUMNS = ("run", "shape", "deal", "family", "sensor", "lit", *ARMS)
RUNS = {"narrow": (768, 2), "open": (384, 1), "shift": (192, 1),
        "missing": (192, 1)}
COMPARE = (("R2", "G2"), ("C2", "L2"), ("R2", "A2"), ("A2", "G2"), ("H2", "G2"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def effect(rows, a, b):
    changes = defaultdict(list)
    saved = lost = 0
    for row in rows:
        d = int(row[b]) - int(row[a])
        changes[row["shape"]].append(d)
        saved += d > 0
        lost += d < 0
    assert len({len(v) for v in changes.values()}) == 1
    values = [fmean(v) for v in changes.values()]
    mid, half = fmean(values), 1.96 * stdev(values) / sqrt(len(values))
    return dict(saved=saved, lost=lost, net=saved-lost,
                delta_pp=round(100*mid, 5), low_pp=round(100*(mid-half), 5),
                high_pp=round(100*(mid+half), 5))


def sections(path):
    data = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == COLUMNS
        for row in reader:
            assert len(row) == len(COLUMNS)
            assert all(row[key] in ("0", "1") for key in ARMS)
            data[row["run"]].append(row)
    assert set(data) == set(RUNS)
    for name, (n, repeats) in RUNS.items():
        rows = data[name]
        assert len(rows) == n * 6 * repeats
        for i, row in enumerate(rows):
            deal = i // repeats
            assert int(row["deal"]) == deal and int(row["shape"]) == deal // 6
            assert row["family"] == FAMILIES[deal % 6] and int(row["lit"]) > 0
            assert row["sensor"] in ("tight", "broad")
            if repeats == 2:
                assert row["sensor"] == ("tight", "broad")[i % 2]
            else:
                assert row["sensor"] == rows[i - i % 6]["sensor"]
            if name not in ("narrow", "open", "shift"):
                base = data["narrow" if repeats == 2 else "shift"][i]
                assert all(row[k] == base[k] for k in COLUMNS[1:6])
        yield name, rows


def main():
    proof = json.loads((HERE / "index.json").read_bytes())
    for name, value in proof["sources"].items():
        assert digest(ROOT / name) == value, name
    path = HERE / "scores.csv.gz"
    assert digest(path) == proof["scores"]
    total = 0
    for name, rows in sections(path):
        entry = proof["runs"][name]
        assert len(rows) == entry["observations"]
        assert len({r["deal"] for r in rows}) == entry["deals"]
        total += len(rows) * len(ARMS)
        wins = {a: sum(int(r[a]) for r in rows) for a in ARMS}
        assert wins == entry["wins"]
        for a, b in COMPARE:
            assert effect(rows, a, b) == entry["paired"][a + "_" + b]
        delta = entry["paired"]["R2_G2"]
        print(name, len(rows), "per policy", wins, "R2 to G2", delta)
        if name == "narrow":
            for mode in ("tight", "broad"):
                group = [r for r in rows if r["sensor"] == mode]
                info = entry["sensors"][mode]
                assert {a: sum(int(r[a]) for r in group) for a in ARMS} == info["wins"]
                assert effect(group, "R2", "G2") == info["paired"]
                print(mode, info)
    assert total == 82944
    print("Matched", total, "synthetic episodes across 8064 distinct deals")


if __name__ == "__main__":
    if not __debug__ or sys.platform != "win32":
        raise SystemExit("Run the offline audit on Windows with assertions enabled")
    main()
