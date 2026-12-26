"""将固定的 1280 组合成局打到一份数据文件，方便验证和跨平台读取。"""
from collections import defaultdict
import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "verification/blind/results/manifest.csv"


def fingerprint(path):
    h = 14695981039346656037
    for b in path.read_bytes():
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return f"0x{h:016x}ULL"


def pack(folder, target):
    groups = defaultdict(list)
    data = []
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            raw = (folder / f"{i}.txt").read_bytes()
            if i != int(r["case"]) or hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise ValueError(f"wrong board {i}")
            cards = raw.decode("ascii").splitlines()
            if len(cards) != int(r["n"]) or not all(len(c.split()) == 4 for c in cards):
                raise ValueError(f"bad shape {i}")
            data.append(f"{i} {len(cards)} " + " ".join(cards))
            groups[r["group"]].append(i)
    if len(groups) != 10 or set(map(len, groups.values())) != {128}:
        raise ValueError("need ten groups of 128")
    # 前 80 局按每类一局交织。后面的牌也保留，方便整套复核。前 80 局不用于热身。
    order = [ids[i] for i in range(128) for ids in groups.values()]
    target.mkdir(parents=True, exist_ok=True)
    file = target / "boards.v1.dat"
    file.write_bytes(("\n".join(data[i] for i in order) + "\n").encode("ascii"))
    files = [file, ROOT/"solver/net.bin", ROOT/"solver/blind.bin"]
    keys = ["boardTag", "netTag", "blindTag"]
    checks = [f"constexpr uint64_t {k}={fingerprint(path)};" for k, path in zip(keys, files)]
    (target/"data.hpp").write_bytes(("#pragma once\n" + "\n".join(checks) + "\n").encode("ascii"))
    print(hashlib.sha256(file.read_bytes()).hexdigest(), len(order))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    pack(args.folder, args.out)
