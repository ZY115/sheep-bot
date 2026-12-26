"""逐字段复核上一版和去旧假设版。只跳过机器负载相关的耗时。"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
from reproduce import HERE, check_ids
from tools.results import data


def compare(tag, version, other):
    meta = data(HERE/"manifests"/(tag+".csv"))
    reference = data(HERE/"results"/f"{version}.{tag}.csv")
    check_ids(meta, meta, reference)
    check_ids(meta, meta, other)
    keys = sorted(next(iter(reference.values())).keys() - {"ms"})
    digest = hashlib.sha256()
    errors = []
    for i in sorted(meta):
        r, s = reference[i], other[i]
        assert r.keys() == s.keys()
        assert float(r["ms"]) > 0 and float(s["ms"]) > 0
        for key in keys:
            if r[key] != s[key]:
                errors.append((i, key, r[key], s[key]))
        digest.update((",".join(s[k] for k in keys)+"\n").encode())
    print(f"{tag:<7} {version:<4} {len(meta)} 局，每局 {len(keys)} 个字段，差异 {len(errors)}，摘要 {digest.hexdigest()}", flush=True)
    if errors:
        raise ValueError(f"首批差异 {errors[:5]}")
    return len(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--confirm", type=Path, help="以重新运行 confirm 的输出目录替代随包重放数据")
    p.add_argument("--broader", type=Path, help="以重新运行 broader 的输出目录替代随包重放数据")
    args = p.parse_args()
    if not __debug__:
        p.error("请启用 Python 断言")
    total = 0
    for tag in ("confirm", "broader"):
        directory = getattr(args, tag)
        for version in ("base", "flat"):
            fname = f"{version}.{tag}.csv"
            other = data(directory/fname if directory else HERE/"results"/("replay."+fname))
            total += compare(tag, version, other)
    print(f"共 {total} 次复算。除耗时外，全部字段一致。")

