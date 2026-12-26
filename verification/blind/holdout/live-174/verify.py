"""Windows 实战留出样本核验。仅用标准库，不调用求解器，也不写训练目录。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {"observations.json", "reference.json", "layouts.json",
         "protocol.json", "timing.json", "tutorial.json"}


def require(ok, reason):
    if not ok:
        raise SystemExit(f"FAIL  {reason}")


def load():
    meta = json.loads((HERE / "manifest.json").read_bytes())
    require(meta["id"] == "live-174" and meta["split"] == "real_game_holdout"
            and meta["use_for_training"] is False and meta["use_for_tuning"] is False
            and meta["include_in_aggregate_win_rate"] is False, "holdout policy")
    require(set(meta["file_sha256"]) == FILES, "file list")
    data = {}
    for name, digest in meta["file_sha256"].items():
        buf = (HERE / name).read_bytes()
        require(sha256(buf).hexdigest() == digest, f"checksum {name}")
        data[name] = json.loads(buf)
    return meta, data


def check_trace(meta, data):
    segments = meta["segments"]
    require([(s["segment"], s["first"], s["step"]) for s in segments]
            == [(1, 0, 87), (2, 87, 134), (3, 134, 174)], "segment boundaries")
    score = meta["score"]
    require(score["level"] == [2, 2] and score["steps"] == 174
            and score["result"] == "won" and not score["items"], "score")
    events = data["reference.json"]
    views = data["observations.json"]
    require(len(views) == 123, "plan count")
    require(all(1 <= r["segment"] <= 3 for r in events + views), "segment index")
    bar, accepted = [], []
    for s in segments:
        idx = s["segment"]
        tag = f"segment {idx}"
        require(s["blind"] and not (s["items"] or s["rescue"] or s["used"]
                or s["lost_frames"] or s["log_errors"]), f"{tag} flags")
        require(s["first"] == len(accepted), f"{tag} start")
        part = [r for r in events if r["segment"] == idx]
        plans = [r for r in views if r["segment"] == idx]
        require(len(plans) == s["plan_count"] > 0, f"{tag} plan count")
        require(plans[0]["step"] == s["first"] == len(plans[0]["situation"]["past"]),
                f"{tag} resume history")
        require(sum(r["event"] == "sent" for r in part) == s["sent_count"], f"{tag} sent")
        cursor = 0
        for r in part:
            step = r["step"]
            if r["event"] == "plan":
                require(cursor < len(plans), f"{tag} extra plan")
                p = plans[cursor]
                cursor += 1
                require(all(r[k] == p[k] for k in ("seq", "step", "decision"))
                        and step == len(accepted), f"{tag} plan at {step}")
                v = p["situation"]
                require(v["bar"] == bar, f"{tag} plan tray at {step}")
                require(not (v["moves"] or v["shuffles"] or v["undos"] or v["mixed"]
                             or any(v["out"])), f"{tag} item state at {step}")
            elif r["event"] == "accepted":
                k = r["face"]["kind"]
                require(step == len(accepted) + 1 and not r["loose"] and k >= 0,
                        f"{tag} accepted at {step}")
                if bar.count(k) == 2:
                    bar = [t for t in bar if t != k]
                else:
                    bar.insert(bar.index(k) if k in bar else len(bar), k)
                require(bar == r["bar"] and len(bar) < 7, f"tray at {step}, expected {bar}")
                accepted.append(r)
        require(cursor == len(plans) and len(accepted) == s["step"]
                and len(accepted) - s["first"] == s["accepted_count"]
                and bar == s["bar"], f"{tag} end")
    require(len(accepted) == 174 and not bar and segments[-1]["won"], "finish")
    print("Trace OK   174 confirmed moves, 123 plans, 2 resumes, no items, empty tray")
    return accepted


def check_layout(data, accepted):
    layouts = data["layouts.json"]
    require([s["segment"] for s in layouts] == [1, 2, 3], "layout order")
    final = layouts[-1]
    left = final["spots"].copy()
    require(final["complete"] and len(left) == len(accepted)
            and all(c["gone"] and c["kind"] >= 0 for c in left), "final layout")
    for r in accepted:
        f = r["face"]
        x, y = f["x"], f["y"]
        label = f"step {r['step']} at ({x},{y})"
        top = min((c for c in left if c["x"] == x and c["y"] == y),
                  key=lambda c: c["level"], default=None)
        require(top is not None, f"{label} missing")
        require(top["kind"] == f["kind"], f"{label} kind mismatch, found {top}")
        cover = next((c for c in left if c is not top and c["level"] <= top["level"]
                      and abs(c["x"] - x) < 8 and abs(c["y"] - y) < 8), None)
        require(cover is None, f"{label} blocked or tied with {cover}")
        left.remove(top)
    require(not left, "remaining cards")
    print("Layout OK  Recorded order fits the reconstruction. One capture conflict still needs review.")
    return final["spots"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-dir", type=Path, help="核验通过后，将试验牌面写入指定的新目录")
    args = parser.parse_args()
    meta, data = load()
    print("Holdout    live-174, stage 2 only, recorded conflicts", [s["conflicts"] for s in meta["segments"]])
    cards = check_layout(data, check_trace(meta, data))
    if args.board_dir is not None:
        # 与 whole.py 的坐标顺序和 z 方向一致，裁判不接收真机点击顺序。
        cards = sorted(cards, key=lambda c: (c["y"], c["x"], c["level"]))
        board = "".join(f"{c['x']} {c['y']} {-c['level']} {c['kind']}\n" for c in cards)
        args.board_dir.mkdir(parents=True, exist_ok=False)
        (args.board_dir / "0.txt").write_bytes(board.encode("ascii"))
        (args.board_dir / "ids").write_bytes(b"0\n")
        print("Diagnostic board only", args.board_dir)


if __name__ == "__main__":
    main()
