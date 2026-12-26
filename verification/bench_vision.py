"""只读用原始决策帧对照开局、画面差分、亮牌、槽位和暗牌。不会连接手机。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--pixels", action="store_true", help="另测同一张本地 CGImage 的颜色转换")
    args = ap.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from player import Player
    from vision import Eye, Face, Grid

    cv2.setNumThreads(1)
    folder = args.folder
    with (folder / "log.jsonl").open() as f:
        frames = [r["image"] for r in map(json.loads, f) if r.get("clicks") and r.get("image")]
    with (folder / "对局.jsonl").open() as f:
        state = next(r for r in map(json.loads, f) if r["event"] == "calibration")

    def read(name):
        return cv2.cvtColor(cv2.imread(str(folder / name)), cv2.COLOR_BGR2RGB)

    first = read(frames[0])

    class Static:
        t, shots = 0., 0

        def capture(self):
            self.t += .03
            self.shots += 1
            return first

        def sleep(self, seconds):
            self.t += seconds

        def clock(self):
            return self.t

    # 开局仅给一张静止的首屏，不使用回放中的任何后续信息。
    opening = Player(Static(), moves=0, undos=0, shuffles=0, say=lambda s: None)
    opening.begin()
    stats = dict(open_shots=opening.phone.shots, open_virtual_s=round(opening.phone.t, 4),
                 faces=len(opening.frame.faces), loose=len(opening.frame.loose),
                 kinds=len(opening.eye.album.kinds), frame_count=len(frames))
    # 单独核对识别的一致性。两个版本固定用同一个图案编号、尺寸和网格。
    eye = Eye()
    for attr in ("size", "cut", "rail"):
        setattr(eye, attr, state[attr])
    eye.bar, eye.grid = Face(**state["bar"]), Grid(**state["grid"])
    with np.load(folder / "图案模板.npz") as data:
        eye.album.kinds = list(data["rgb"])
        eye.album.count = list(data["count"])
        eye.album.whole = list(data["whole"])

    times = {}
    def timed(key, func, *a, **kw):
        start = perf_counter()
        value = func(*a, **kw)
        times.setdefault(key, []).append(1000 * (perf_counter() - start))
        return value

    old = first
    digest = hashlib.sha256()
    for name in frames:
        current = read(name)
        timed("still", Player.still, old, current)
        old = current
        board = timed("look", eye.look, current, learn=False)
        below, piles = timed("below", eye.below, current, board)
        digest.update(repr((board, below, piles)).encode())
    stats["recognition_sha256"] = digest.hexdigest()
    if args.pixels:
        import mirror
        q = mirror.Quartz
        url = mirror.NSURL.fileURLWithPath_(str((folder / frames[0]).resolve()))
        source = q.CGImageSourceCreateWithURL(url, None)
        image = q.CGImageSourceCreateImageAtIndex(source, 0, None)
        rgb = mirror.pixels(image)
        for _ in range(24):
            assert np.array_equal(timed("pixels", mirror.pixels, image), rgb)
        stats["pixels_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
    stats["median_ms"] = {key: round(float(np.median(values)), 4) for key, values in times.items()}
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
