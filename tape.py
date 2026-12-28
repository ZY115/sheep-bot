"""把一局里程序看到的每一眼录下来，第二天拿来改进：动画多快、点下去多久有反应、哪里在白等。

真机一天只有一局，所以每一局都要留下完整的记录。录像在 out/runs/…/录像.mp4，能直接用播放器看；每一帧和每一下点击的时间记在 录像.jsonl。
只录牌局本身：最上面的通知栏切掉，弹窗和微信的界面不录（那些由 items.py、guide.py 另外存截图，有别人名字的会糊掉）。

    uv run tape.py out/runs/20261226-080000            这一局录了多少，动画各要多久
    uv run tape.py out/runs/20261226-080000 12         第 12 下点击前后的画面，拼成一张图存到 out/tape.png
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from items import bare, buttons, floor
from slots import Slots, middle

TOP = 0.16  # 最上面这么多是通知会出现的地方
SCALE = 0.5


def hide_top(img: np.ndarray) -> np.ndarray:
    """通知里可能有别人的名字和消息：涂黑。"""
    out = np.array(img)
    out[: int(TOP * len(out))] = 0
    return out


def video_writer(path: Path, size: tuple[int, int]):
    """Keep the existing H.264 path when available. Never fetch an external codec."""
    writer = cv2.VideoWriter()
    for codec in ("avc1", "mp4v"):
        try:
            if writer.open(str(path), cv2.VideoWriter_fourcc(*codec), 15, size) and writer.isOpened():
                return writer, codec
        except cv2.error:
            pass
        writer.release()
    return writer, None


class Tape:
    """在另一个线程里存，不耽误点牌。来不及存的就丢掉，记下丢了几帧。"""

    def __init__(self, folder: Path):
        self.folder, self.jobs, self.lost, self.frames = folder, queue.Queue(), 0, 0
        # 只让未编码的原图占用名额。槽位、点击和时间戳都是小消息，不能挤掉录像帧。
        self.capacity = threading.BoundedSemaphore(48)
        self.video = self.notes = self.size = self.tone = None  # tone：没有弹窗的时候，按钮之间的底色
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def add(self, now: float, img: np.ndarray) -> None:
        """录一帧。img 以后不能再改。"""
        if not self.capacity.acquire(timeout=.006):
            self.lost += 1
        else:
            self.jobs.put(("帧", now, img))

    def tell(self, now: float, **info) -> None:
        """记一行：点了哪里（click）、槽里看到了什么（bar）。"""
        self.jobs.put(("记", now, info))

    def photo(self, name: str, img: np.ndarray) -> None:
        """存一张原尺寸的截图。"""
        self.jobs.put(("图", name, hide_top(img)))

    def close(self) -> None:
        if self.thread.is_alive():
            self.jobs.put(None)
            self.thread.join(20)

    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            what, a, b = job
            try:
                if what == "图":
                    # Use pathlib for non-ASCII filenames on Windows. b has already been masked.
                    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(b, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not ok:
                        raise OSError("JPEG encoding failed")
                    (self.folder / a).write_bytes(encoded.tobytes())
                elif what == "记":
                    self._note(t=round(a, 3), **b)
                elif self._board(b):
                    self._frame(a, b)
            except (cv2.error, OSError) as e:  # 录不成不要紧，牌接着打
                self.lost += what == "帧"
                self._note(error=str(e)[:200])
            finally:
                if what == "帧":
                    self.capacity.release()
        if self.video:
            self.video.release()
        if self.notes:
            self.notes.close()

    def _board(self, img: np.ndarray) -> bool:
        """三个道具按钮都露着、也没有被弹窗压暗，才是牌局。"""
        if not (spots := buttons(img)):
            return False
        tone = floor(img, spots)
        if self.tone is None or tone.sum() > self.tone.sum() + 20:  # 弹窗只会让它变暗，所以最亮的那次就是没有弹窗
            self.tone = tone
        return bare(img, spots, self.tone)

    def _note(self, **info) -> None:
        if not self.notes:
            self.notes = (self.folder / "录像.jsonl").open("a")
        self.notes.write(json.dumps(info, ensure_ascii=False) + "\n")

    def _frame(self, now: float, img: np.ndarray) -> None:
        small = cv2.resize(img[int(TOP * len(img)) :], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        small = small[: len(small) // 2 * 2, : small.shape[1] // 2 * 2]
        if self.video is None:
            self.size = small.shape[1::-1]
            self.video, codec = video_writer(self.folder / "录像.mp4", self.size)
            self._note(size=img.shape[:2], top=TOP, scale=SCALE, codec=codec)
        if small.shape[1::-1] != self.size or not self.video.isOpened():
            self.lost += 1
            return
        self.video.write(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        self._note(frame=self.frames, t=round(now, 3))
        self.frames += 1


def read(folder: Path) -> tuple[dict, list[tuple[float, np.ndarray]], list[tuple[float, float, float]]]:
    """读回一局：(说明, 每一帧的 (时间, 画面 BGR), 每一下点击的 (时间, x, y))。x、y 是原截图上的像素。"""
    lines = [json.loads(line) for line in (folder / "录像.jsonl").open()]
    info = next(line for line in lines if "size" in line)
    times = [line["t"] for line in lines if "frame" in line]
    video, frames = cv2.VideoCapture(str(folder / "录像.mp4")), []
    while (got := video.read())[0]:
        frames.append(got[1])
    return info, list(zip(times, frames)), [(line["t"], *line["click"]) for line in lines if "click" in line]


def sheet(folder: Path, n: int, before: float = 0.2, after: float = 1.8, wide: int = 8) -> np.ndarray:
    """第 n 下点击（从 1 数）前后的画面，从左到右、从上到下排好，每张上面写着离这一下点击多少秒。红圈是落点。"""
    info, frames, clicks = read(folder)
    t0, *_ = clicks[n - 1]
    out = []
    for t, img in frames:
        if not -before <= t - t0 <= after:
            continue
        img = img.copy()
        for at, x, y in clicks:
            if 0 <= t - at < 0.25:
                cv2.circle(img, (int(x * info["scale"]), int((y - info["top"] * info["size"][0]) * info["scale"])), 14, (0, 0, 255), 3)
        cv2.putText(img, f"{t - t0:+.2f}", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
        out.append(img)
    if not out:
        raise SystemExit("这一下点击前后没有录到画面。")
    out += [np.zeros_like(out[0])] * (-len(out) % wide)
    return np.vstack([np.hstack(out[i : i + wide]) for i in range(0, len(out), wide)])


def motion(folder: Path) -> dict:
    """从录像里量出动画多快，用来校准仿真手机，也看看哪里在白等。没量到的是 None。

    反应：点下去多久画面才有变化；其余见 slots.py。
    """
    info, frames, clicks = read(folder)
    lag, slots = [], Slots()
    for t, x, y in clicks:
        at = np.s_[max(0, int((y - info["top"] * info["size"][0]) * info["scale"]) - 8) :, max(0, int(x * info["scale"]) - 8) :]
        crop = lambda img: img[at][:16, :16].astype(int)
        before = next((img for s, img in reversed(frames) if s < t), None)
        if before is not None:
            lag += [s - t for s, img in frames if 0 < s - t < 1 and np.abs(crop(img) - crop(before)).mean() > 12][:1]
    for line in map(json.loads, (folder / "录像.jsonl").open()):
        if "bar" in line:
            slots.look(line["t"], line["bar"])
        elif "click" in line:
            slots.click(line["t"], line["kind"], line["had"])
    slots.judge()
    return dict(反应=middle(lag), 飞=middle(slots.fly), 消失=middle(slots.fade), 占=slots.kept, 不占=slots.freed)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    if len(sys.argv) > 2:
        out = Path(__file__).resolve().parent / "out" / "tape.png"
        cv2.imwrite(str(out), sheet(folder, int(sys.argv[2])))
        print(f"已存到 {out}")
        return
    _, frames, clicks = read(folder)
    span = frames[-1][0] - frames[0][0] if frames else 0
    gaps = sorted(b[0] - a[0] for a, b in zip(frames, frames[1:]))
    if not gaps:
        raise SystemExit("没有录到画面")
    print(f"录了 {len(frames)} 帧、{len(clicks)} 下点击，共 {span:.0f} 秒；两帧之间一般隔 {1000 * middle(gaps):.0f} 毫秒")
    print("动画（秒）：" + "，".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in motion(folder).items()))


if __name__ == "__main__":
    main()
