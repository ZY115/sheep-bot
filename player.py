"""自动游玩的主循环：看画面 → 想好接下来的几张 → 连着点 → 核对。

知道位置和图案的几张一口气点完，包括还压在前一张下面的：前一张一点掉，它就能点了。
手机要是跟不上，就改成瞄到它亮了再接着点。
点完一串，只要刚露出来的地方看清了就开始想下一串，想好就点。牌还在飞、槽里还在消除都不要紧，边想边核对；
槽快满了、或者好几串没有停下来仔细核对过，才等动画放完。

只依赖一个“手机”对象（capture / click / sleep / clock），所以真机和仿真用的是同一套代码。
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import solver
from ponder import Review, choose
from items import buttons
from slots import Slots
from tape import Tape
from vision import TILE, Eye, Face, Frame, near, small
from world import Layout, Shelf, World, overlap


ITEMS = 2, 1, 1  # 默认能用几次：移出（复活也算一次）、洗牌、撤回
PATIENCE = 10.0  # 点击后最多等几秒：通知横幅几秒后会自己消失
HURRY = 10  # 最多连着几串不等动画放完
BLOCKED = "有些牌突然看不见了，可能有弹窗或通知"
STALL = 8.0  # 点完以后画面一模一样这么久，就不再当成镜像卡住了：可能真的什么都没动。很少用得上，宁可多等：补错一下，槽就可能满了
FROZEN = 30.0  # 同上，但万一其实都点上了、再补一张槽就满了的时候，要等这么久


class Stop(Exception):
    """需要停下来，并告诉用户原因。"""


class Halt(Stop):
    """是用户自己让它停的：动了鼠标，或者切到了别处。"""


class NoBoard(Stop):
    """面前没有牌：可能还在首页，或者有弹窗。"""


class Blocked(Stop):
    """牌局被弹窗之类的东西盖住了，弄走以后可以接着玩。why：怎么回事。"""

    def __init__(self, why: str):
        super().__init__(f"{why}，已停止。处理好以后再运行一次，会接着玩。")
        self.why = why


class Lost(Stop):
    """这一局没有办法了，只能重新开始。"""


def names(faces: list[Face]) -> list[int]:
    return [f.kind for f in faces]


def resting(bar: list[int]) -> bool:
    """槽停下来以后可能是这样：不会有三张一样的，也不会满。不是的话，就是动画没放完、画面卡住了，或者认错了。"""
    return len(bar) < 7 and all(bar.count(k) < 3 for k in bar)


def among(f: Face, faces: list[Face]) -> bool:
    """这个位置上有没有这张牌（位置允许差几个像素）。"""
    return any(near(f, o, 0.06) and f.kind == o.kind for o in faces)


def same(a: Frame, b: Frame, bar: bool = True) -> bool:
    """两帧里的牌完全一样。bar=False：不管槽里的。"""
    pairs = ((a.faces, b.faces), (a.loose, b.loose), *([(a.bar, b.bar)] if bar else []))
    return all(len(p) == len(q) and all(among(f, q) for f in p) for p, q in pairs)


class Player:
    """玩一关。

    on_stuck(player, 建议) 在走投无路时调用，负责把道具用掉（见 items.Helper）。返回用掉的道具的名字；
    空的 = 画面已经变了，但不知道用的是什么；False = 这个道具拿不到，已经 deny 了，换一个；None = 没有办法了。
    moves、shuffles、undos 是还能用几次移出（复活也算一次）、洗牌、撤回。不写的话，看画面上的按钮是亮是暗。
    """

    def __init__(
        self,
        phone,
        shelf: Shelf | None = None,
        moves: int | None = None,
        shuffles: int | None = None,
        undos: int | None = None,
        seconds: float = 0.02,
        rollouts: int = 10_000_000,  # 只是个上限，平时由 seconds 说了算
        threads: int | None = None,
        total: int | None = None,
        on_stuck=None,
        log: Path | None = None,
        home: Path | None = None,
        say=print,
    ):
        self.phone, self.shelf, self.say = phone, shelf, say
        self.given, self.total = (moves, shuffles, undos), total  # 用户说明了还能用几次的道具；没说的按默认，接着玩时按上次的
        self.moves, self.shuffles, self.undos = (d if n is None else n for n, d in zip(self.given, ITEMS))
        self.advice: list[str] = []  # 走不下去时，能用的道具，推演结果最好的在最前
        self.last_straw: Face | None = None  # 要复活得先点满槽：点这张，复活以后最有利
        self.revived = False  # 复活用过了
        self.denied: set[str] = set()  # 这一局拿不到的道具，例如只能看广告
        self.used: list[str] = []  # 这一局用过的道具
        self.seconds, self.rollouts, self.threads = seconds, rollouts, threads
        self.session: solver.Session | None = None
        self.trace = None
        self.on_stuck, self.log, self.home = on_stuck, log, home
        self.resume_stuck = None
        self.slots = Slots(home / "motion.json" if home else None)
        self.eye = Eye()
        self.world: World | None = None
        self.path: Path | None = None  # 布局存到哪里；None = 不存
        self.frame: Frame | None = None  # 最近一次核对过的画面
        self.dims: list = []
        self.pending: list[tuple[Face, bool]] = []  # 点了但还没核对的牌：(牌, 是不是移出的牌)
        self.pace = {way: deque(maxlen=9) for way in ("抢点", "一口气", "接着点")}  # 几种快的点法，最近几次漏没漏
        self.naps: dict[str, tuple[int, int]] = {}  # 老是漏的点法：(歇到第几步, 下回再漏就歇多少步)
        self.brisk: deque = deque(maxlen=30)  # 又快又短地点的时候，最近几串漏没漏
        self.canvas: np.ndarray | None = None  # 牌堆最新的样子：最近一张停稳的画面，再贴上之后变了的地方
        self.taken: list[Face] = []  # 那张停稳的画面之后又点掉的牌
        self.dirty: list[tuple[Face, tuple, bool]] = []  # 其中哪些还没贴上新画面，见 scars
        self.pasted: list[tuple[Face, tuple, bool]] = []  # 刚贴上、还没看清的
        self.strange: list[Face] = []  # 刚贴上的地方，没见过的图案
        self.looks: list[np.ndarray] = []  # pending 里的每张牌，点它之前是什么样子
        self.shots = [0, 0.0]  # 上次记日志以后，截了几张图、一共花了几秒
        self.at = 0.0  # 最近一张截图是什么时候的
        self.prior: np.ndarray | None = None  # 最近一张截图
        self.beat = -1e9  # 上次看到画面有任何变化是什么时候。没有牌在动的时候，画面是完全静止的，和镜像卡住了看不出区别
        self.tapped = -1e9  # 上次点击是什么时候
        self.hits: list[float] = []  # pending 里的每张牌，是什么时候点的
        self.recalled = False  # 槽的位置是照上次的记录来的，还没有核对过
        self.warned = False  # 提醒过图案太多了
        self.paced = self.given == (0, 0, 0) and not shelf and total is None
        self.review_mode = "live" if seconds > 0 and threads != 1 else "off"
        self.check_for = "other"
        self.guard_next = False
        self.tail_until = -1
        self.tail_gap = 0.0
        self.frame_delay = .028
        self.response_times = deque(maxlen=24)
        self.clear_times = deque(maxlen=24)
        self.empty_tray = None
        self.last_landing = None
        self.estimate_at = None
        self.sober: tuple = ()  # 上次是在什么时候为了用道具又仔细看了一遍
        self.balked = 0  # 连着几次要点的牌和想的不一样、没有点
        self.soothed = -1e9  # 上次说“画面没跟上”是什么时候
        self.settled = True  # 槽里的动画放完了、也核对过了
        self.hurried = 0  # 有几串没有等动画放完
        self.clearing: list[tuple[int, float]] = []  # 凑齐了三张、但还没看到它们从槽里消失的图案，各是什么时候凑齐的
        self.fading: set[int] = set()  # 点这一串之前，就已经凑齐了、还没消失的
        self.marks: list[tuple[str, float]] = []  # 每件事发生在第几秒，记到日志里，用来看时间花在哪
        self.steps = self.first = 0  # first：接着上次玩的话，上次走到第几步
        self.won = False  # 这一关打完了
        self.shape: tuple = ()  # 截图大小
        for folder in (log, home):
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
        self.tape = Tape(log) if log else None  # 录下看到的每一眼
        self.photo_names = {p.name for p in log.glob("*.jpg")} if log else set()

    # ---------------------------------------------------------------- 截图和记录

    def timed(self, stage, fn, *args, **kwargs):
        if self.trace:
            return self.trace.measure(stage, fn, *args, **kwargs)
        return fn(*args, **kwargs)

    def shoot(self) -> np.ndarray:
        begin = self.phone.clock()
        img = self.timed("capture", self.phone.capture)
        now = self.phone.clock()
        if self.prior is None or self.prior.shape != img.shape or self.different(self.prior, img, 0):
            self.beat = now
        self.prior = img
        self.shots = [self.shots[0] + 1, self.shots[1] + now - begin]
        duration = now - begin
        if 0 < duration < .2:
            self.frame_delay = .8 * self.frame_delay + .2 * duration
        if self.trace:
            self.trace.event("frame", shape=img.shape, capture_ms=round(1000*(now-begin), 2),
                             backend=getattr(self.phone, "last_capture", "simulator"))
        self.timed("store", self.film, img, now)
        self.at = now
        return img

    def live(self) -> bool:
        """刚拍的这张能不能当真。点完以后，牌要飞大半秒，画面一直在变；这时候拍到一模一样的两张，多半是镜像卡住了：停在半空的牌看着也像停稳了，不能信。"""
        return self.beat >= self.at or self.beat - self.tapped > 0.5 or self.at - self.tapped > STALL

    def film(self, img: np.ndarray, now: float) -> None:
        if self.tape:
            self.tape.add(now, img)

    def glance(self, img: np.ndarray) -> Frame:
        """动画途中的一眼：只认已知图案。顺便记下槽里有什么，以后可以量动画多快。"""
        now = self.timed("vision", self.eye.look, img, learn=False)
        if self.eye.bar:
            row = [[round(f.x), f.kind] for f in now.bar]
            self.slots.look(self.at, row)
            if (self.empty_tray and self.eye.rail and len(self.clearing) == 1
                    and not now.loose and self.aligned(now.bar, img.shape[1])):
                kind, since = self.clearing[0]
                before = names(now.bar)
                if before.count(kind) == 3:
                    self.last_landing = (kind, since, [v for v in before if v != kind])
            if self.tape:
                self.tape.tell(self.at, bar=row)
        return now

    def study(self, img: np.ndarray) -> tuple[np.ndarray, Frame]:
        """停稳了的画面：认牌，没见过的图案学下来。返回 (画面, 牌)。

        有认不准的，多半是“只剩一半了”之类的提示条、飘着的雪花压着牌，等它走开再认；也可能真的是两种很像的图案，过几秒还是那样就学下来。最多等 5 秒。
        """
        begin, first, album = self.phone.clock(), img, self.eye.album
        clean: list[Face] = []  # 每张牌只要有一眼是干净的，就算认准了：雪花不会一直压着同一张
        while True:
            album.now = self.phone.clock()
            late, frame = album.now - begin >= 5, self.timed("vision", self.eye.look, img, learn=False)
            cards = (*frame.faces, *frame.bar, *frame.loose)
            clean += [f for f in cards if f.sure and not among(f, clean)]
            if late or all(among(f, clean) for f in cards):
                img = img if img is first else self.settle(1.0)
                frame = self.timed("vision", self.eye.look, img)
                cards = (*frame.faces, *frame.bar, *frame.loose)
                if late or all(f.sure or among(f, clean) for f in cards):
                    return img, frame
            for f in cards:
                if not f.sure and f.kind >= 0:  # 记下它现在的样子
                    album.again(cv2.blur(album.crop(img, f, self.eye.grid), (5, 5)))
            self.timed("wait", self.phone.sleep, 0.2)
            img = self.shoot()

    @staticmethod
    def different(a: np.ndarray, b: np.ndarray, tolerance: int) -> int:
        """精确保留每三行、三列抽一像素的规则。列抽样留到最后，避免打包和逐像素转 int16。"""
        if not a.size:
            return 0
        gap = cv2.absdiff(a[::3], b[::3])
        stable = cv2.inRange(gap, (0, 0, 0), (tolerance,) * 3)[:, ::3]
        return stable.size - np.count_nonzero(stable)

    @staticmethod
    def still(a: np.ndarray, b: np.ndarray, box: tuple = np.s_[:, :], part: float = 0.002) -> bool:
        """两张截图（的 box 这一块）几乎一样。"""
        if a.shape != b.shape:
            return False
        left, right = a[box], b[box]
        h, w = left[::3, ::3].shape[:2]
        return bool(h * w and Player.different(left, right, 30) / (h * w) < part)

    same = staticmethod(same)

    def calm(self, a: np.ndarray | None, b: np.ndarray) -> bool:
        """从牌堆到槽，前后两张截图里没有东西在动。飞着的牌不一定认得出来，所以不能只比认出来的牌。"""
        return a is not None and self.still(a, b, self.field(b))

    def field(self, img: np.ndarray) -> slice:
        """从牌堆到槽这一片。最上面的时间、最下面的按钮没人碰也会一直在动，所以不看。"""
        g, bar = self.eye.grid, self.eye.bar
        return np.s_[max(0, int(g.y0 - g.margin)) if g else int(0.06 * len(img)) : int(bar.y + 1.1 * bar.h) if bar else int(0.85 * len(img))]

    def covered_up(self, img: np.ndarray) -> bool:
        """除了刚点过的地方，还有一大片和原来不一样：多半是弹窗、通知盖住了。飞着的牌只占一点点。"""
        delta = cv2.absdiff(img[::4], self.canvas[::4])
        gap = cv2.inRange(delta, (0, 0, 0), (30, 30, 30))[:, ::4] == 0
        for _, (y, x), _ in self.dirty:
            gap[y.start // 4 : y.stop // 4 + 1, x.start // 4 : x.stop // 4 + 1] = False
        area = self.field(img)
        return bool(gap[area.start // 4 : area.stop // 4].mean() > 0.06)

    def settle(self, limit: float = 4.0, quiet: float = 0.12) -> np.ndarray:
        """等画面停稳：连着 quiet 秒没有东西在动。"""
        last, waited, still = self.shoot(), 0.0, 0.0
        while waited < limit:
            self.timed("wait", self.phone.sleep, 0.12)
            waited += 0.12
            img = self.shoot()
            still = still + 0.12 if self.calm(last, img) else 0.0
            if still > quiet - 0.01:
                return img
            last = img
        return last

    def keep(self, img: np.ndarray) -> None:
        """img 是一张停稳了的完整画面：之后变了的地方都贴在它上面。"""
        self.canvas, self.taken, self.dirty, self.pasted = np.array(img), [], [], []

    def mark(self, what: str) -> None:
        self.marks.append((what, round(self.phone.clock(), 2)))

    def note(self, img: np.ndarray, tag: str = "", **info) -> None:
        """每一步存一张截图和一行记录，出问题时可以回放。"""
        if not self.log:
            return
        # 重试、撤回或同一步连续用道具，可能再次记录同一帧编号。
        # Tape 异步写盘，检查磁盘文件是否已存在可能来不及。
        root = f"{self.steps:03d}{tag}"
        name, count = root + ".jpg", 1
        while name in self.photo_names:
            count += 1
            name = f"{root}-{count}.jpg"
        self.photo_names.add(name)
        self.tape.photo(name, img)
        self.jot(image=name, **info)

    def jot(self, **info) -> None:
        with (self.log / "log.jsonl").open("a") as f:
            f.write(json.dumps({"step": self.steps, **info, "shots": [self.shots[0], round(self.shots[1], 3)], "marks": self.marks}, ensure_ascii=False) + "\n")
        self.marks, self.shots = [], [0, 0.0]

    # ---------------------------------------------------------------- 开局和续玩

    def begin(self) -> np.ndarray:
        """认出开局。如果和上次停下时是同一个画面，就接着玩。"""
        if self.resume_stuck is not None:
            self.resume_stuck.verify(self.phone.capture())
        img = self.settle(quiet=0.5)  # 牌可能还在一张张摆出来
        self.keep(img)
        self.shape = img.shape
        if self.resume_stuck is not None:
            return self.resume_stuck.apply(self, img)
        if old := self.recall():
            mine, eyes, now = dict(vars(self)), [old["eye"]], None
            for again in (True, False):
                try:
                    now = self.pick_up(img, old)
                    break
                except Stop:
                    raise
                except Exception as e:
                    vars(self).update(mine)
                    if again and (old := self.recall()):  # 也许只是截图碰巧失败了一次，别为这个丢掉进度
                        eyes = [old["eye"]]
                        self.timed("wait", self.phone.sleep, 1)
                        img = self.settle()
                        self.keep(img)
                        continue
                    self.say(f"  上次的进度用不了（{type(e).__name__}），重新认一遍。")  # 比如是别的版本存的：当作接不上，不能每次一开就崩
                    eyes = []
                    break
            if now is not None:
                self.count_items(now)
                self.say(f"接着上次的进度继续（已走 {self.steps} 步）。")
                return now
            if not any(f.faces or f.loose for f in (Eye().look(self.canvas), *(e.look(self.canvas, learn=False) for e in eyes))):
                raise NoBoard("没看到牌，可能有弹窗盖着。")  # 上次的进度先留着：弹窗关掉以后还能接着玩
            img = self.settle()
            self.keep(img)
        self.recall_bar()
        self.count_items(img)
        img, frame = self.study(img)
        self.keep(img)
        if frame.faces:
            frame = self.timed("vision", self.eye.sort_out, img, frame)
            if self.eye.rail:
                # 空槽只知道位置，先确认一次点按，再允许连点。
                self.recalled = not frame.bar
                if self.paced and not frame.bar and not frame.loose:
                    self.learn_tray(img)
            if self.trace:
                self.trace.event("calibration", rail=self.eye.rail, bar=self.eye.bar, size=self.eye.size,
                                 cut=self.eye.cut, observed=frame.bar, grid=self.eye.grid)
        if len(frame.faces) < 4:
            self.note(img, "-无法识别")
            raise NoBoard("没认出牌。请确认手机停在关卡里、没有弹窗。可以先运行 play.py scan 看识别结果。")
        if self.home and (self.home / "session.pkl").exists():  # 旧的进度接不上，这一局又认出来了：不再用它，但留个底
            (self.home / "session.pkl").replace(self.home / "session-old.pkl")
        if frame.bar:
            self.say(f"槽里已经有 {len(frame.bar)} 张牌，从半局开始玩。")
        opening = sorted(self.eye.cell(f) for f in frame.faces)
        found = self.shelf.match(opening) if self.shelf else None
        if found:
            layout, self.path = found
            layout.reset()
            self.say(f"见过这个布局，已知 {len(layout.spots)} 张牌的位置{'（完整）' if layout.complete else ''}。")
        else:
            layout = Layout(opening)
            if self.shelf and not frame.bar:  # 从半路开始的局不存，免得和真正的开局混在一起
                self.path = self.shelf.folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}.json"
        self.world = World(layout, self.total)
        self.world.bar = names(frame.bar)
        self.world.see(self.eye, frame)
        self.frame = frame
        return img

    def recall(self) -> dict | None:
        """上次停下时存的进度。没有、坏了，或者窗口大小变了，就返回 None。"""
        file = self.home / "session.pkl" if self.home else None
        if not file or not file.exists():
            return None
        try:
            old = pickle.loads(file.read_bytes())
            old["pending"] = [(f, loose) for f, loose in old["pending"]]
            if any(k not in old for k in ("eye", "world", "frame", "moves", "shuffles", "undos", "steps", "path")):
                return None
        except Exception:  # 旧版本或损坏的进度，当作没有
            return None
        return old if old["shape"] == self.shape else None

    def pick_up(self, img: np.ndarray, old: dict) -> np.ndarray | None:
        """接着上次的进度玩，返回接上时的画面；接不上就返回 None。

        旧的牌一半以上还在原处（快打完时，只少了一张也算），多半就是那一局：槽里没变，是有通知之类的东西挡着，等它走开；槽里变了，是停下以后点过牌、用过道具。
        """
        begin, eye = self.phone.clock(), old["eye"]
        for _ in range(8 if eye.bar is None else 0):  # 第一张刚点出去就停了，还不知道槽在哪里：先找到它，不然会以为那张牌撤回去了
            if eye.find_bar(old["frame"], img, self.at):
                break
            self.timed("wait", self.phone.sleep, 0.3)
            img = self.shoot()
        while True:
            if self.next_board(img, old):  # 每看一眼都要问：过关的动画放完，下一关才摆出来
                return None
            now = old["eye"].look(img, learn=False)
            went = self.landed(old["pending"], old["world"].bar, now)
            if went is not None and len(went) < len(old["pending"]) and 0 <= self.phone.clock() - old.get("tapped", -1e9) < STALL:
                self.timed("wait", self.phone.sleep, 1)  # 刚点完就断了，看着像没点上，也许只是画面还没跟上：再等等
                img = self.settle()
                self.keep(img)
                continue
            if self.resume(img, old):
                return self.canvas
            was = [f for f in (*old["frame"].faces, *old["frame"].loose) if not any(near(f, t) for t, _ in old["pending"])]
            if sum(not among(f, now.faces + now.loose) for f in was) > max(1, len(was) // 2):
                return None
            if self.phone.clock() - begin > (15 if names(now.bar) == old["world"].bar else 3):
                return self.canvas if self.resume(img, old, force=True) else None
            self.timed("wait", self.phone.sleep, 1)
            img = self.settle()
            self.keep(img)

    @staticmethod
    def next_board(img: np.ndarray, old: dict) -> bool:
        """停下时只剩刚点的那几张，顶多再剩一张；现在它们都不在了，却有好些不是从它们下面露出来的牌：那一关已经打完了，这是下一关。"""
        if not all(ready for *_, ready in buttons(img).values()):  # 有个按钮暗着，道具用过了：新的一关，三个都是亮的
            return False
        now, taken = old["eye"].look(img, learn=False), [t for t, _ in old["pending"]]
        here, rest = now.faces + now.loose, [f for f in (*old["frame"].faces, *old["frame"].loose) if not any(near(f, t) for t in taken)]
        fresh = [f for f in here if not any(abs(f.x - t.x) < t.w and abs(f.y - t.y) < t.h for t in taken + rest)]
        return len(rest) <= 1 and not any(among(f, here) for f in rest) and len(fresh) >= (8 if now.bar else 5)  # 槽里有牌的话，也可能是移出、复活过，那本来就会多出三张

    def resume(self, img: np.ndarray, old: dict, force: bool = False) -> bool:
        """画面和上次停下时对得上，就从那里接着玩。force：对不上也试着弄清楚多了什么、少了什么。"""
        frame, now = old["frame"], old["eye"].look(img, learn=False)
        if not now.faces and not now.loose:
            return False
        went = self.landed(old["pending"], old["world"].bar, now)  # 停下的那一刻，有的点击可能已经生效了
        # 记着的牌都得还在。可以多出几张：连着点的时候刚露出来、还没来得及记
        if went is not None and all(among(f, now.faces + now.loose + [t for t, _ in went]) for f in (*frame.faces, *frame.loose)):
            self.adopt(old)
            self.accept(img, went)
            return True
        if not force:
            return False
        mine = dict(vars(self))
        for n in range(len(old["pending"]), -1, -1):  # 停下的那一刻点出去的几张：先当都点上了，说不通再当只点上了前几张
            self.adopt({**self.recall(), "eye": old["eye"]})
            went = self.pending[:n]
            for f, loose in went:
                self.tick(f, loose)
            self.pending, item = [], ""
            if names(now.bar) != self.world.bar:
                item = self.item_used(now, [f for f, _ in went])
            elif not (gone := self.gone(now)) or self.balance(gone, now) is None:  # 槽里都对，只是牌堆里有一两张不一样：之前认错了，以看到的为准
                self.adopt({**self.recall(), "eye": old["eye"]})
                self.accept(img, went)
                return True
            if item or (len(now.bar) < 7 and self.balance(self.gone(now), now) is not None):
                self.say(f"  停下以后用过“{item}”，继续。" if item else "  停下以后你自己点过几张牌，继续。")
                self.catch_up(item, now, img)
                return True
        vars(self).update(mine)
        return False

    def adopt(self, old: dict) -> None:
        """换成存下来的进度。"""
        self.eye, self.world, self.frame, self.pending = old["eye"], old["world"], old["frame"], old["pending"]
        if self.total is not None:
            self.world.total = self.total
        self.moves, self.shuffles, self.undos = (o if n is None else n for n, o in zip(self.given, (old["moves"], old["shuffles"], old["undos"])))
        self.steps, self.path, self.revived, self.used = old["steps"], old["path"], old.get("revived", False), old.get("used", [])

    def tick(self, f: Face, loose: bool) -> None:
        """f 点上了：记到局面里。"""
        if loose:
            self.world.take_back(f)
        else:
            self.world.take(*self.eye.cell(f), f.kind)
        self.world.bar = solver.push(self.world.bar, f.kind)
        old, rest = self.frame, lambda faces: [o for o in faces if not among(o, [f])]
        self.frame = Frame(rest(old.faces), old.bar, rest(old.loose))
        self.steps += 1
        if self.trace:
            self.trace.event("accepted", face=f, loose=loose, bar=self.world.bar)

    def save(self) -> None:
        """记下布局和进度。打完了就只记布局：画面可能已经是下一关，不能当成这一关接着玩。"""
        if not self.world or not self.frame:
            return
        if self.won:
            self.dims, lay = [], self.world.layout
            lay.spots = [s for s in lay.spots if s.gone]  # 没拿走的是下一关的牌
        if self.shelf and self.path and self.world.taken:
            if not self.world.layout.complete:
                for d in sorted(self.dims, key=lambda d: d.depth):
                    self.world.layout.add_dim(d.col, d.row)
                self.dims = []
            self.shelf.save(self.world.layout, self.path)
        if self.home:
            if self.won:
                (self.home / "session.pkl").unlink(missing_ok=True)
            else:
                self.timed("store", self.store)
            self.slots.save()
            if self.eye.bar:
                b = self.eye.bar
                (self.home / "screen.json").write_text(json.dumps({"shape": self.shape, "bar": [b.x, b.y, b.w, b.h]}))

    def store(self) -> None:
        """记下进度，每一步都记。先写到旁边再换过去：中途被强行关掉，也不会剩下半个文件。"""
        if self.home and self.world and self.frame:
            state = dict(shape=self.shape, eye=self.eye, world=self.world, frame=self.frame, pending=self.pending)
            state |= dict(moves=self.moves, shuffles=self.shuffles, undos=self.undos, steps=self.steps, path=self.path, revived=self.revived, used=self.used, tapped=self.tapped)
            state |= dict(scene=small(self.canvas), when=time.time())
            (self.home / "session.tmp").write_bytes(pickle.dumps(state))
            (self.home / "session.tmp").replace(self.home / "session.pkl")

    def recall_bar(self) -> None:
        """槽的位置只跟窗口大小有关，以前学到过就直接用。点第一张的时候会核对一下。"""
        file = self.home / "screen.json" if self.home else None
        if file and file.exists():
            try:
                d = json.loads(file.read_text())
                if tuple(d["shape"]) == self.shape:
                    self.eye.bar, self.recalled = Face(*d["bar"]), True
            except (ValueError, KeyError, TypeError):  # 坏了就当没有，点第一张的时候会重新找到
                pass

    def count_items(self, img: np.ndarray) -> bool:
        """看按钮是亮是暗，数一数道具还剩几次。返回和记着的是不是不一样。"""
        spots, was = buttons(img), (self.moves, self.shuffles, self.undos)
        if spots:
            on = {n: spots[n][2] and n not in self.denied for n in spots}
            now = int(on["移出"]) + (not self.revived and "复活" not in self.denied), int(on["洗牌"]), int(on["撤回"])
            self.moves, self.shuffles, self.undos = (n if own is None else o for n, own, o in zip(now, self.given, was))
        return was != (self.moves, self.shuffles, self.undos)

    def deny(self, name: str) -> None:
        """这个道具这一局拿不到，当作没有。"""
        self.denied.add(name)
        moves, shuffles, undos = self.given  # 用户说明了次数的，按钮不算数，直接减掉
        self.moves -= moves is not None and name in ("移出", "复活") and self.moves > 0
        self.shuffles -= shuffles is not None and name == "洗牌" and self.shuffles > 0
        self.undos -= undos is not None and name == "撤回" and self.undos > 0

    def brim(self) -> bool:
        """槽可能已经满了。没到这一步就不可能输，不管弹窗上写着什么。"""
        return self.world is not None and len(self.world.bar) + len(self.pending) + 3 * len(self.clearing) >= 6

    # ---------------------------------------------------------------- 想

    def ask(self, sit: solver.Situation, seconds: float, review=None) -> solver.Answer:
        """请求解器想。它万一出错了，就换个种子再试：先不带上一步的推断，再不行就只告诉它眼前的牌。"""
        why, plain = None, dict(mind=[], past=[], fog=[], last=-1, last_kind=-1, held=-1)
        for go in range(3):
            try:
                answer = solver.decide(sit, seconds, self.rollouts, self.threads, seed=self.steps + 1 + 1000 * go, session=self.session)
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as e:
                if self.log:
                    (self.log / f"求解器出错{self.steps:03d}-{go}.pkl").write_bytes(pickle.dumps((sit, str(e))))
                why, sit = e, replace(sit, **(plain if go else dict(mind=[])))
                continue
            if review and not go:
                review.start(sit, answer)
            return answer
        raise Blocked(f"求解器出错了（{str(why)[:200]}）")

    def think(self, img: np.ndarray):
        """返回 (求解结果, 可点的牌, 局面)。"""
        if (many := len(self.eye.album.kinds)) > 24 and not self.warned:
            self.warned = True
            self.say(f"  认出了 {many} 种图案，明显偏多，识别可能有问题。先接着玩，回头请把 out/runs 里最新的记录发给我看。")
        if many > 36:
            raise Stop(f"认出了 {many} 种图案，识别肯定有问题。请把 out/runs 里最新的记录发给我看。")
        frame = self.frame
        hints = [(s.x, s.y) for s in self.world.layout.spots if not s.gone]
        self.dims, piles = self.timed("hidden", self.eye.below, img, frame, hints)
        sit, faces = self.world.situation(self.eye, frame, self.dims, piles, self.moves, self.shuffles, self.undos)
        three = self.crowding()
        busy = len(self.world.bar) + 3 * len(three) >= 6  # 反正要等凑齐的三张消失，不如多想一会儿
        self.check_for = "triple" if busy and three else str(len(sit.bar)) if len(sit.bar)>=5 else "other"
        review = None
        if (busy and self.paced and self.session and self.review_mode != "off"
                and not self.settled and not self.recalled and not self.strange and self.eye.bar
                and not self.phone.gentle and (three or len(sit.bar) == 6)):
            until = (self.clearing[-1][1] + self.early(self.clear_times, 1.10) if three else
                     self.tapped + self.early(self.slots.fly[-32:], .63))
            # 离线对照可固定前台预算，让后台照常工作而不改变原路线。
            threads, trials = (6, 10_000_000) if self.review_mode == "observe" else (self.threads, self.rollouts)
            review = Review(self.steps + 1, threads, trials, until-self.phone.clock())
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.ask, sit, self.seconds * (3 if busy and three else 1), review)
            # 槽里牌多，或者好久没有仔细核对过了：一边想，一边看动画放完没有
            # 第五格以后如果仍有一个绝对空位，且没有三消在途，可以先走一张。
            # 后续只能是原先已成对的第三张，仍须通过 burst / press 的逐张检查。第六格必须核账。
            fifth = (self.paced and len(self.world.bar) == 5 and self.eye.bar and not self.recalled
                     and not self.clearing and not self.settled and not self.phone.gentle and
                     not self.slow("接着点") and self.hurried < HURRY and not self.strange)
            self.guard_next = bool(fifth)
            careful = (len(self.world.bar) >= 5 and not fifth) or self.hurried >= HURRY
            try:
                new = self.confirm(brief=not careful) if busy or careful else None
            finally:
                check, record = review.stop() if review else (None, None)
            answer = job.result()
        if record:
            selected = choose(sit, answer, check) if (check is not None and new is None
                                                      and self.review_mode == "live") else answer
            if self.trace:
                self.trace.event("review", **record, original=answer.line[0],
                                 proposed=check.line[0] if check and check.line else None,
                                 mode=self.review_mode, changed=selected is not answer, discarded=new is not None)
            answer = selected
        if new is not None:  # 和预想的不一样，要按新的画面重新想
            if self.trace:
                self.trace.event("discarded")
            return self.think(new)
        if self.used and getattr(self.on_stuck,"evaluate",None):
            from lifeline import protect
            original=answer.line
            answer,proof=protect(sit,answer)
            if proof and self.trace:
                self.trace.event("lifeline", original=original, path=proof)
        self.world.mind = tuple(answer.mind)
        return answer, faces, sit

    def line(self, answer: solver.Answer, faces: list[Face], sit: solver.Situation) -> list[tuple[Face, bool]]:
        """接下来可以连着点的几张：(牌, 是不是移出的牌)。后面的现在可能还压着，点之前会看它亮了没有。"""
        out, loose, g = [], self.frame.loose, self.eye.grid
        for i in answer.line:
            if i < 0:  # 移出的牌只记了图案；同图案的有好几张时，先点没压着别的牌的
                same_kind = [f for f in loose if f.kind == -1 - i and not any(f is o for o, _ in out)]
                f = min(same_kind, key=lambda f: any(f is o for o in faces), default=None)
            elif i < len(faces):
                f = faces[i]
            elif (t := sit.tiles[i]).x < 1000:
                f = Face(*g.pixel(t.x, t.y), g.face_w, g.face_h, t.kind)
            else:  # 压在别的移出的牌下面，露出来才知道准确位置
                f = None
            if f is None or any(f is o for o, _ in out):
                break
            out.append((f, any(f is o for o in loose)))
        return out

    # ---------------------------------------------------------------- 点

    @staticmethod
    def missing(before: Frame, clicked: list[Face], now: Frame) -> list[Face]:
        """本来看得见、又没有点过的牌，现在哪些不见了。"""
        here = (*now.faces, *now.loose, *clicked)
        return [f for f in (*before.faces, *before.loose) if not any(near(f, o) for o in here)]

    @staticmethod
    def landed(clicked: list, bar: list[int], now: Frame, peak: dict[int, int] | None = None) -> list | None:
        """槽里原来是 bar，点了 clicked 这几张：其中哪些真的进了槽。和画面对不上就返回 None。

        原位置还有这张牌，多半是没点上；但下面也可能正好是一张同图案的，所以还要和槽里对得上。
        三张一样的正好凑齐、消掉了，槽里就和没点一样：得看这种图案在槽里出现过没有。
        peak：点了以后，每种图案在槽里最多见过几张；没有一直看着的就不写。
        """
        here, stay, best = now.faces + now.loose, [], (9, None)
        on = lambda o, f: abs(o.x - f.x) < 0.9 * o.w and abs(o.y - f.y) < 0.9 * o.h
        for i, (f, _) in enumerate(clicked):  # 抢点的牌原来压在先点的下面：上面那张还在，它就还看不见，也不可能点中
            if any(near(f, o) and f.kind == o.kind for o in here) or any(on(clicked[j][0], f) for j in stay):
                stay.append(i)
        for n in range(len(stay), -1, -1):
            for lost in combinations(stay, n):
                then, most = bar, Counter()
                went = [i for i in range(len(clicked)) if i not in lost]
                for i in went:
                    k = clicked[i][0].kind
                    most[k] = max(most[k], then.count(k) + 1)
                    then = solver.push(then, k)
                if then != names(now.bar):
                    continue
                odd = 2 * any(j < i and on(clicked[j][0], clicked[i][0]) for j in lost for i in went)  # 上面那张还在，下面的却点中了
                for k, top in (peak or {}).items():
                    old = bar.count(k)
                    odd += top > max(most[k], old)  # 槽里见过的，比这样算出来的还多
                    odd += most[k] > old >= top and any(clicked[i][0].kind == k for i in went if i in stay)  # 说是进了槽，槽里却一直没见过
                if odd < best[0]:
                    best = odd, [clicked[i] for i in went]
                if not odd:
                    return best[1]
        return best[1]

    def strays(self, now: Frame) -> bool:
        """有没有来历不明的牌：原来看不见，也不在刚点掉的牌下面。多半是镜像卡住了，牌还停在半空。"""
        g, seen = self.eye.grid, (*self.frame.faces, *self.frame.loose)
        for f in (*now.faces, *now.loose):
            if any(near(f, o, 0.06) for o in seen) or any(near(f, t, 0.1) for t in self.taken):
                continue
            x, y = g.pixel(*self.eye.cell(f))
            if abs(f.x - x) + abs(f.y - y) > 0.4 * g.unit or not any(overlap(self.eye.cell(f), self.eye.cell(t)) for t in self.taken):
                return True
        return False

    def lacking(self, bar: list[int], now: Frame) -> bool:
        """照预想槽里该是 bar，现在的对不上。点掉的牌要么在槽里，要么三张一样的一起消掉，要么其实还在原处；都不是，就是还在飞，或者画面卡在了半路。最多容许有一张变了图案。"""
        back = Counter(f.kind for f in self.taken if among(f, (*now.faces, *now.loose)))  # 也可能是下面正好露出一张同样的，所以每种张数都试
        want, got = Counter(bar), Counter(names(now.bar))
        off = [{(want[k] - got[k] - n + 1) % 3 - 1 for n in range(back[k] + 1)} for k in want | got]  # 每种图案各少了几张：0 = 对得上，1 = 少一张，-1 = 多一张
        odd = [o for o in off if 0 not in o]
        turned = any(1 in a and -1 in b and all(o is a or o is b for o in odd) for a in off for b in off if a is not b)  # 一种少一张、另一种多一张
        return bool(odd) and not turned

    def proof(self, clicked: list, went: list, got: list[int]) -> bool:
        """clicked 里只有 went 这几张点中了：别的真的是没点上，不是镜像卡住了。

        点它过了 0.7 秒，画面还变过，它却还在原处；或者几乎同时点的另一张，都已经落进槽里了。
        """
        on = [any(f is w for w, _ in went) for f, _ in clicked]
        lost = max(t for ok, t in zip(on, self.hits) if not ok)
        down = [t for ok, t, (f, _) in zip(on, self.hits, clicked) if ok and got.count(f.kind) > self.world.bar.count(f.kind)]
        return self.beat - lost > 0.7 or (bool(down) and lost - max(down) < 0.4)

    @staticmethod
    def inside(f: Face) -> tuple[slice, slice]:
        """牌面中间那一块，不受旁边的牌影响。"""
        return np.s_[int(f.y + 0.15 * f.h) : int(f.y + 0.85 * f.h), int(f.x + 0.15 * f.w) : int(f.x + 0.85 * f.w)]

    def left(self, last: np.ndarray, img: np.ndarray) -> bool:
        """刚点的几张都离开了：连着两眼没有东西在动，而且四个角都和点之前不一样了。只变了一边的话，是别的牌正好飞过、挡住了一点。"""
        for (f, _), look in zip(self.pending, self.looks):
            if not self.still(last, img, np.s_[int(f.y) : int(f.y + f.h), int(f.x) : int(f.x + f.w)], 0.03):
                return False
            gap = cv2.inRange(cv2.absdiff(img[self.inside(f)], look), (0, 0, 0), (30, 30, 30)) == 0
            h, w = gap.shape[0] // 2, gap.shape[1] // 2
            if min(q.mean() for q in (gap[:h, :w], gap[:h, w:], gap[h:, :w], gap[h:, w:])) < 0.1:
                return False
        return True

    def box(self, x: float, y: float, out: float) -> tuple[slice, slice]:
        """左上角在 (x, y) 的一张牌，往外再扩 out 张牌那么宽。"""
        g, bar = self.eye.grid, self.eye.bar
        side = TILE * g.unit
        x, y, bottom = x - g.margin - out * side, y - g.margin - out * side, bar.y - 0.25 * bar.h if bar else 1e9
        return np.s_[max(0, int(y)) : int(min(bottom, y + (1.12 + 2 * out) * side)), max(0, int(x)) : int(x + (1 + 2 * out) * side)]

    def scars(self, f: Face, loose: bool) -> list[tuple[Face, tuple, bool]]:
        """点掉这张牌以后，画面上会变的地方：(这张牌, 哪一块, 是不是看清了它才能接着想)。

        会变的只有它自己这一块，再加上因此变亮的暗牌。周围一圈也记着，但不用急：万一有没认出来的暗牌，停稳了再贴上。移出的牌只会露出正下方的一张。
        """
        if loose:
            return [(f, self.box(f.x, f.y, 0.04), True)]
        cell, wide = self.eye.cell(f), self.box(f.x, f.y, 1)
        if any(overlap(cell, (c - 2, r - 2)) for c, r in self.eye.fog):  # 旁边有暗牌没认出来：不知道会亮哪一块
            return [(f, wide, True)]
        lit = {self.eye.cell(o) for o in self.frame.faces} - {self.eye.cell(t) for t in self.taken}
        need = [self.box(*self.eye.grid.pixel(d.col, d.row), 0.04) for d in self.opened(lit, [cell])]
        return [(f, self.box(f.x, f.y, 0.15), True), *((f, b, True) for b in need), (f, wide, False)]

    def opened(self, lit: set, taken: list) -> list:
        """taken 这些位置的牌拿走以后，哪些暗牌上面什么都不剩了。lit：还亮着的牌都在哪里。"""
        out = []
        for d in self.dims:
            at = d.col, d.row
            above = [c for c in lit if c != at] + [(o.col, o.row) for o in self.dims if o.depth < d.depth]
            if at not in lit and any(overlap(at, c) for c in taken) and not any(overlap(at, c) for c in above):
                out.append(d)
        return out

    def uncovered(self) -> Frame | None:
        """canvas 上，刚点掉的牌原来的地方都已经是新画面、而且看清了，就返回上面的牌。看清了就能接着想，不用等飞着的牌。"""
        if any(need for *_, need in self.dirty):
            return None
        now, cell = self.timed("vision", self.eye.look, self.canvas, learn=False), self.eye.cell
        lit = {cell(f) for f in now.faces}
        if self.opened(lit, [cell(f) for f in self.taken]):  # 应该已经亮了的还没亮，就是画面还没变完；有认不出的也一样
            return None
        old, self.strange = self.strange, [f for f in now.faces + now.loose if f.kind < 0 or not f.sure]
        if self.strange:  # 没见过的图案：重新贴过一遍还在那里、还是干干净净的一整张，就学下来
            if not all(f.sure for f in self.strange) or len(old) != len(self.strange) or not all(f.whole and any(near(f, o, 0.06) for o in old) for f in self.strange):
                return None
            now, self.strange = self.timed("vision", self.eye.look, self.canvas), []
        return now if lit or now.loose else None

    def crowding(self) -> list[int]:
        """凑齐了三张、可能还占着格子的图案。"""
        now, hold = self.phone.clock(), self.slots.hold
        return [k for k, since in self.clearing if hold is None or now - since < hold]

    def room(self, f: Face, more: int = 0) -> bool:
        """现在再点 more 张，然后点 f，槽都不会满：凑齐了还没消失的也算占着地方。f 正好是第三张的话，多占一格也没关系。"""
        third, three = self.world.bar.count(f.kind) == 2, self.crowding()  # 另外两张已经在槽里，前面几张哪一下没点上都不影响
        return f.kind not in three and len(self.world.bar) + 3 * len(three) + more < 6 + third

    def matching_finish(self, group: list) -> bool:
        """仅合并同图案的末两张或末三张，不替求解器选牌或调序。

        原槽加上整组刚好七张。少中任何一下，最多到六格。全中时无论先后，
        第七张都恰好凑成三张。先排除在途三消、未确认牌面、重复目标和道具牌。
        """
        if (not self.paced or self.clearing or self.recalled or self.phone.gentle
                or not (self.settled or self.guard_next) or self.strange
                or len(group) not in (2, 3) or len(self.world.bar) + len(group) != 7):
            return False
        kind = group[0][0].kind
        if kind < 0 or self.world.bar.count(kind) + len(group) != 3:
            return False
        if not all(not loose and f.sure and f.kind == kind and self.lit(f) for f, loose in group):
            return False
        return all(not near(a, b) for (a, _), (b, _) in combinations(group, 2))

    def burst(self, line: list, final: bool) -> int:
        """line 开头的几张可以一口气点完：不管哪一下没点上、凑齐的来不来得及消失，槽都不会满。"""
        bar, n = self.world.bar, 1
        while n < len(line) - final and self.eye.bar and not self.recalled and not self.slow("一口气"):
            f = line[n][0]
            if not self.room(f, n):
                if self.matching_finish(line[: n + 1]):
                    n += 1
                break
            if bar.count(f.kind) + sum(o.kind == f.kind for o, _ in line[: n + 1]) > 3:
                break
            if self.slow("抢点") and not self.lit(f):  # 还压在前几张下面
                break
            n += 1
        return n

    def lit(self, f: Face) -> bool:
        """上次核对时，f 就已经亮着了。"""
        return among(f, self.frame.faces + self.frame.loose)

    def slow(self, way: str) -> bool:
        """这种快的点法最近老是漏，先歇一阵。偶尔漏一下不算：补一下只多花一两秒，改成一张一张看着点，整局要多花一两分钟。"""
        return self.steps < self.naps.get(way, (0, 0))[0]

    def tally(self, way: str, lost: bool) -> None:
        """记下这一串漏没漏。漏得多了，先改成点得慢一点、久一点；还是漏，才不用快的点法。"""
        if not self.phone.gentle and way != "抢点":  # 抢点漏了，多半是那张牌还不能点
            self.brisk.append(lost)
            self.phone.gentle = sum(self.brisk) >= 3
        elif way:
            self.pace[way].append(lost)
            if sum(self.pace[way]) >= 4:
                nap = self.naps.get(way, (0, 40))[1]
                self.naps[way] = self.steps + nap, 2 * nap
                self.pace[way].clear()

    def press(self, group: list, img: np.ndarray) -> list:
        """一口气点完这几张，img 是刚看到的画面。从第二张起，点之前瞄一眼，和想的不一样就先不点；第一张要是想了很久，也先瞄一眼。返回真的点了的几张。"""
        self.pending, self.looks, self.hits, bar = [], [], [], self.world.bar
        self.fading = {k for k, _ in self.clearing}
        for f, loose in group:
            if self.pending and self.paced and not self.phone.gentle:
                # 截图变快也不压缩到手机来不及接收两击。只在刚漏过时加大间隔。
                gap = self.tail_gap if self.steps < self.tail_until else .028
                extra = gap - (self.phone.clock() - self.tapped) - self.frame_delay
                if extra > 0:
                    self.timed("wait", self.phone.sleep, min(.045, extra))
            if self.guard_next or self.pending or self.phone.clock() - self.at > 0.25:
                img = self.shoot()
                if self.guard_next:
                    self.guard_next = False
                    if (not self.lit(f) or not self.room(f) or self.covered_up(img)
                            or not self.still(self.canvas, img, self.inside(f), .05)):
                        break
                if not self.still(self.canvas, img, self.inside(f), 0.05) if self.lit(f) else self.covered_up(img):
                    if self.pending or self.balked < 2 or not among(f, (now := self.timed("vision", self.eye.look, img, learn=False)).faces + now.loose):  # 老是不一样，可牌还是那张牌：上面有东西在动，点就是了
                        break
            had, bar = bar, solver.push(bar, f.kind)
            if f.kind not in bar:
                self.last_landing = None
                self.clearing.append((f.kind, self.phone.clock()))
            if not loose and not self.lit(f):  # 抢点的：本来是暗的，点掉以后那里就没有它了
                self.dims = [d for d in self.dims if (d.col, d.row) != self.eye.cell(f)]
            self.taken.append(f)
            self.dirty += self.scars(f, loose)
            self.pending.append((f, loose))
            self.looks.append(np.array(img[self.inside(f)]))
            self.mark("点")
            self.slots.click(self.phone.clock(), f.kind, had)
            if self.tape:
                self.tape.tell(self.phone.clock(), click=[round(v, 1) for v in f.center], kind=f.kind, had=had)
            self.timed("store", self.store)  # 先记下再点：万一这时被强行关掉，下次也知道有哪几张可能已经点了
            if self.trace:
                self.trace.event("attempt", face=f, center=f.center, loose=loose, before=had, expected=bar)
            self.timed("tap", self.phone.click, *f.center)
            self.tapped = self.phone.clock()
            if self.trace:
                self.trace.event("sent", face=f, center=f.center)
            self.hits.append(self.tapped)
        return self.pending

    @staticmethod
    def early(samples, fallback):
        """用本关最近观测中偏快的一侧安排取图，不用它判定点击结果。"""
        return sorted(samples)[len(samples) // 5] if len(samples) >= 6 else fallback

    def next_level(self, img):
        """第一关最后一次消除后，用关卡指示和新牌面交叉核对。此处不学习新关图案。"""
        from guide import stage
        if stage(img)!=(2,2) or not buttons(img):
            return False
        frame=self.timed("vision",self.eye.look,img,learn=False)
        if frame.bar or frame.loose or len(frame.faces)<12:
            return False
        prior={(s.x,s.y) for s in self.world.layout.spots}
        fresh={self.eye.cell(f) for f in frame.faces}
        return sum(not any(overlap(c,old) for old in prior) for c in fresh)>=5

    def watch(self, clicked: list, after: Face | None = None, quick: bool = False, *, final=False) -> tuple[str, np.ndarray, list]:
        """点击后盯着画面，直到能下结论。返回 (结论, 画面, 真的点中了的几张)。

        quick：不用等动画放完。刚点的已经离开、接下来要点的 after 亮着，或者刚露出来的地方看清了，就可以了。
        """
        bar, begin, last, old, empty, verdict = self.world.bar, self.phone.clock(), None, None, False, "没有反应"
        want, quick = bar, quick and self.eye.bar is not None and not self.recalled
        for f, _ in clicked:
            want = solver.push(want, f.kind)
        switching=False
        if final and not want and self.paced and self.canvas is not None:
            from guide import stage
            switching=stage(self.canvas)==(1,2)
        seen_next=None
        there = lambda t, faces: any(near(f, t, 0.06) and f.kind in (-1, t.kind) for f in faces)  # 认不清的也算：可能只是画面糊了一下
        seen: dict[int, Counter] = {f.kind: Counter() for f, _ in clicked if f.kind not in self.fading}  # 每种图案在槽里同时有几张，各看到过几眼
        patience, enough = PATIENCE, STALL if len(bar) + len(clicked) < 6 else FROZEN  # enough：没有把握的话，等多久才敢当成没点上
        paced = self.paced and quick and not self.phone.gentle
        # 预计最新一张牌开始离开之前，至少预留一帧与 50 毫秒余量。
        # 给等待时间设上限。镜像忽然加快时也能在下一次观测纠正。
        first = max(.004, min(.15, self.early(self.response_times, .126) - self.frame_delay - .05))
        changed, sampled = None, False
        while (waited := self.phone.clock() - begin) < patience:
            delay = .01 if quick and waited < 2 else max(.1, .3 - waited)
            if paced and waited < 1:
                delay = max(.004, first - waited) if last is None else .004
            self.timed("wait", self.phone.sleep, delay)
            img, waited = self.shoot(), self.phone.clock() - begin
            self.soothe(waited)
            if switching and waited>=.35:
                if self.next_level(img):
                    if seen_next is not None and waited-seen_next>=.08:
                        return "换关", img, clicked
                    if seen_next is None:
                        seen_next=waited
                    continue
                seen_next=None
            if not self.live():  # 和上一眼一模一样，又没有看到牌飞完：和预想的全都对得上，才是真的停稳了
                self.slots.again(self.at)
                if self.eye.rail and want != bar and waited >= .36:
                    # 静止的镜像有时直接从点前跳到落槽后，没拍到飞行动画。
                    # 只在目标全部离开、其余牌齐全、槽的图案和顺序完全吻合时接受。
                    check = self.glance(img)
                    present = check.faces + check.loose
                    if (names(check.bar)==want and present and not any(there(t,present) for t,_ in clicked)
                            and not self.missing(self.frame,self.taken,check) and not self.strays(check)):
                        return "点中", img, clicked
                if last is not None and want != bar and names(last.bar) == want and empty and not self.missing(self.frame, self.taken, last) and not self.strays(last):
                    return "点中", img, clicked
                continue
            if self.recalled and empty and waited > STALL - 2 and last is not None and names(last.bar) == bar:  # 牌走了，却一直没有落在记着的地方：槽换了位置，重新找。别太急：也可能只是画面卡住了
                self.eye.bar, self.recalled = None, False
            if self.eye.bar is None:
                self.timed("vision", self.eye.find_bar, self.frame, img, self.at)
            now = self.glance(img)
            here, got, gap = now.faces + now.loose, names(now.bar), self.missing(self.frame, self.taken, now)
            for k in seen if self.eye.bar else ():
                seen[k][got.count(k)] += 1
            before, empty = empty, bool(here) and not any(there(t, here) for t, _ in clicked)
            gone = before and empty and self.left(old, img)
            if paced and changed is None and empty:
                changed = waited
            if paced and gone and not sampled and changed is not None and changed < .55:
                self.response_times.append(changed)
                sampled = True
            for p in [p for p in self.dirty if gone or not any(p[0] is t for t, _ in clicked)]:
                if old is not None and self.still(old, img, p[1], 0.01):
                    self.canvas[p[1]] = img[p[1]]
                    self.dirty = [q for q in self.dirty if q is not p]
                    self.pasted.append(p)
            if quick and gone:
                if after and among(after, here) and len(gap) <= 4 * len(clicked):  # 飞着的一张牌最多挡住 4 张，再多就是弹窗
                    # 凑齐的三张消失之前还占着地方：会挤到 7 张，或者要点同图案的第四张，就等槽里停下来
                    three = self.crowding()
                    if not three or (after.kind not in three and len(want) + 3 * len(three) < 6 + (want.count(after.kind) == 2)):
                        return "离开", img, clicked
                # 贴上来的可能是通知或弹窗，把旁边的牌盖住了；after 也可能只是被飞着的牌挡住。都再等等
                elif (clear := self.uncovered()) and not self.missing(self.frame, self.taken, clear) and not (after and among(after, clear.faces + clear.loose)):
                    self.pasted = []
                    return "看清", self.canvas, clicked
                elif not any(need for *_, need in self.dirty):  # 贴上了却没看清，可能是动画卡了一下，等会儿重新贴
                    self.dirty, self.pasted = self.dirty + self.pasted, []
            still, last, old = last is not None and same(last, now) and (self.calm(old, img) or waited > 1.5), now, img
            if not still:
                continue
            if gap:
                verdict, patience = "被挡住", PATIENCE  # 弹窗、通知之类，等它消失
                continue
            peak = {k: max(n for n, times in c.items() if times > 1 or n != 1) for k, c in seen.items() if c.total() >= 5}  # 只有一眼看到一张，可能是认错了
            went = self.landed(clicked, bar, now, peak)
            if went is not None and len(went) == len(clicked):
                if self.strays(now) and waited < STALL:
                    continue
                return "点中", img, went
            # 别的几张都已经停在槽里了，没动静的那张就是漏了。镜像要是卡住了，点击其实已经生效，再点就点到下面的牌了，所以没有把握就多等一会儿
            if went is not None and waited > (1.2 if went else 1.8):
                if waited > enough or self.proof(clicked, went, got):
                    return ("漏点" if went else "没点中"), img, went
                patience = max(patience, enough + 2)
            if got != bar and waited > 3 and resting(got) and (waited > STALL or not self.strays(now)) and not self.lacking(want, now) and len(want) - 1 <= len(got) <= len(bar) + len(clicked):  # 牌进了槽，但和预想的不同，例如会变色的牌
                return "有出入", img, [c for c in clicked if not there(c[0], here)] or clicked
        return verdict, img, []

    def soothe(self, waited: float) -> None:
        """等了好几秒，画面还没跟上：说一声，免得用户以为死机了，去碰鼠标。卡一次只说一遍。"""
        if waited > 5 and self.at - self.soothed > 20:
            self.soothed = self.at
            self.say("  画面没跟上，再等等看。先别动鼠标。")

    def accept(self, img: np.ndarray, went: list, verdict: str = "点中", after: Face | None = None) -> None:
        """went 这几张点中了：更新局面。“离开”时画面还在动，只记下确定的；“看清”时槽里还在动，先当它和预想的一样。"""
        targets = [f for f, _ in went]
        for f, loose in went:
            self.tick(f, loose)
        self.pending = []  # 已经记上了：这时候被打断，续玩时不能再记一遍
        if verdict == "离开":
            now = self.frame
            if not among(after, now.faces + now.loose):
                now.faces.append(after)
        elif verdict == "看清":  # 画面刚变完，颜色可能还差一点，先不拿它更新图案
            now = self.timed("vision", self.eye.look, img, learn=False)
        else:
            img, now = self.study(img)
        self.settled, self.hurried = False, self.hurried + 1
        if verdict not in ("离开", "看清"):
            self.agree(img, now)
        if verdict != "离开":
            self.world.see(self.eye, now)
        lit = {self.eye.cell(f) for f in (*targets, *now.faces)}
        self.dims = [d for d in self.dims if (d.col, d.row) not in lit]
        self.frame, self.pending = now, []
        self.recalled = self.recalled and not went
        if self.estimate_at is not None and hasattr(self.say, "show"):
            action = "核对卡槽" if self.crowding() or len(self.world.bar) == 6 else "选牌中"
            self.say.show(steps=self.steps, left=max(1, self.estimate_at - self.steps),
                          bar=len(self.world.bar), action=action)
        self.timed("store", self.store)

    def agree(self, img: np.ndarray, now: Frame) -> None:
        """动画放完了：槽里以看到的为准。"""
        if (got := names(now.bar)) != self.world.bar:
            self.say(f"  槽里和预想的不一样：预想 {self.world.bar}，看到 {got}，按看到的继续。")
            if sorted(got) == sorted(self.world.bar):  # 只是排得不一样：后来的牌落下时，凑齐的三张还占着地方
                self.slots.distrust()
        self.world.bar, self.settled, self.hurried, self.clearing = got, True, 0, []
        self.last_landing = None
        self.slots.judge()
        self.keep(img)

    def tray_box(self, width: int, start: int):
        top, pitch = self.eye.rail
        return np.s_[round(top+.28*pitch):round(top+.98*pitch),
                     round(width/2+(start-3.36)*pitch):round(width/2+3.36*pitch)]

    def learn_tray(self, img: np.ndarray) -> None:
        """只从开局已停稳、七格全空的木槽学习底色，局间不继承。"""
        self.empty_tray = None
        wood = img[self.tray_box(img.shape[1], 0)]
        if not wood.size:
            return
        mean, dev = cv2.meanStdDev(wood)
        r, g, b = mean.ravel()
        if (dev.max() < 4 and 74 < r < 216 and 36 < g < 156 and b < 101
                and r-g > 22 and g-b > 18):
            self.empty_tray = (img.shape, self.eye.rail, tuple(map(round, mean.ravel())))

    def aligned(self, row: list[Face], width: int) -> bool:
        """每张牌都能辨认，且从第一格起连续对齐。"""
        top, pitch = self.eye.rail
        for i, f in enumerate(row):
            x, y = f.center
            if (not f.sure or f.kind < 0 or abs(x-width/2-(i-3)*pitch) > .10*pitch
                    or abs(y-top-.63*pitch) > .10*pitch):
                return False
        return True

    def released(self, last: Frame, old: np.ndarray, now: Frame, img: np.ndarray) -> bool:
        """已目击整组三张落槽。再确认两帧牌堆静止，剩余牌归位且空格露出木底。"""
        if (not self.empty_tray or self.empty_tray[:2] != (img.shape, self.eye.rail)
                or len(self.clearing) != 1 or self.strange or self.slots.hold is not None
                or last.loose or now.loose or not self.live()):
            return False
        bar, kind = self.world.bar, self.clearing[0][0]
        if (self.last_landing != (*self.clearing[0], bar)
                or len(bar) not in (3, 4) or kind in bar or names(now.bar) != bar
                or not self.aligned(now.bar, img.shape[1])):
            return False
        top = self.eye.rail[0]
        if (any(f.kind < 0 or not f.sure for f in (*last.faces, *now.faces))
                or not same(last, now, bar=False)
                or not self.still(old, img, np.s_[self.field(img).start:int(top)])):
            return False
        wood = img[self.tray_box(img.shape[1], len(bar))]
        color = self.empty_tray[2]
        matches = cv2.inRange(wood, tuple(c-17 for c in color), tuple(c+17 for c in color))
        return cv2.countNonZero(matches) >= .999 * matches.size

    def confirm(self, brief: bool = False) -> np.ndarray | None:
        """等动画放完，核对一下。都和预想的一样就返回 None；不一样就按看到的改正，返回新画面。

        brief：只是在等凑齐的三张让出格子，让出来了就行，不用等到全停稳。
        """
        begin, last, old = self.phone.clock(), None, None
        paced = self.paced and self.eye.bar is not None and not self.recalled and not self.phone.gentle
        if paced and self.clearing and not self.settled and self.crowding():
            # 利用本局已量到的飞行、消除时间安排下一眼。只减少过早轮询，
            # 从不按时钟宣告槽已腾空。持续核对图案、槽序、牌面静止和遮挡。
            fly, fade = self.slots.fly[-32:], self.slots.fade[-32:]
            until = min(.79, self.early(fly, .4) + self.early(fade, .17) - .04)
            # 三消时图案可能先被特效遮掉。用之前真正核对成功的时间来安排下一眼，
            # 提早至少两三帧醒来。只使用本关干净的样本，且绝不直接按时间放行。
            until = min(.97, self.early(self.clear_times, until + .16) - .16)
            delay = min(.54, self.clearing[-1][1] + until - begin)
            if brief and self.slots.hold is not None:
                delay = min(delay, self.clearing[-1][1] + self.slots.hold - begin)
            if (brief and self.empty_tray and len(self.clearing) == 1
                    and self.last_landing != (*self.clearing[0], self.world.bar)):
                # 落槽和消失常隔着几帧特效。原本要睡过去的时间里，争取看到一次真实落槽。
                sample = self.clearing[0][1] + self.early(fly, .72) + .02 - begin
                if .02 < sample < delay - max(.12, 2*self.frame_delay):
                    self.timed("wait", self.phone.sleep, sample)
                    self.glance(self.shoot())
            # 三张已落槽且本关有稳定样本时，把轮询集中在消失前。留足取两三帧的余量。
            if (brief and len(self.clearing)==1 and len(self.clear_times)>=6 and not self.slots.hold
                    and self.last_landing == (*self.clearing[0], self.world.bar)):
                recent = self.early(self.clear_times, 0)
                early = min(recent, min(list(self.clear_times)[-5:])+.035)
                lead = max(.09, 2.5*self.frame_delay+.02)
                delay = max(delay, min(.72, self.clearing[0][1] + early - lead - begin))
            remaining = begin + delay - self.phone.clock()
            if remaining > 0:
                self.timed("wait", self.phone.sleep, remaining)
        while not self.settled and not (brief and not self.crowding()):
            img, waited = self.shoot(), self.phone.clock() - begin
            self.soothe(waited)
            now = self.glance(img)
            # 飞着的牌会盖住槽里的牌，所以要连续两眼一样。万一画面上有个东西一直在动，也不能一直等下去
            release = paced and brief and last is not None and self.released(last, old, now, img)
            still, last, old = last is not None and same(last, now) and (self.calm(old, img) or waited > 1.5), now, img
            if (still or release) and same(self.frame, now, bar=False) and names(now.bar) == self.world.bar:
                if release and not still and self.trace:
                    self.trace.event("release", slots=len(now.bar), kind=self.clearing[-1][0])
                if paced and len(self.clearing) == 1 and not self.slots.hold:
                    age = self.phone.clock() - self.clearing[-1][1]
                    if .15 <= age <= 1.6:
                        self.clear_times.append(age)
                self.agree(img, now)
                album = self.eye.album
                seen = (*now.faces, *now.bar, *now.loose)
                trained = paced and all(0 <= f.kind < len(album.count) and album.count[f.kind] >= 8
                                        and album.whole[f.kind] for f in seen)
                if not trained and all(f.sure for f in seen):
                    self.timed("vision", self.eye.look, img)  # 停稳了的画面，可以拿来更新图案
                self.frame.bar = now.bar
                break
            gap = self.missing(self.frame, self.taken, now)
            if waited > PATIENCE:
                self.note(img, "-停止", verdict="被挡住" if gap else "一直在动", bar=self.world.bar)
                raise Blocked(BLOCKED if gap else "画面一直停不下来")
            # 和预想的不一样，就要有把握不是镜像卡住了
            if still and self.live() and not gap and (waited > STALL or not self.strays(now)) and (names(now.bar) == self.world.bar or waited > 3 and resting(names(now.bar)) and not self.lacking(self.world.bar, now)):
                img, now = self.study(img)
                self.agree(img, now)
                self.world.see(self.eye, now)
                self.frame = now
                return img
            delay = .02 if waited < 2 else .1
            if paced and waited < 1.6:
                delay = .005 if names(now.bar) == self.world.bar else .032
                if not self.clearing and len(self.world.bar) == 6:
                    delay = .005
                if len(self.clearing) == 1 and self.clear_times:
                    # 靠近本关通常的让位时刻，最多提前约两帧加密取图。
                    ahead = self.clearing[0][1] + self.early(self.clear_times, 0) - self.phone.clock()
                    if -.06 <= ahead <= .12:
                        delay = .003
            self.timed("wait", self.phone.sleep, delay)
        return None

    def run(self, line: list[tuple[Face, bool]], final: bool) -> tuple[np.ndarray, bool]:
        """照着 line 连着点。后面的要真的亮出来、图案也对才点，否则就此打住，重新想。

        final：点完这一串，场上应该就没有牌了。返回 (点完后的画面, 是不是真的点完了最后一张)。
        """
        tries, img = 0, self.canvas
        while line:
            clicked = self.press(line[: self.burst(line, final)], img)
            self.balked = 0 if clicked else self.balked + 1
            if not clicked:  # 想的时候画面变了：看清楚了再想
                if self.balked > 5:
                    raise Blocked("要点的牌一直在变")
                self.settled = False
                new = self.confirm()
                return (self.canvas if new is None else new), False
            # 只要上一张还没落定，就是接着点。刚看清了新牌而重新算过一轮也一样，
            # 否则短连点会漏记跨两次决定的漏点，慢手机永远学不会降速。
            if not all(self.lit(f) for f, _ in clicked[1:]):
                way = "抢点"
            elif len(clicked) > 1:
                way = "一口气"
            else:
                way = "接着点" if not self.settled else ""
            rest = line[len(clicked) :]
            after, close = rest[0][0] if rest else None, final and len(rest) <= 1  # 最后两张看仔细
            verdict, img, went = self.watch(clicked, after, quick=not close and not self.slow("接着点"),
                                            final=final and not rest)
            if self.trace:
                self.trace.event("observed", verdict=verdict, way=way, clicked=clicked, matched=went)
            self.mark(verdict)
            if verdict=="换关":
                # 不将下一关已摆好的牌登记进上一关，也不对它们重复等待或重新学习。
                for f,loose in went:
                    self.tick(f,loose)
                self.pending,self.clearing,self.dims=[],[],[]
                self.frame=Frame([],[],[])
                self.settled=True
                self.keep(img)
                return img, not self.world.bar
            self.tally(way, verdict in ("漏点", "没点中"))
            if self.paced and way == "一口气" and verdict == "漏点" and went == clicked[:-1]:
                self.tail_gap, self.tail_until = .055, self.steps+18
            tries = tries + 1 if verdict == "没点中" else 0
            if verdict in ("没有反应", "被挡住") or tries == 3:
                self.note(img, "-停止", verdict=verdict, clicked=[[*map(round, f.center), f.kind] for f, _ in clicked], bar=self.world.bar)
                why = {"没点中": "连续点了 3 次都没有反应", "被挡住": BLOCKED}
                raise Blocked(why.get(verdict, "点击后的画面和预想的不一样"))
            self.accept(img, went, verdict, after)
            img = img if verdict == "离开" else self.canvas
            if verdict == "没点中":
                self.say("  点击没有生效，重试。")
                line, final = line[:1], final and len(line) == 1  # 只补第一张，看清了再说
                continue
            if verdict == "漏点":
                self.say("  有一下没点上，按现在的画面重新想。")
            here = self.frame.faces + self.frame.loose
            if verdict in ("漏点", "有出入") or (after and not (among(after, here) and (not close or len(here) == 1))):
                return img, False  # 槽里和预想的不同，后面几张就不能再照着点了
            line = rest
        return img, final and not self.world.bar

    # ---------------------------------------------------------------- 道具

    def rescue(self, img: np.ndarray, answer: solver.Answer, faces: list[Face], sit=None) -> np.ndarray:
        """走不下去了：用一个道具，然后重新读画面。"""
        if self.count_items(img):  # 有的道具其实不能用了（或者还能用），重新想该用哪个
            return img
        if self.sober != (now := (self.steps, len(self.used), len(self.denied))):  # 道具很宝贵：过一会儿再仔细看一遍，刚才要是看错了就不用浪费
            self.sober, self.settled = now, False
            self.timed("wait", self.phone.sleep, 1.0)
            if (new := self.confirm()) is not None:
                return new
        auto = getattr(self.on_stuck, "evaluate", None)
        if auto:
            try:
                answer = auto(self, sit, img)
            except Lost:
                self.note(img, "-终局", bar=self.world.bar)
                raise
        value = {"撤回": answer.undo, "移出": answer.move_out, "洗牌": answer.shuffle}
        self.note(img, "-卡住", bar=self.world.bar, value=value)
        spots = buttons(img)  # 之后哪个变暗了，就是用掉了哪个
        # “移出”只剩复活的话，要先输才行，拿不到就全完了，所以价值要打折：这一局拿到过别的道具，说明分享走得通，打七折；一个都没拿到过，就最后才试。
        # 也不能一律排到最后：洗牌的价值常常是 0（一洗，发牌的规律就没了），先洗的话，本来复活就能过的也过不了了
        last = bool(spots) and (not spots["移出"][2] or "移出" in self.denied)
        worth = {k: v * (1 if not last or k != "移出" else 0.7 if self.used else 0) for k, v in value.items()}
        self.advice = sorted((k for k in value if value[k] >= 0), key=lambda k: (-worth[k], last and k == "移出"))
        i, loose = answer.after, self.frame.loose
        self.last_straw = faces[i] if 0 <= i < len(faces) else next((f for f in loose if f.kind == -1 - i), None)
        self.save()
        item = self.on_stuck(self, self.advice[0] if self.advice else "") if self.on_stuck else None
        if item is None:
            raise Lost("走不下去了：槽只剩一格，没有能消除的牌。")
        img, begin = self.settle(quiet=0.5), self.phone.clock()
        if item is False:
            return img
        while item and not self.changed(self.timed("vision", self.eye.look, img, learn=False)) and self.phone.clock() - begin < 4:  # 按钮先变暗，牌面过一会儿才换
            self.timed("wait", self.phone.sleep, 0.2)
            img = self.settle(quiet=0.5)
        img, now = self.study(img)
        if not now.faces and not now.loose:
            raise Blocked("用完道具后没看到牌")
        if len(now.bar) > 6:
            self.slots.distrust()
            raise Lost("槽已经满了，这一局结束了。")
        if not item:
            after = buttons(img)
            went = [n for n in spots if after and spots[n][2] and not after[n][2]]
            if len(went) != 1 and not self.changed(now):
                self.say("画面没有变化，看来还没有用道具。")
                return img
            item = went[0] if len(went) == 1 else self.item_used(now)
            self.say(f"  看到你用了“{item}”，继续。" if item else "  按现在看到的继续。")
        if auto:
            self.on_stuck.validate(item, now, img)
        self.catch_up(item, now, img)
        if auto:
            self.on_stuck.event("applied", item=item, bar=self.world.bar, loose=names(self.frame.loose))
            self.say(f"{item}已生效，继续推演。")
        self.note(img, "-用完", item=item, bar=self.world.bar)
        return img

    def catch_up(self, item: str, now: Frame, img: np.ndarray) -> None:
        """牌局因为用了 item 而变了，空的 = 用户自己点了几张牌：更新局面。"""
        img, now = self.study(img)
        self.used += [item] if item else []
        self.item_done(item, now)
        self.count_items(img)
        now = self.timed("vision", self.eye.look, img)  # 移出的牌放在哪里现在知道了，再认一次
        self.world.bar = names(now.bar)
        self.world.see(self.eye, now)
        self.frame, self.pending, self.clearing = now, [], []
        self.keep(img)
        self.timed("store", self.store)

    def gone(self, now: Frame) -> list[Face]:
        """上次核对时还在、现在不在了的牌。"""
        return [f for f in (*self.frame.faces, *self.frame.loose) if not any(near(f, o) and f.kind == o.kind for o in (*now.faces, *now.loose))]

    def changed(self, now: Frame) -> bool:
        """牌局和上次核对过的不一样了。个别牌偶尔会认错，所以槽里没变的话，牌堆里要有好几张不同才算。"""
        old = self.frame
        if names(now.bar) != self.world.bar:
            return True
        a, b = (*old.faces, *old.loose), (*now.faces, *now.loose)
        return sum(not among(f, b) for f in a) + sum(not among(f, a) for f in b) >= max(2, min(len(a), len(b)) // 4)

    def item_used(self, now: Frame, went: list[Face] = ()) -> str:
        """从画面的变化看出用户用了什么道具。看不出来，或者只是点了几张牌，就返回空的。

        槽里的变化：撤回少 1 张，洗牌不变，移出少 3 张，先点满再复活是进 1 出 3。went：刚刚点掉的几张，它们下面会露出新的牌。
        """
        old, bar, got = self.frame, self.world.bar, names(now.bar)
        stay = lambda a, b: all(any(near(f, o) for o in b) for f in a)
        if got == bar and stay(old.faces, now.faces) and stay(now.faces, old.faces):
            return "洗牌"  # 每张都还在原位，只是图案变了
        gone = self.gone(now)
        aside = [f for f in now.loose if not any(near(f, o) for o in old.loose)]
        cell, here = self.eye.cell, (*old.faces, *old.loose)
        new = [f for f in (*now.faces, *now.loose) if not any(near(f, o) for o in here) and not any(overlap(cell(f), cell(o)) for o in (*gone, *went))]
        if len(new) > (7 if got else 4):  # 移出来的只有三张，用户自己再点掉几张，下面也会露出来几张。凭空多了一大片，那就不是这一局了
            return ""
        if gone and not aside and self.balance(gone, now) is not None:
            return ""  # 少了的牌都进了槽，或者三张三张地消掉了：只是点了几张
        if len(bar) - len(got) == 1 and len(aside) <= 1:  # 点的要是移出的牌，撤回以后也在一旁
            return "撤回"
        if got == bar:
            return "洗牌"
        if bar[3:] == got:  # 最左边三张没了
            return "移出"
        if any(solver.push(bar, k)[3:] == got for k in {*names(gone), *got}):  # 移出之前先多点了一张。那张可能刚露出来，还没记过
            return "复活"
        return "撤回" if len(bar) - len(got) == 1 else ""

    def balance(self, gone: list[Face], now: Frame) -> dict[int, int] | None:
        """要是只点了 gone 这几张牌，每种图案各消掉几张。和现在槽里的对不上就返回 None。"""
        lost = Counter(self.world.bar) + Counter(f.kind for f in gone)
        lost.subtract(names(now.bar))
        return dict(lost) if all(n >= 0 and n % 3 == 0 for n in lost.values()) else None

    def item_done(self, item: str, now: Frame) -> None:
        """用掉了 item 以后，更新局面。空的 = 只是点了几张牌。"""
        world, cell, old = self.world, self.eye.cell, self.frame
        fresh = [f for f in (*now.faces, *now.loose) if not any(near(f, o) for o in (*old.faces, *old.loose))]
        if item == "撤回":
            # 刚点的那张回到了原位。盲堆上它和下面那张几乎重合，不算“新出现”，所以要按格子找
            spot = world.last.spot if world.last else None
            back = world.undone() == names(now.bar) and (not spot or any(cell(f) == (spot.x, spot.y) for f in now.faces))
            if back:
                world.undo()
            if not (back and spot):  # 和记录对不上，就按画面上多出来的牌算：同一位置拿走过几张的话，放回来的是最深的那张
                for c in map(cell, fresh):
                    if s := max((s for s in world.layout.spots if s.gone and (s.x, s.y) == c), key=lambda s: s.level, default=None):
                        s.gone, world.taken = False, world.taken - 1
            self.undos = max(0, self.undos - 1)
            return
        if item == "洗牌":
            world.shuffled()
            self.shuffles = max(0, self.shuffles - 1)
            return
        lost, aside = [f for f in old.faces if not any(near(f, o) for o in now.faces)], []
        if item == "复活" and getattr(self.on_stuck, "final_attempt", False):
            # 自动救场已核对第七张和复活后的四格。盲堆相邻的两张只差
            # 一个单位，不能按 near 把翻出的牌当成仍在原位的那张。
            if any(self.last_straw is f for f in old.faces):
                lost = [self.last_straw]
        gone = lost + [f for f in old.loose if not any(near(f, o) for o in now.loose)]
        for f in lost:  # 自己点掉的牌，例如故意点满再复活
            if s := world.layout.find(*cell(f)):
                s.gone, s.kind, world.taken = True, f.kind, world.taken + 1
        world.moved_out()
        if not item:
            for kind, n in (self.balance(gone, now) or {}).items():
                world.cleared[kind] = world.cleared.get(kind, 0) + n
            return
        for f in fresh:
            if not any(overlap(cell(f), cell(o)) for o in lost):  # 不是刚露出来的，那就是移出的牌
                aside.append((f.x, f.y))
        spare = 3 - len(aside)  # 有几张叠在了上次移出的牌上面：先认图案变了的，再认没变的
        under = [(f, next((o for o in (*now.faces, *now.loose) if near(o, f)), None)) for f in old.loose]
        for f, top in sorted(under, key=lambda p: p[1] is not None and p[1].kind == p[0].kind):
            if spare > 0:
                world.buried.append((f, f.kind))
                spare -= 1
        self.eye.aside += aside
        self.moves, self.revived = max(0, self.moves - 1), self.revived or item == "复活"

    def overfill(self) -> None:
        """点满槽、输掉，好让游戏问要不要复活。"""
        if f := self.last_straw or next(iter(self.frame.faces), None):
            self.timed("tap", self.phone.click, *f.center)

    # ---------------------------------------------------------------- 主循环

    def finished(self) -> bool:
        """场上一张牌都没有了。"""
        f = self.frame
        if f.faces or f.loose or f.bar or self.world.bar:
            return False
        sure = not self.dims and all(s.gone for s in self.world.layout.spots)
        if not sure:  # 按记录还应该有牌，可能只是被挡住了一下：过两秒再看
            self.timed("wait", self.phone.sleep, 2)
            _, now = self.study(self.settle())
            if now.faces or now.loose or now.bar:
                self.world.see(self.eye, now)
                self.frame = now
                return False
        self.world.layout.complete = sure
        return True

    def dealt(self, known: set[tuple[int, int]]) -> bool:
        """槽空了，又冒出好些不在 known 里、也不是从点掉的牌下面露出来的牌：这一关已经打完了，这是下一关。

        平时点最后一张之前就知道那是最后一张；最后几下漏了点、或者把别的东西认成了牌，才会到这里。
        """
        if self.world.bar:
            return False
        gone = [(s.x, s.y) for s in self.world.layout.spots if s.gone]
        new = {self.eye.cell(f) for f in self.frame.faces} - known
        return sum(not any(overlap(c, s) for s in gone) for c in new) >= 5

    def play(self, limit: int | None = None) -> str:
        """返回 "won"，或走够 limit 步后返回 "paused"；走不下去或出现意外会抛出 Stop。"""
        try:
            img = self.begin()
            first = self.first = self.steps
            while True:
                if limit is not None and self.steps - first >= limit:
                    self.confirm()
                    return "paused"
                answer, faces, sit = self.think(img)
                if (advisor := getattr(self, "stack_advisor", None)) is not None:
                    answer = advisor.review(self, sit, answer, faces)
                if self.trace:
                    self.trace.event("plan", situation=sit, answer=answer, faces=faces, grid=self.eye.grid, check_for=self.check_for,
                                     dims=self.dims, image_shape=img.shape, album_version=self.eye.album.version)
                self.mark("想完")
                line = self.line(answer, faces, sit) if answer.options else []
                if not line or (self.clearing and not self.room(line[0][0])):  # 要用道具，或者槽里挤：先等动画放完，核对清楚
                    new = self.confirm(brief=bool(line))
                    self.mark("核对")
                    if new is not None:
                        img = new
                        continue
                if (answer.options and self.used and getattr(self.on_stuck, "early_shuffle", None)
                        and self.on_stuck.early_shuffle(self,sit)):
                    if (new:=self.confirm()) is not None:
                        img=new
                        continue
                    img=self.rescue(self.canvas,answer,faces,sit)
                    continue
                if not answer.options:
                    if len(self.world.bar) < 6:  # 槽还空着却没有合法走法，先重新确认牌面，不能点满或浪费道具
                        raise Blocked(BLOCKED)
                    img = self.rescue(self.canvas, answer, faces, sit)
                    continue
                best = answer.options[0]
                if limit is not None:
                    line = line[: limit - (self.steps - first)]
                self.note(
                    img, clicks=[[*map(round, f.center), f.kind] for f, _ in line], win=best.win, value=best.value, runs=best.runs,
                    bar=self.world.bar, hidden=sit.hidden, left=answer.left, past=sit.past, fog=sit.fog, route_moves=best.route_moves,
                    tiles=[[t.x, t.y, t.z, t.kind, t.pile, int(t.lit)] for t in sit.tiles],
                )  # fmt: skip
                # 前半局估的胜率不准：多半比实际低好几倍，布局猜错时又会偏高，所以快打完时才显示
                sure = answer.left <= 80
                chance = f"估计胜率 {best.win:.1%}" if sure else ""
                if not best.runs:
                    chance = "只有这一种走法" if len(answer.options) == 1 else "暂无可靠胜率"
                elif best.route_moves > 0:
                    chance = f"找到用 {best.route_moves} 次移出的路线"
                which = f"第 {self.steps + 1} 步" if len(line) == 1 else f"第 {self.steps + 1}～{self.steps + len(line)} 步"
                kinds = " ".join(str(f.kind) for f, _ in line)
                text = f"{which}  图案 {kinds}  槽 {len(self.world.bar)}/7  约剩 {answer.left} 张  {chance}".rstrip()
                if hasattr(self.say, "progress"):  # 有小窗：把数字单独交给它
                    self.estimate_at = self.steps + answer.left
                    self.say.progress(text, steps=self.steps, left=answer.left, bar=len(self.world.bar),
                                      chance=chance, action="出牌中" if len(line)==1 else f"连点 {len(line)} 张")
                else:
                    self.say(text)
                last = len(sit.tiles) + sum(sit.out) == len(line) and not sit.hidden and not any(t.pile>0 for t in sit.tiles)
                known = {(s.x, s.y) for s in self.world.layout.spots}
                img, over = self.run(line, last)
                # 最后一张点完，游戏可能马上切到下一关，所以不能只看画面空不空。可要是只有一两张，还正好在刚点掉的牌底下，那就是没算到的盲牌，还没打完
                rest, tops = [self.eye.cell(f) for f in self.frame.faces], [self.eye.cell(f) for f, _ in line]
                if over and not (0 < len(rest) < 5 and all(any(overlap(c, t) for t in tops) for c in rest)):
                    self.won = self.world.layout.complete = True
                    return "won"
                if self.finished():
                    self.won = True
                    return "won"
                if self.dealt(known):
                    self.won = self.world.layout.complete = True
                    return "won"
        finally:
            if self.log and self.marks:
                self.jot(won=self.won)
            self.save()
            if self.tape:
                self.timed("store", self.tape.close)
