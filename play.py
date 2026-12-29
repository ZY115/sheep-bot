"""自动玩羊了个羊。

    uv run play.py scan                 只识别当前画面，把结果画在 out/scan.png，不点击
    uv run play.py scan --image 图.png  识别一张已有的截图
    uv run play.py go --steps 1         只走一步
    uv run play.py go                   一直玩到通关或走不下去

走不下去时自动用道具：需要分享就发给微信的“文件传输助手”，不看广告、不买东西；这些都不行才请你来。
没在关卡里就从首页进去；两关连着打；输了自动重新开始，最多打 5 局。
随时停止：动一下鼠标，或切到别的 App。停下后再运行一次 go，会接着上次的进度玩。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import solver
from guide import Guide, stage
from field_policy import (BoardHeader, Rhythm, FlightBridge, projected_sets,
                          safe_window, bounded_group, flight_history, partial_tray,
                          below_flight, order_extras, possible_pass, approaching)
from items import Helper, Reader, buttons, lit_playfield
from panel import Panel
from player import Blocked, ExpiredClick, Halt, Lost, NoBoard, Player, Stop, among
from vision import TILE, Eye, Frame, near, small
from world import Shelf, overlap

HERE = Path(__file__).resolve().parent
LIVE_POLICY = "adaptive-13"
ITEM_POLICY = "inventory-v2"
OUT = HERE / "out"
DATA = HERE / "layouts"  # 记住的布局、槽的位置和上次的进度


# ---------------------------------------------------------------- 真机


@dataclass(frozen=True)
class TileSample:
    stream: object
    token: int
    img: np.ndarray
    at: float
    age: float
    duration: float


class Phone:
    """窗口流跟随动画并复核普通明牌。敏感操作始终使用独立取图。"""
    _inflight = None
    stream = None
    frame_age_ms = None

    def __init__(self):
        import mirror
        import Quartz

        self.m, self.q = mirror, Quartz
        if not Quartz.CGPreflightScreenCaptureAccess():
            raise Stop("没有屏幕录制权限。请在系统设置里给“终端”打开，并从“终端”App 运行。")
        self.win = mirror.front_window()
        OUT.mkdir(exist_ok=True)
        self._inflight = None
        self.fast = self._fast_works()
        self.size = (1, 1)  # 最近一张截图的高和宽
        self.cursor = None  # 上次点击后鼠标应该在的位置
        self.gentle = False  # 点得慢一点、久一点
        self.ignored = {b.id for b in mirror.survey(self.win)[1] if not self._card(b)}  # 本来就在那里的、大得不像一条通知的空窗口，不用躲

    @staticmethod
    def _card(b) -> bool:
        """大小像一条通知，不是铺开一大片、看不见的空窗口。"""
        return b.w < 700 and b.h < 500

    def _slow(self) -> np.ndarray:
        # 回退到系统截图时也不在 out 留下微信画面。
        with tempfile.TemporaryDirectory(prefix="sheep-frame-") as folder:
            try:
                return np.asarray(self.m.capture(self.win, Path(folder) / "frame.png", timeout=2.5))
            except subprocess.TimeoutExpired as exc:
                raise Halt("系统截图超时，未使用过期画面。") from exc

    def _quick(self):
        # 系统窗口服务偶尔阻塞 30 秒。仅保留一个未结束的请求，迟到的帧一律丢弃。
        if self._inflight is not None and not self._inflight.done():
            return None
        result = self._inflight = Future()
        def grab():
            try:
                result.set_result(self.m.grab(self.win))
            except Exception as exc:
                result.set_exception(exc)
        threading.Thread(target=grab, daemon=True, name="mirror-grab").start()
        try:
            return result.result(timeout=1.2)
        except TimeoutError:
            return None

    def _fast_works(self) -> bool:
        """快速截图要和 screencapture 的结果一致才用。"""
        a, b = self._slow(), self._quick()
        self.frame_shape = a.shape
        return b is not None and a.shape == b.shape and float(np.abs(a.astype(np.int16) - b).mean()) < 6

    def start_stream(self):
        if not self.fast or os.environ.get("SHEEP_CAPTURE") == "quartz":
            return
        try:
            from window_stream import WindowStream, aligned
            self.stream = WindowStream(self.win, self.frame_shape)
            sample = self.stream.read(initial=True)
            if not aligned(sample, self._quick()):
                raise ValueError("画面与独立截图不一致")
            self.stream.discard()
        except Exception as exc:
            self.stop_stream()
            print(f"窗口流未通过校验（{type(exc).__name__}），使用独立截图。", flush=True)

    def stop_stream(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            stream.close()

    def _video(self, **options):
        if self.stream is None:
            return None
        try:
            frame = self.stream.read(**options)
            if frame is not None and (frame.shape != self.frame_shape or frame.dtype != np.uint8):
                raise ValueError("窗口流尺寸或格式变化")
            return frame
        except Exception as exc:
            self.stop_stream()
            print(f"窗口流中断（{type(exc).__name__}），已切回独立截图。", flush=True)
            return None

    def animation_frame(self, delay=0.):
        """Wait for the next distinct frame instead of sleeping and then polling."""
        if delay and self.stream is not None:
            until = self.clock() + delay
            frame = self._video(wait_ms=round(1000*delay))
            if frame is None and (left := until-self.clock()) > 0:
                self.sleep(left)
        else:
            frame = self._video()
        if frame is None:
            return self.capture()
        self.last_capture, self.frame_age_ms = "stream", self.stream.age_ms
        self.size = frame.shape[:2]
        return frame

    def sample_tile(self, *, wait_ms=0):
        """Only the main thread consumes the stream. Never fall back inside prefetch."""
        start = self.clock()
        img = self._video(verify=True, wait_ms=wait_ms)
        if img is None:
            return None
        now = self.clock()
        return TileSample(self.stream, self.stream.token, img, now,
                          self.stream.age_ms, now-start)

    def usable(self, sample, *, latest=True, limit=24):
        return (self.stream is not None and sample.stream is self.stream
                and self.stream.current(sample.token, limit, latest=latest))

    def use_tile(self, sample):
        self.last_capture = "stream"
        self.frame_age_ms = round(sample.age + 1000*(self.clock()-sample.at), 2)
        self.size = sample.img.shape[:2]

    _tile_only = False
    compact_pulse = (.034, .009)

    def tile_click(self, x, y, sample):
        # 只在常规单张明牌使用。仍经子类 click 的关卡检查和窗口/时效核对。
        self._tile_only = True
        try:
            if sample is None:
                self.guarded_click(x, y)
            else:
                self.video_click(x, y, sample)
        finally:
            self._tile_only = False

    def video_click(self, x, y, sample):
        self.click(x, y, sample=sample)



    def capture(self) -> np.ndarray:
        self.frame_age_ms = None
        img = self._quick() if self.fast else None
        self.last_capture = "quartz" if self.fast else "file"
        if img is None or img.shape != self.frame_shape:
            # 镜像切到后台时 macOS 会短暂返回缩略图。绝不能按它换算下一次点击。
            if img is not None and not self.m.survey(self.win)[0]:
                raise Halt("镜像已移开，停止点牌。请恢复原窗口后继续。")
            img = self._slow()
            self.last_capture = "fallback" if self.fast else "file"
            if img.shape != self.frame_shape:
                raise Halt("镜像截图尺寸变了。为避免错点，已暂停。")
        if self.stream is not None:
            self.stream.discard()
        self.size = img.shape[:2]
        return img

    def _mouse(self) -> tuple[float, float]:
        p = self.q.CGEventGetLocation(self.q.CGEventCreate(None))
        return p.x, p.y

    def guarded_click(self, x: float, y: float) -> None:
        self.click(x, y, expires=self.clock()+.18)

    def search_file_assistant(self) -> None:
        """iPhone 镜像只转发硬件键位。仅在微信选人框输入固定拼音，不敲回车，不访问剪贴板。"""
        keys = dict(w=13,e=14,n=45,j=38,i=34,a=0,c=8,h=4,u=32,s=1,z=6,o=31)
        for c in "wenjianchuanshuzhushou":
            until = self.clock()+.18
            self._ready(self.win.x+self.win.w*.25, self.win.y+self.win.h*.15)
            if self.clock()>=until or not self.ahead():
                raise Stop("镜像焦点变化，未继续输入。")
            for down in (True, False):
                self.q.CGEventPost(self.q.kCGHIDEventTap,self.q.CGEventCreateKeyboardEvent(None, keys[c], down))
            self.sleep(.045)

    def click(self, x: float, y: float, *, expires=None, sample=None) -> None:
        self.contact_timing = {}
        start = time.perf_counter()
        if not self.q.CGPreflightPostEventAccess():
            raise Stop("没有辅助功能权限，不能点击。请在系统设置里给“终端”打开。")
        checked = time.perf_counter()
        h, w = self.size
        x, y = self.win.x + x * self.win.w / w, self.win.y + y * self.win.h / h
        try:
            self._ready(x, y)
        except Stop as exc:
            # The focus/mouse check runs before the click. Never apply
            # this marker to an error after post_click may have fired.
            exc.not_dispatched = True
            raise
        prepared = time.perf_counter()
        self.contact_timing = dict(permission_ms=round(1000*(checked-start),3),
                                   focus_ms=round(1000*(prepared-checked),3))
        if sample is not None and not self.usable(sample, latest=False, limit=45):
            raise ExpiredClick("视频帧已过期，未点击。")
        if expires is not None and self.clock() >= expires:
            raise ExpiredClick("通知遮挡了镜像，原点击已过期，未发出。")
        hold, ready = (0.06, 0.05) if self.gentle else (0.04, 0.02)
        compact = self._tile_only and not self.gentle and self.stream is not None
        if compact:
            hold, ready = self.compact_pulse
        self.m.post_click(x, y, hold, ready)
        self.contact_timing["pulse_ms"] = round(1000*(time.perf_counter()-prepared),3)
        if self.stream is not None:
            self.stream.discard()
        time.sleep(.004 if compact else .01)
        self.cursor = self._mouse()  # 读回实际位置，下次点击前没变就说明用户没动鼠标

    def _ready(self, x: float, y: float) -> None:
        """屏幕上的 (x, y) 现在能不能点。有通知横幅正盖在上面的话，等它收起来，不然点开的就是通知了。"""
        begin, moved, blink = self.clock(), False, False
        while True:
            if self.cursor and max(abs(a - b) for a, b in zip(self._mouse(), self.cursor)) > 4:
                raise Halt("你动了鼠标，已停止。")
            front, banners = self.m.survey(self.win)
            if not front and not blink:  # 也许只是别的窗口闪了一下：过半秒再看一眼
                blink = True
                self.sleep(0.5)
                continue
            if not front:
                raise Halt("镜像窗口被挡住、移动了，或者你切到了别的 App，已停止。")
            over = [b for b in banners if (b.id not in self.ignored or self._card(b)) and b.x - 8 < x < b.x + b.w + 8 and b.y - 8 < y < b.y + b.h + 8]
            if not over:
                return
            if self.clock() - begin > (60 if any(map(self._card, over)) else 8):
                if any(map(self._card, over)):  # 要手动关的那种通知：点下去就是点开它
                    raise Stop("有一条通知一直盖在镜像窗口上。已停止，请检查镜像窗口。")
                self.ignored |= {b.id for b in over}  # 一直在那里，又大得不像通知：多半是个看不见的空窗口
                return
            if not moved:  # 鼠标停在横幅上的话，它不会自己收起来
                self.cursor, moved = (self.win.x + self.win.w / 2, self.win.y + 0.97 * self.win.h), True  # 记的是要挪到哪里：用户正好也动了的话，下一圈就看得出来
                self.m.post_move(*self.cursor)
            self.sleep(0.3)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def clock(self) -> float:
        return time.monotonic()

    def rest(self) -> None:
        """接下来轮到用户点，鼠标随便动。"""
        self.cursor = None

    def finger(self) -> tuple[bool, tuple[float, float]]:
        """鼠标左键是不是按着，以及它指着截图上的哪个像素。"""
        (x, y), (h, w) = self._mouse(), self.size
        down = self.q.CGEventSourceButtonState(self.q.kCGEventSourceStateCombinedSessionState, self.q.kCGMouseButtonLeft)
        return bool(down), ((x - self.win.x) * w / self.win.w, (y - self.win.y) * h / self.win.h)

    def idle(self) -> float:
        """键盘和鼠标有多少秒没人碰了。"""
        return float(self.q.CGEventSourceSecondsSinceLastEventType(self.q.kCGEventSourceStateHIDSystemState, self.q.kCGAnyInputEventType))

    def ahead(self) -> bool:
        """镜像还在最前面。不在的话，用户多半正在用别的 App。"""
        return self.m.survey(self.win)[0]

    def resume(self) -> None:
        """用户点完了，重新把镜像切到前面。他要是正在别的 App 里打字，就等手停下来再切，不然后面的字会打进手机里。"""
        begin = self.clock()
        while not self.ahead() and self.idle() < 2 and self.clock() - begin < 60:
            self.sleep(0.2)
        restart = self.stream is not None
        self.stop_stream()
        self.win = self.m.front_window()
        self.cursor = None
        if restart:
            self.start_stream()


# ---------------------------------------------------------------- 命令行


def draw(img: np.ndarray, player: Player, options, faces) -> Image.Image:
    """把识别结果画在截图上：绿框=能点，黄框=被压住，数字=图案编号，+n=下面还有几张盲牌，红圈=建议点的牌。"""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    g, frame = player.eye.grid, player.frame
    side = TILE * g.unit
    for t in player.dims:
        x, y = g.pixel(t.col, t.row)
        d.rectangle((x, y, x + side - 4, y + side - 4), outline=(255, 200, 0), width=2)
        d.text((x + 4, y + 2), "?" if t.kind < 0 else str(t.kind), fill=(255, 220, 0), font_size=20)
    for f in (*frame.faces, *frame.bar, *frame.loose):
        d.rectangle((f.x, f.y, f.x + f.w, f.y + f.h), outline=(0, 190, 60), width=3)
        d.text((f.x + 4, f.y + 2), str(f.kind), fill=(220, 0, 0), font_size=22)
    for f in frame.faces:
        if n := player.eye.pile(img, f)[0]:
            d.text((f.x + f.w - 34, f.y + f.h - 28), f"+{n}", fill=(0, 60, 220), font_size=24)
    if options and options[0].tile >= 0:
        x, y = faces[options[0].tile].center
        d.ellipse((x - 30, y - 30, x + 30, y + 30), outline=(255, 0, 0), width=6)
    return im


def kinds_sheet(eye: Eye) -> Image.Image:
    im = Image.new("RGB", (len(eye.album.kinds) * 70 + 10, 90), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, k in enumerate(eye.album.kinds):
        im.paste(Image.fromarray(k.clip(0, 255).astype(np.uint8)).resize((60, 60)), (10 + i * 70, 24))
        d.text((14 + i * 70, 0), str(i), fill=(0, 0, 0), font_size=20)
    return im


class Still:
    """把一张图片当成手机画面，只用于 scan。"""

    def __init__(self, path: Path):
        self.now = 0.0
        if sys.platform == "win32":
            # Read existing offline fixtures without importing the macOS mirror APIs.
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if profile := image.info.get("icc_profile"):
                    from io import BytesIO
                    from PIL import ImageCms
                    rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(BytesIO(profile)),
                                                    ImageCms.createProfile("sRGB"), outputMode="RGB")
                self.img = np.array(rgb)
        else:
            import mirror
            self.img = mirror.load(path)

    def capture(self):
        return self.img

    def sleep(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now


def connect() -> Phone:
    """连上镜像。连不上的话切回终端：台前调度这时候多半已经把它收走了，看不到写了什么。"""
    try:
        return Phone()
    except BaseException:
        import mirror

        mirror.go_home()
        raise


def cmd_scan(args) -> None:
    OUT.mkdir(exist_ok=True)
    phone = Still(args.image) if args.image else connect()
    if not args.image:
        Image.fromarray(phone.capture()).save(OUT / "scan-raw.png")  # 先存原图，识别失败时才有东西可查
        print("原始截图：out/scan-raw.png")
    player = Player(phone, seconds=1.0)
    img = player.begin()
    answer, faces, _ = player.think(img)
    draw(img, player, answer.options, faces).save(OUT / "scan.png")
    kinds_sheet(player.eye).save(OUT / "kinds.png")
    e, dims = player.eye, player.dims
    print(f"能点的牌 {len(player.frame.faces)} 张；被压住但看得见的 {len(dims)} 张，其中 {sum(d.kind < 0 for d in dims)} 张图案不确定；图案 {len(e.album.kinds)} 种")
    print(f"估计牌堆里一共还有 {answer.left} 张")
    print(f"一张牌宽 {TILE * e.grid.unit:.1f} 像素；最像的两种图案相似度 {e.album.closest():.2f}（超过 0.8 时可能认混）")
    print("识别标注：out/scan.png；学到的图案：out/kinds.png")
    if not args.image:
        phone.m.go_home(phone.win.pid)  # 结果写在终端上，切回去看


def score(level, result: str, player: Player, seconds: float, log: Path) -> None:
    """每打一局记一行：哪一关、过没过、多少步、多少秒、用了哪些道具。"""
    line = dict(when=f"{datetime.now():%Y-%m-%d %H:%M}", level=level, result=result, steps=player.steps, seconds=round(seconds), items=player.used, log=log.name)
    with (OUT / "成绩.jsonl").open("a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def open_plan48():
    from plan48 import Session
    try:
        return Session()
    except (OSError, RuntimeError) as exc:
        raise Stop(f"没有启动 Plan48，尚未连接手机。{exc}") from exc


def stack_advisor(args):
    if getattr(args, "stack_first", False):
        from plan48.scout import load
        try:
            return load()
        except (OSError, RuntimeError, AttributeError) as exc:
            raise Stop(f"未能加载盲堆程序，尚未连接手机。{exc}") from exc
    return None


def slot_guard(args):
    if not getattr(args, "slot_guard", False):
        return None
    try:
        from firstlook_kit.guard import SlotGuard
        guard = SlotGuard()
        if not callable(getattr(guard, "advise", None)):
            raise Stop("SlotGuard 接口不完整，未连接手机。")
        return guard
    except ImportError as exc:
        raise Stop(f"SlotGuard 加载失败，未连接手机。{exc}") from exc


def prepare_plan48(args) -> None:
    # Build and validate assets only. Never open the mirror, issue taps or run a match.
    with open_plan48() as session:
        try:
            session.check_load()
        except RuntimeError as exc:
            raise Stop(str(exc)) from exc
        if stack_advisor(args) is not None:
            print("可选盲堆策略 stack-v1 已加载。")
        if slot_guard(args) is not None:
            print("SlotGuard 已加载，逐张核验，安全时连点。")
        print(f"Plan48 已准备好，8 份权重已加载。本机程序 {session.fingerprint[:12]}。未连接手机。")


def cmd_go(args) -> None:
    with contextlib.ExitStack() as stack:
        if sys.platform == "darwin" and getattr(args, "plan48", False):
            import fcntl
            OUT.mkdir(exist_ok=True)
            lock = stack.enter_context((OUT / ".plan48.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Stop("此版本已有一局正在运行，请勿重复启动。") from exc
        session = stack.enter_context(open_plan48() if getattr(args, "plan48", False) else solver.Session())
        args._guard = slot_guard(args)
        args._stack = stack_advisor(args)
        if args._stack is not None:
            print("本局启用盲堆试验 stack-v1。", flush=True)
        play_session(args, session)


def play_session(args, session) -> None:
    if getattr(args, "plan48", False):
        if getattr(args, "practice_id", None) is not None:
            print("仅核验指定自制关，限一次。无道具、分享、复活、广告或重开。", flush=True)
        elif getattr(args, "plan48_items", False):
            share = "仅发游戏卡片给自己的文件传输助手" if args.share_self else "不分享"
            revive = "最多看一次复活广告" if args.revive_ad else "仅免费复活" if args.auto_revive else "不复活"
            print(f"官方关 · 道具规划 · {share} · {revive}。自制关只点牌。不付费、不重开。", flush=True)
        else:
            print("Plan48 · 单局盲打，无道具、分享或复活。基础预算 240，单线程。", flush=True)
        print("认出至少 12 种图案且满足盲打条件时启用新版策略。简单关卡仍可使用原搜索。", flush=True)
    elif not solver.ready():
        print("第一次用，先编译求解器，要等一会儿……")
    solver.warm(session)  # 别等到开局了才编
    phone, read = connect(), Reader()
    win = getattr(phone, "win", None)
    say = Panel(None if args.no_panel else win, phone.m.home_app() if win else "")
    try:
        streaming = isinstance(phone, Phone) and getattr(args, "field_rescue", False)
        try:
            if streaming:
                phone.start_stream()
            run(args, phone, read, say, session)
        finally:
            if streaming:
                phone.stop_stream()
    except BaseException as e:
        mine = not isinstance(e, (Halt, KeyboardInterrupt))
        why = str(e) if isinstance(e, (Stop, SystemExit)) else f"程序出错了：{type(e).__name__}" if mine else "已停止。"
        alive = say.close(why, good=False, back=mine)
        if mine and win and not alive:
            phone.m.go_home(win.pid)
        raise
    if not say.close() and win:  # 没有小窗替它切回终端
        phone.m.go_home(win.pid)


def kept(player: Player) -> dict:
    """上次停下时存的进度，没有就是空的。隔了一天的不算：北京时间 0 点换关卡。"""
    old, day = player.recall() or {}, lambda t: (t + 8 * 3600) // 86400
    return old if day(old.get("when", 0)) == day(time.time()) else {}


def run(args, phone, read, say, session=None) -> None:
    """盲打时只允许在这次运行中保存恢复点，结束后丢弃。"""
    if getattr(args, "blind", False):
        with tempfile.TemporaryDirectory(prefix="sheep-game-") as folder:
            return _run(args, phone, read, say, session, Path(folder))
    return _run(args, phone, read, say, session, DATA)


class Plan48Player(Player):
    """Use the same visible-layer repair and fixed budget as the image replay."""

    def __init__(self, phone, *, log, home, say, on_stuck=None):
        super().__init__(phone, moves=0, shuffles=0, undos=0, seconds=0,
                         rollouts=240, threads=1, log=log, home=home, say=say, on_stuck=on_stuck)
        self.require_board = sys.platform == "darwin" and isinstance(phone, Phone)
        self.review_mode = "off"  # The original background process runs a different policy.

    def ask(self, sit, seconds, review=None):
        from verification.study.visibility import repair
        return super().ask(repair(sit, area=1), seconds)


@dataclass(frozen=True)
class SourceReceipt:
    """A whole accepted prefix, scoped to one video stream and one board."""
    stream: object
    token: int
    step: int
    frame: Frame
    bar: tuple
    history: tuple
    limit: int = 14


class LiveChainPlayer(Plan48Player):
    """Freshly rechecked, bounded ordinary prefixes on the live video stream."""

    # A single controller for all layouts. Each plan is consumed only once.
    chain_limit = 6
    linked = ()
    linking = False
    complete_sets = False
    chain_enabled = True
    item_replanned = False
    board_header = None
    bridge = None
    bridge_target = None
    requested = 1
    crossing = None
    motion_sample = None
    source_enabled = True
    source_unchecked = False
    recovered_stream = None
    known_route = False
    receipt = source_plan = source_anchor = source_proof = dispatch_receipt = None

    @property
    def rhythm(self):
        if not hasattr(self, "_rhythm"):
            self._rhythm = Rhythm()
        return self._rhythm

    def crowding(self):
        # Flight animation can trail the actual accepted click order. Keep
        # its complete history for readback, never grant credit on time alone.
        if self.source_ready():
            return []
        if self.require_board and self.slot_guard is not None:
            return [kind for kind, _ in self.clearing]
        return super().crowding()

    def can_overlap(self):
        # A valid cross-clear pick gets the ordinary short path. Otherwise,
        # hide the expensive lower-layer scan inside a required reconciliation.
        if (self.source_ready() or not self.rolling() or not self.clearing or self.settled or self.recalled
                or self.review_mode != "off" or not isinstance(self.eye, Eye)
                or not 3 <= len(self.world.bar) <= 4 or self.world.held is not None
                or self.world.buried or self.eye.grid is None):
            return False
        history = self.window()
        if not history:
            return False
        return not (len(self.world.bar) == 3 and len(self.clearing) == 1
                    and any(self.world.bar.count(f.kind) == 2 and self.ordinary(f,False)
                            and safe_window(*history,[f.kind]) for f in self.frame.faces))

    def plan_during_clear(self, img, hints):
        # The phone stays on the main thread. The worker sees a frozen view
        # of the same board the synchronous planner would have received.
        from copy import deepcopy
        eye, world = self.eye.reader(hidden=True), deepcopy(self.world)
        frame, step = self.frame, self.steps
        originals = tuple(frame.faces)
        frozen = [replace(f) for f in originals]
        board = Frame(frozen, list(frame.bar), list(frame.loose))
        stock = (self.moves, self.shuffles, self.undos)
        version = eye.album.version
        allowance = self.budget_window()
        self.check_for, self.bridge = "triple", None

        def prepare():
            dims, piles = self.timed("hidden", eye.below, img, board, hints)
            sit, faces = world.situation(eye, board, dims, piles, *stock)
            self._budget = self.budget_for(sit, allowance)
            return self.ask(sit, self.seconds*3), faces, sit, dims, piles

        with ThreadPoolExecutor(1, thread_name_prefix="board-plan") as pool:
            before = self.phone.clock()
            job = pool.submit(prepare)
            changed = self.confirm(brief=True)
            reconciled = self.phone.clock()
            answer, faces, sit, dims, piles = job.result()
        valid = (changed is None and self.settled and not self.clearing and not self.pending
                 and frame is self.frame and step == self.steps and self.world.bar == sit.bar
                 and self.eye.album.version == version and self.eye.grid == eye.grid
                 and stock == (self.moves, self.shuffles, self.undos)
                 and len(originals) == len(frame.faces) == len(faces)
                 and all(o is actual and actual == snapshot and actual.sure and actual.kind >= 0
                         for o,actual,snapshot in zip(originals,frame.faces,frozen)))
        if self.trace:
            self.trace.event("decision_timing", reason="triple", fifth_overlap=False, pipeline=True,
                             confirm_ms=round(1000*(reconciled-before),2),
                             remaining_plan_ms=round(1000*(self.phone.clock()-reconciled),2),
                             changed=not valid)
        if not valid:
            if self.trace:
                self.trace.event("discarded", reason="reconciled_board")
            return Player.think(self, self.canvas if changed is None else changed)
        self.eye.adopt_hidden(eye)
        self.dims, self.pile_cells = dims, {cell for cell, depth in piles.items() if depth > 0}
        self.world.mind = tuple(answer.mind)
        if answer.options:
            self.prefetch()
        # SlotGuard deliberately requires the actual current Face objects.
        return answer, list(originals), sit

    def budget_window(self):
        times = getattr(self, "_costs", ())
        if (len(times) < 5 or not self.chain_enabled or self.settled or self.pending
                or not self.clearing or not self.local_checks() or self.used or len(self.clear_times) < 6):
            return self.rollouts
        elapsed = self.phone.clock() - self.clearing[-1][1]
        if elapsed < 0:
            return self.rollouts
        margin = self.early(self.clear_times, 0) - elapsed - .12
        cost = max(.001, max(times))
        return self.rollouts * (4 if margin > 12*cost else 2 if margin > 6*cost else 1)

    def budget_for(self, sit, allowance):
        if (len(sit.bar) < 3 or sit.held >= 0 or any(sit.out)
                or sit.hidden == 0 and all(t.kind >= 0 for t in sit.tiles)
                or len({t.kind for t in sit.tiles if t.lit and t.kind >= 0}) < 2):
            return self.rollouts
        return allowance

    def search_budget(self, sit):
        return self.budget_for(sit, self.budget_window())


    def ask(self, sit, seconds, review=None):
        from verification.study.visibility import repair
        budget = getattr(self, "_budget", self.rollouts)
        start = time.perf_counter()
        answer = Player.ask(self, repair(sit, area=1), seconds, budget=budget)
        elapsed = time.perf_counter()-start
        self._costs = [*getattr(self, "_costs", ()), elapsed][-12:]
        if self.trace:
            self.trace.event("search_budget", base=self.rollouts, requested=budget,
                             search_ms=round(1000*elapsed,2), runs=sum(o.runs for o in answer.options))
        return answer

    def check_identity(self, img):
        if self.board_header is not None and not self.board_header.matches(img, stage):
            raise Halt("关卡标识已改变或被遮挡，未继续点击。")

    def confirmed_reveal(self, f, now):
        """Distinguish an already observed lower tile from a moving copy.

        No inference from a stationary animation alone. Require a previously
        identified lower tile at the exact grid cell and stable raw samples
        of the whole face, independent of the stitched board.
        """
        if (len(self._origin_frames) < 3 or self.used or not self.chain_enabled
                or not self.local_checks() or self.balked or self.hurried >= 9
                or not f.sure or not f.whole or f.fit < 3.1 or f.kind < 0
                or now.loose or not any(f is other for other in now.faces)
                or any(loose or near(f, t, .4) or self.eye.cell(t) in self.pile_cells
                       for t,loose in self.pending)):
            return False
        at = self.eye.cell(f)
        pending = [self.eye.cell(t) for t,_ in self.pending]
        live = {self.eye.cell(t) for t in self.frame.faces} - set(pending)
        match = [d for d in self.opened(live,pending) if (d.col,d.row)==at]
        if (at in live or at in self.pile_cells or len(match)!=1
                or match[0].kind!=f.kind or not .32<=match[0].seen<=1):
            return False
        prior = match[0]
        # "depth" is the pass in which a dim was identified. A later pass
        # can have no intervening blocker at this cell. Require at least
        # two independently removed covers, no adjacent dim and the full
        # four-view test. An unresolved stack still requires physical reads.
        if prior.depth and (prior.depth not in (1,2) or prior.seen<.38
                or len({c for c in pending if overlap(c,at)})<2
                or any(o is not prior and overlap((o.col,o.row),at) for o in self.dims)):
            return False
        partial = prior.seen < .55 or prior.depth!=0
        if partial and (not self.source_anchor or not self.source_enabled
                        or self.source_anchor[0] is not self.phone.stream
                        or len(self._origin_frames)<4
                        or any(overlap((x-2,y-2),at) for x,y in self.eye.fog)
                        or not self.eye.clean(self.canvas,f)):
            return False
        box = self.box(f.x,f.y,0.)
        evidence = 0
        last = self._origin_frames[-1][0]
        later = None
        for stamp,stream,token,raw,view in reversed(self._origin_frames):
            if (not any(o.sure and o.whole and o.fit >= 3.1 and among(f,[o]) for o in view.faces)
                    or not self.still(self.canvas, raw, box, .005)
                    or not self.still(self.canvas, raw, self.inside(f), .002)):
                return False
            if partial:
                # A third of an icon can be distinctive, but do not infer a
                # new face from it. Demand four independent full-face reads
                # after release, motion elsewhere, and no extra grid copy.
                if (stream is not self.phone.stream or token<=0 or stamp<=self.tapped
                        or not self.eye.clean(raw,f) or self.eye._name(raw,replace(f))!=f.kind
                        or any(near(f,o,.30) and not among(f,[o]) for o in (*view.faces,*view.loose))
                        or (later is not None and (later[1]<=token or not 0<later[0]-stamp<=.10
                            or not self.different(raw,later[2],0)))):
                    return False
                later = stamp,token,raw
            evidence += 1
            if evidence >= (4 if partial else 3) and last-stamp >= (.055 if partial else .040):
                if partial and self.trace:
                    self.trace.event("partial_reveal", reads=evidence, depth=prior.depth)
                return True
        return False


    def still_covered(self, predicted, now):
        """A predicted reveal can be under a second, newly visible dark tile.

        Accept only a witnessed chain bright -> dark -> still dark. Each
        cell and name must already have evidence from before this pick.
        No inference from time, absence, a single image or a missed source.
        """
        frames = self._origin_frames
        if (len(predicted)!=1 or len(frames)<3 or len(self.pending)!=1 or self.used
                or self.balked or not self.chain_enabled or not self.local_checks()
                or now.loose or self.pending[0][1] or self.eye.cell(self.pending[0][0]) in self.pile_cells
                or any(not f.sure or f.kind<0 for f in now.faces)
                or getattr(self,"_depth_attempt",None)==self.steps):
            return False
        source = self.eye.cell(self.pending[0][0])
        d = predicted[0]
        cell = d.col,d.row
        if d.kind<0 or d.seen<.4 or d.depth!=0 or not overlap(source,cell):
            return False
        fresh = [o for o in now.faces if not among(o,self.frame.faces)]
        if len(fresh)!=1 or not fresh[0].whole or fresh[0].fit<3.1:
            return False
        f = fresh[0]
        at = self.eye.cell(f)
        original = {(o.col,o.row):o for o in self.dims if o.kind>=0}
        if (not overlap(source,at) or overlap(at,cell) or at not in original
                or original[at].kind!=f.kind or original[at].seen<.55):
            return False
        possible = [c for c in original if overlap(at,c) and overlap(c,cell)
                    and c not in (source,at,cell) and original[c].seen>=.20]
        if len(possible)!=1:
            return False
        middle = possible[0]
        boxes = [self.box(*self.eye.grid.pixel(*c),0.) for c in (at,middle,cell)]
        last, count = frames[-1][0],0
        for stamp,stream,_,raw,view in reversed(frames):
            if (stream is not self.phone.stream
                    or not any(o.sure and o.whole and o.fit>=3.1 and among(f,[o]) for o in view.faces)
                    or any(not self.still(self.canvas,raw,box,.005) for box in boxes)):
                return False
            count+=1
            if count>=3 and last-stamp>=.040:
                break
        else:
            return False
        # One private pass, after cheap tests only. Do not update the
        # live reader's templates or donate a layout to the next decision.
        self._depth_attempt = self.steps
        reader = self.eye.reader(hidden=True)
        dims,_ = self.timed("hidden",reader.below,self.canvas,now,list(original))
        found = {(o.col,o.row):o for o in dims}
        if (cell not in found or middle not in found or found[cell].depth != 1
                or found[cell].kind!=d.kind or found[cell].seen<.55
                or found[middle].depth!=0 or found[middle].seen<.40
                or found[middle].kind!=original[middle].kind):
            return False
        if self.trace:
            self.trace.event("covered_reveal")
        return True

    def history_key(self):
        return (tuple((time,kind,tuple(had)) for time,kind,had in self.slots.hits),
                tuple((id(f),f.kind,f.center) for f in self.taken), tuple(self.clearing))

    def source_ready(self):
        r = self.receipt
        return bool(r is not None and self.source_enabled and not self.settled
                    and self.frame is r.frame and self.steps == r.step
                    and tuple(self.world.bar) == r.bar and self.phone.stream is r.stream
                    and self.history_key() == r.history and self.rolling(allow_tail=True)
                    and self.review_mode == "off" and self.world.held is None
                    and not self.world.buried and len(self.taken) < r.limit)

    def closing_row(self):
        """A tiny, fully visible board can still contain a certified prefix."""
        remaining = self.frame.faces
        if (not 2 <= len(remaining) <= 4 or self.used or self.pile_cells or self.dims or self.eye.fog
                or self.world.held is not None or self.world.buried or self.frame.loose
                or not all(o.whole and o.sure and o.fit>=3.1 and o.kind>=0 for o in remaining)):
            return False
        kinds = [*self.world.bar, *(o.kind for o in remaining)]
        return all(k>=0 and kinds.count(k)%3==0 for k in set(kinds))

    def closing_line(self, sit, faces, answer):
        n = len(self.frame.faces)
        return (self.source_enabled and self.closing_row() and self.rolling(allow_tail=True)
                and not sit.hidden and not sit.mixed and not sit.fog and sit.held<0 and not any(sit.out)
                and len(faces)==len(sit.tiles)==answer.left==len(answer.line)==n
                and bool(answer.options) and answer.options[0].route_moves==0
                and all(type(i) is int for i in answer.line) and set(answer.line)==set(range(n))
                and all(t.lit and t.kind==f.kind and not t.pile and t.x<1000
                        and (t.x,t.y)==self.eye.cell(f) and any(f is o for o in self.frame.faces)
                        for t,f in zip(sit.tiles,faces))
                and bounded_group(sit.bar,[faces[i].kind for i in answer.line]))

    def source_head(self, sit, faces, answer):
        # The planner, stack review and slot guard retain their original
        # ordering. A rescue, replacement or blind draw first reconciles.
        if (not answer.options or not answer.line or sit.held >= 0 or any(sit.out)
                or sit.bar != self.world.bar
                or len(self.frame.faces)<=4 and not self.closing_line(sit,faces,answer)):
            return False
        i = answer.line[0]
        if type(i) is not int or not 0 <= i < min(len(faces),len(sit.tiles)):
            return False
        f, t = faces[i], sit.tiles[i]
        return (t.lit and t.x < 1000 and t.kind == f.kind
                and (t.pile>0) == (self.eye.cell(f) in self.pile_cells)
                and self.eye.cell(f) == (t.x,t.y) and any(o is f for o in self.frame.faces)
                and self.postable(f,False) and safe_window(sit.bar,[],[f.kind]))

    def postable(self, f, loose):
        return self.ordinary(f,loose) or (not loose and self.eye.cell(f) in self.pile_cells
            and f.kind>=0 and f.whole and f.sure and f.fit>=3.0 and self.lit(f) and self.room(f))

    def shifted_top(self, f, clear, a, b):
        # A stack must show the next tile at the exact adjacent grid point,
        # not a flying copy or a different pile. Never queue the hidden card.
        x,y = self.eye.cell(f)
        candidates = [o for o in clear.faces if near(f,o,.30)]
        if len(candidates)!=1:
            return False
        o = candidates[0]
        u,v = self.eye.cell(o)
        return (abs(x-u)==1 and y==v and o.kind>=0 and o.kind!=f.kind
                and o.whole and o.sure and o.fit>=3.0 and not among(o,self.frame.faces)
                and all(any(among(o,[t]) and t.sure and t.whole and t.fit>=3.0
                            for t in view.faces) and self.still(self.canvas,img,self.inside(o),.004)
                        for _,_,_,img,view in (a,b)))

    def compatible_row(self, now):
        # Missing, moving, reordering and still visible cleared cards are
        # normal. A clearly identified impossible card is a veto.
        seen = [o.kind for o in now.bar if o.sure and o.kind >= 0]
        if not self.slots.hits:
            return False
        possible = list(self.slots.hits[0][2]) + [k for _,k,_ in self.slots.hits]
        return all(seen.count(k) <= possible.count(k) for k in set(seen))

    def source_held(self, reason):
        if self.trace:
            self.trace.event("source_held", reason=reason, depth=len(self.taken))
        if (reason in ("reserve","covered") and self.source_anchor
                and self.hurried+1 < 9 and len(self.taken) < self.observation_limit()):
            return reason

    def observation_limit(self):
        # Keep a short physical reconciliation interval on uncertain boards.
        # The complete, item-free solver line still has an eight-group cap.
        return 24 if self.known_route else 14

    def moving_only(self, previous, current):
        from tray_motion import moving_only
        if (previous is None or self.used or self.frame.loose or self.world.buried
                or self.recalled or self.world.held is not None or not self.local_checks()):
            return False
        return moving_only(previous,current,self.taken,self.eye.rail)

    def on_source_left(self, clicked, origins, clear, old, img):
        """watch() already verified stable changed quadrants and all reveals.
        Bind those checks to two ordered post-release raw frames. A mouse-up
        or a single moving crop alone never counts as an accepted input.
        """
        if not self.source_anchor or len(origins)<2 or not self.local_checks():
            return self.source_held("anchor" if not self.source_anchor else "stream")
        stream, step, frame, bar, prior, group = self.source_anchor
        a,b = origins[-2], origins[-1]
        if (not clicked or step != self.steps or frame is not self.frame
                or tuple(self.world.bar) != bar or len(self.pending) != len(clicked)
                or len(self.hits) != len(clicked) or len(self.looks) != len(clicked)
                or len(self.taken) != prior + len(clicked) or len(group) != len(clicked)
                or a[3] is not old or b[3] is not img or a[1] is not stream or b[1] is not stream
                or stream is not self.phone.stream or not 0 < a[2] < b[2] == stream.token
                or not self.tapped < a[0] < b[0] == self.at
                or b[0]-a[0]>.12 or not self.different(old,img,0)
                or any(loose or not f.sure or f.kind < 0
                       or self.pending[i][0] is not f or self.pending[i][1]
                       or self.taken[prior+i] is not f or group[i][0] is not f
                       or (f.kind,f.center) != group[i][1:] or among(f,clear.faces)
                       for i,(f,loose) in enumerate(clicked))
                or clear.loose or not clear.faces or any(not f.sure or f.kind<0 for f in clear.faces)):
            return self.source_held("history")
        tops = [f for f,_ in clicked if self.eye.cell(f) in self.pile_cells]
        if tops and (len(clicked)!=1 or not self.shifted_top(tops[0],clear,a,b)):
            return self.source_held("pile")
        untouched = [o for o in frame.faces if all(o is not f for f,_ in clicked)]
        if any(not among(o,clear.faces) for o in untouched):
            return self.source_held("missing")
        if a[4].loose or b[4].loose:
            if not self.moving_only(a,b):
                return self.source_held("reserve")
            if self.trace:
                self.trace.event("moving_only")
        for _,_,_,raw,now in (a,b):
            if (not buttons(raw) or not lit_playfield(raw)
                    or (self.board_header and not self.board_header.matches(raw,stage))):
                return self.source_held("board")
            if not self.compatible_row(now):
                return self.source_held("tray")
            if self.covered_up(raw) and not self.only_tray(raw):
                return self.source_held("covered")
            if any(among(f,now.faces) for f,_ in clicked):
                return self.source_held("origin")
        self.motion_sample = b
        self.source_proof = SourceReceipt(stream, b[2], step+len(clicked), clear,
                                          tuple(bar), self.history_key(),self.observation_limit())

    def accept(self, img, went, verdict="点中", after=None):
        r = self.source_proof
        if self.source_enabled and self.source_unchecked and verdict == "有出入":
            self.source_enabled = False
            if self.trace:
                self.trace.event("source_disagreement")
        self.source_proof = self.source_anchor = self.receipt = None
        post = (r is not None and verdict == "看清" and img is self.canvas and self.confirmed_canvas
                and self.confirmed_canvas[2] is r.frame and r.step == self.steps+len(went)
                and len(went) == len(self.pending) and r.bar == tuple(self.world.bar)
                and all(f is p and not loose and not out for (f,loose),(p,out) in zip(went,self.pending)))
        # tick() applies each accepted card exactly once, in contact order.
        super().accept(img, went, verdict, after)
        if (post and self.frame is r.frame and r.step == self.steps and r.stream is self.phone.stream
                and self.history_key() == r.history
                and flight_history(self.slots.hits,self.taken,self.world.bar,self.clearing)):
            self.receipt = replace(r,bar=tuple(self.world.bar))
            self.source_unchecked = True
            if self.trace and self.source_ready():
                self.trace.event("source_accepted", count=len(went), slots=len(self.world.bar),
                                 clears=len(self.clearing), depth=len(self.taken))

    def agree(self, img, now):
        # tick() replaces the frame on every acceptance. A later physical
        # reading must still reconcile all previous logical acceptances,
        # even across intervening observations without a dispatch receipt.
        if (self.source_enabled and self.source_unchecked
                and sorted(self.world.bar)!=sorted(o.kind for o in now.bar)):
            self.source_enabled = False
            if self.trace:
                self.trace.event("source_disagreement")
        self.source_unchecked = False
        self.receipt = self.source_anchor = self.source_proof = self.source_plan = None
        self.motion_sample = None
        super().agree(img,now)

    def read_posted(self, f, loose):
        r = self.dispatch_receipt
        started = self.phone.clock()
        deadline = started+.26
        token = r.token
        prior = self.motion_sample
        reason = "frame"
        incoming_at = None
        for attempt in range(13):
            if (self.phone.clock()>=deadline or self.receipt is not r or not self.source_ready()
                    or not self.postable(f,loose)):
                if self.phone.clock()<deadline:
                    reason = "history"
                break
            sample = self.timed("capture", self.phone.sample_tile, wait_ms=20)
            if (sample is None or sample.stream is not r.stream or sample.token <= token
                    or not self.phone.usable(sample,latest=False,limit=24)):
                continue
            token, img = sample.token, sample.img
            self.check_identity(img)
            if not buttons(img) or not lit_playfield(img):
                reason = "board"
                break
            now = self.timed("vision", self.eye.look, img, learn=False)
            if not self.compatible_row(now):
                reason = "tray"
                break
            current = (sample.at,sample.stream,sample.token,img,now)
            if self.incoming(f,self.upstream(f,sample.at),now):
                reason = "crossing"
                incoming_at = sample.at
                prior = current
                continue
            if incoming_at is not None and sample.at-incoming_at<.065:
                prior = current
                continue
            if now.loose and not self.moving_only(prior,current):
                reason = "reserve"
                prior = current
                continue
            target = replace(f)
            if self.covered_up(img) and not self.only_tray(img):
                reason = "covered"
                continue
            if (not any(o.sure and among(f,[o]) for o in now.faces)
                    or not self.still(self.canvas,img,self.inside(f),.002)
                    or self.eye._name(img,target) != f.kind or not target.sure
                    or not (self.eye.clean(img,target) or self.eye.confirmed_tip(img,target))):
                reason = "target"
                continue
            if not self.phone.usable(sample,latest=False,limit=28):
                reason = "stale"
                continue
            self.phone.use_tile(sample)
            self.record_frame(img, self.phone.clock(), sample.duration, phase="source_live")
            self.tray_sample(img,now.bar)
            if attempt and self.trace:
                self.trace.event("source_retry", reason=reason, reads=attempt+1,
                                 elapsed_ms_wait=round(1000*(self.phone.clock()-started),2))
            return img,now,sample
        if self.trace:
            self.trace.event("source_recheck",reason=reason)
        return self.shoot(), Frame([],[]), None

    def window(self):
        if self.source_ready():
            return list(self.world.bar), []
        if self.settled:
            return (list(self.world.bar), []) if not self.slots.hits and not self.clearing and not self.taken else None
        return flight_history(self.slots.hits, self.taken, self.world.bar, self.clearing)

    def rolling(self, *, allow_tail=False):
        return (self.chain_enabled and self.short_taps and self.local_checks() and not self.used
                and not self.balked and not self.pending and not self.guard_next
                and not self.slow("一口气") and not self.slow("接着点")
                and self.hurried < 9 and (len(self.frame.faces)>4 or allow_tail and self.closing_row())
                and (not any(self.brisk) or (self.recovered_stream is self.phone.stream
                     and self.recovered_stream is not None and sum(self.brisk)==1))
                and all(f.sure and f.kind >= 0 for f in self.frame.faces))

    def cool_down(self, verdict):
        self.recovered_stream = None
        super().cool_down(verdict)

    def recover_taps(self, verdict, clicked, went, expected):
        prior = self.recovery_left
        super().recover_taps(verdict,clicked,went,expected)
        if prior and self.recovery_left==0 and self.short_taps and self.local_checks():
            # Keep the loss history and the longer pulse. Two actual
            # successful reconciliations can restore source observations.
            self.recovered_stream = self.phone.stream

    def debris_release(self, last, old, previous, now, img, stamp):
        """A witnessed tail set can vanish before its particles fade.

        All survivors must be independently read and stationary twice. This
        path cannot infer any missing identity, move a tile, or issue a tap.
        """
        if (not self.landing_frame or not self.empty_tray or len(self.clearing)!=1
                or self.settled or not self.rolling() or not self.live() or not self.window()
                or self.empty_tray[:2] != (img.shape,self.eye.rail) or old.shape != img.shape
                or last.loose or now.loose or self.slots.hold is not None):
            return False
        landing, seen, before = self.landing_frame
        bar, (kind,since) = self.world.bar,self.clearing[0]
        if (not seen or self.last_landing != landing or landing != (kind,since,bar)
                or seen[0] is not self.phone.stream or stamp[0] is not seen[0] or previous[0] is not seen[0]
                or not seen[1] < previous[1] < stamp[1] or kind in bar or len(bar) not in (3,4)
                or before != (*bar,kind,kind,kind)
                or [f.kind for f in last.bar]!=bar or [f.kind for f in now.bar]!=bar
                or not self.aligned(last.bar,img.shape[1]) or not self.aligned(now.bar,img.shape[1])
                or not self.same(last,now) or not self.same(self.frame,now,bar=False)
                or not all(f.sure and f.kind>=0 for f in (*last.faces,*now.faces))
                or any(among(t,now.faces) for t in self.taken)):
            return False
        from tray_motion import tail_breakup
        if (not tail_breakup(old,img,self.eye.rail,len(bar),self.empty_tray[2])
                or not self.still(old,img,np.s_[self.field(img).start:int(self.eye.rail[0])])
                or not all(self.still(old,img,self.inside(f)) for f in now.bar)
                or not lit_playfield(img) or not buttons(img)):
            return False
        self.check_identity(img)
        return True

    def read_shift(self, img, tray, prior):
        """An interior clear can leave three moving patches over a settled row.

        Only after seeing the original complete row. Read the shifted icons
        independently on two consecutive raw frames. Never feed an uncertain
        read to the planner or add particle-covered pixels to the album.
        """
        stamp = self.stream_stamp()
        if (not stamp or stamp[0] is not self.phone.stream or not self.landing_frame
                or not self.empty_tray or self.empty_tray[:2] != (img.shape,self.eye.rail)
                or self.settled or len(self.clearing)!=1 or self.slots.hold is not None
                or not self.rolling() or not self.window() or not self.live()):
            return None, None
        landing, seen, before = self.landing_frame
        bar, (kind,since) = self.world.bar,self.clearing[0]
        if (not seen or seen[0] is not stamp[0] or stamp[1]<=seen[1]
                or landing!=self.last_landing or landing!=(kind,since,bar)
                or kind in bar or kind not in before or len(bar) not in (3,4)
                or len(tray)!=len(bar) or not any(f.kind==-1 for f in tray)):
            return None, None
        start = before.index(kind)
        if start>=len(bar) or before!=(*bar[:start],kind,kind,kind,*bar[start:]):
            return None, None
        from tray_motion import shifted_row, synchronous_fragments
        row = self.timed("tray", shifted_row, img,self.eye,tray,start,self.empty_tray[2])
        if (not row or [o.kind for o in row]!=bar or not self.aligned(row,img.shape[1])
                or not lit_playfield(img) or not buttons(img)):
            return None, None
        full = self.timed("vision", self.eye.look, img, learn=False)
        if (full.loose or not self.same(self.frame,full,bar=False)
                or not all(f.sure and f.kind>=0 for f in full.faces)
                or any(among(t,full.faces) for t in self.taken)
                or not self.same(Frame([],tray),Frame([],full.bar))):
            return None, None
        self.check_identity(img)
        result = Frame(full.faces,row)
        if prior is not None:
            history, token, old, last = prior
            if (history is self.landing_frame and token[0] is stamp[0] and seen[1]<token[1]<stamp[1]
                    and self.same(last,result)
                    and self.still(old,img,np.s_[self.field(img).start:int(self.eye.rail[0])])
                    and synchronous_fragments(old,img,self.eye.rail,start)):
                return result, None
        return None, (self.landing_frame,stamp,img,result)

    def continue_clear(self, sit, faces, answer):
        # One outstanding triple and three ordinary cards leave room only
        # for a guaranteed matching seventh. Never replace a solver choice.
        self.crossing = None
        if (len(sit.bar) != 3 or len(self.clearing) != 1 or self.settled
                or not self.rolling() or sit.held >= 0 or any(sit.out)
                or not answer.options or not answer.line or sit.bar != self.world.bar):
            return False
        i = answer.line[0]
        if type(i) is not int or not 0 <= i < min(len(faces), len(sit.tiles)):
            return False
        f, t = faces[i], sit.tiles[i]
        history = self.window()
        if (not history or not t.lit or t.pile > 0 or t.x >= 1000 or t.kind != f.kind
                or self.eye.cell(f) != (t.x,t.y) or not self.ordinary(f,False)
                or not any(o is f for o in self.frame.faces)
                or sit.bar.count(f.kind) != 2 or not safe_window(*history, [f.kind])):
            return False
        self.crossing = (self.frame, self.steps, f, f.kind, f.center)
        return True

    def crossing_ok(self, f):
        if not self.crossing or not self.rolling():
            return False
        frame, step, actual, kind, center = self.crossing
        history = self.window()
        return (frame is self.frame and self.steps == step and f is actual
                and kind == f.kind and center == f.center and history is not None
                and len(self.clearing) == 1 and len(self.world.bar) == 3
                and self.world.bar.count(kind) == 2 and self.ordinary(f,False)
                and safe_window(*history, [kind]))

    def through_clear(self, f):
        # Fresh full-frame recognition is required even when the animated
        # tray itself cannot be read. Nothing is sent from a cached target.
        sample = self.timed("capture", self.phone.sample_tile, wait_ms=19)
        if sample is None or not self.phone.usable(sample, latest=False, limit=24):
            return None
        img = sample.img
        now = self.timed("vision", self.eye.look, img, learn=False)
        target = replace(f)
        if (not buttons(img) or not self.still(self.canvas, img, self.inside(f), .002)
                or not any(o.sure and among(f,[o]) for o in now.faces)
                or self.eye._name(img,target) != f.kind or not target.sure
                or not (self.eye.clean(img,target) or self.eye.confirmed_tip(img,target))
                or not self.phone.usable(sample, latest=False, limit=28)):
            return None
        if self.crossing:
            # The algebraic bound is necessary but not sufficient. Check
            # the existing pair on this exact post-release frame as well.
            seen = [o.kind for o in now.bar]
            if (not self.crossing_ok(f) or now.loose or seen.count(f.kind) != 2
                    or not self.aligned(now.bar,img.shape[1])
                    or self.missing(self.frame, [], now)
                    or any(not o.sure or not among(o,self.frame.faces) for o in now.faces)):
                return None
            base, flying = self.window()
            physical = base + flying
            if any(seen.count(k) > physical.count(k) for k in set(seen)):
                return None
        self.phone.use_tile(sample)
        return self.record_frame(img,self.phone.clock(),sample.duration,phase="through_clear"), now, sample


    def wait_for_set(self, sit, faces, answer):
        """Move an unavoidable receipt before an already visible set.

        An unrelated earlier flight can make a seven-card prefix unsafe.
        Confirm it first, then leave selection and execution to the normal
        stack review, slot guard and per-press checks. This never issues a tap.
        """
        if (self.settled or self.clearing or not self.rolling()
                or not answer.options or not answer.line or self.item_replanned
                or sit.held>=0 or any(sit.out) or sit.bar!=self.world.bar):
            return False
        need = 7-len(sit.bar)
        history = self.window()
        if not history or need not in (2,3) or need>min(self.rhythm.cap,self.chain_limit):
            return False
        head = answer.line[0]
        if type(head) is not int or not 0<=head<min(len(faces),len(sit.tiles)):
            return False
        kind = faces[head].kind
        if (sit.bar.count(kind)+need!=3 or safe_window(*history,[kind]*need)
                or not safe_window(sit.bar,[],[kind]*need)):
            return False
        ids = []
        def visible(i):
            if type(i) is not int or not 0<=i<min(len(faces),len(sit.tiles)):
                return False
            f,t = faces[i],sit.tiles[i]
            return (t.lit and t.x<1000 and t.pile<=0 and f.sure and f.kind==kind==t.kind
                    and any(o is f for o in self.frame.faces) and self.eye.cell(f)==(t.x,t.y)
                    and (t.x,t.y) not in self.pile_cells and not any(near(f,faces[j],1.) for j in ids))
        for i in answer.line[:need]:
            if not visible(i):
                return False
            ids.append(i)
        if len(ids)<need:
            if (answer.options[0].route_moves>=0 or
                    any(o.tile==head and o.route_moves>=0 for o in answer.options)):
                return False
            # A single head may unlock a different pair already in the tray.
            # Preserve the ordinary opportunity to read that reveal and replan.
            at = self.eye.cell(faces[head])
            others = {self.eye.cell(o) for o in self.frame.faces} - {at}
            if any(d.kind<0 or (d.kind!=kind and sit.bar.count(d.kind)==2)
                   for d in self.opened(others,[at])):
                return False
            for o in answer.options:
                if visible(o.tile):
                    ids.append(o.tile)
                if len(ids)==need:
                    break
        if len(ids)!=need:
            return False
        self.bridge = self.bridge_target = None
        if self.trace:
            self.trace.event("set_wait", length=need, explicit=len(answer.line)>=need)
        return True

    def overlap_fifth(self, sit):
        self.bridge = self.bridge_target = None
        if (not self.chain_enabled or len(sit.bar) not in (5,6) or self.settled or self.clearing
                or self.pending or self.used or sit.held >= 0 or any(sit.out)
                or self.balked or not self.short_taps or self.slow("接着点")
                or not self.local_checks() or sit.bar != self.world.bar
                or self.slow("一口气") or any(self.brisk)
                or len(self.frame.faces) <= 4 or self.hurried >= 9
                or not all(o.sure and o.kind >= 0 for o in self.frame.faces)):
            return False
        bridge = FlightBridge.from_hits(self.slots.hits, self.taken, sit.bar)
        if (not bridge or not any(t.lit and t.kind in sit.bar and t.x < 1000 and t.pile <= 0
                                  for t in sit.tiles)):
            return False
        self.bridge = bridge
        return True

    def bridge_head(self, sit, faces, answer):
        # Do not skip the normal confirmation when the actual solver
        # head cannot take this path. In particular a no-move answer
        # must never enter item evaluation with unsettled tiles.
        i = answer.line[0] if answer.line else None
        if (answer.options and type(i) is int and 0 <= i < min(len(sit.tiles),len(faces))
                and self.bridge and sit.tiles[i].lit and sit.tiles[i].pile <= 0
                and sit.tiles[i].x < 1000 and faces[i].kind == sit.tiles[i].kind
                and self.eye.cell(faces[i]) == (sit.tiles[i].x,sit.tiles[i].y)
                and any(faces[i] is face for face in self.frame.faces)
                and self.ordinary(faces[i],False) and self.bridge.permits(faces[i].kind)
                and not any(near(faces[i],old,1.) for old in self.taken)):
            return True
        self.bridge = None
        return False

    def bridge_edge(self, img, f):
        # As for the second tap in an ordinary chain, a taper needs the
        # learned icon AND an unchanged second view. Never approve a blur.
        return (self.eye.clean(img, replace(f)) or
                (self.eye.confirmed_tip(img,f) and self.eye.confirmed_tip(self.canvas,f)
                 and self.still(self.canvas,img,self.inside(f),.002)))

    def read_bridge(self, f):
        """Watch a transient occlusion, never replay a press or splice frames."""
        stream, bridge = self.phone.stream, self.bridge
        frame, step, center, kind = self.frame, self.steps, f.center, f.kind
        start, token, rejected = self.phone.clock(), None, None

        def expired():
            return (self.phone.clock()-start >= .30 or not self.local_checks()
                    or self.phone.stream is not stream or self.bridge is not bridge
                    or self.frame is not frame or self.steps != step or f.center != center
                    or f.kind != kind or not self.guard_next or self.pending or self.used
                    or self.settled or self.clearing or not self.ordinary(f,False)
                    or not any(o is f for o in frame.faces)
                    or bridge != FlightBridge.from_hits(self.slots.hits,self.taken,self.world.bar))

        for attempt in range(18):
            if expired():
                break
            sample = self.timed("capture", self.phone.sample_tile, wait_ms=18)
            if (sample is None or sample.stream is not stream or not self.phone.usable(sample)
                    or token is not None and sample.token <= token):
                break
            token = sample.token
            img = sample.img
            self.check_identity(img)
            now = self.timed("vision", self.eye.look, img, learn=False)
            if (not lit_playfield(img) or not buttons(img)
                    or not among(f,[o for o in now.faces if o.sure])
                    or not self.still(self.canvas,img,self.inside(f),.05)
                    or not self.bridge_edge(img,f) or self.covered_up(img)):
                break
            ok = self.bridge_check(img,now,f)
            if expired() or not self.phone.usable(sample, latest=False, limit=28):
                break
            self.phone.use_tile(sample)
            self.record_frame(img,self.phone.clock(),sample.duration,
                              phase="bridge_live" if ok else "bridge_wait")
            if ok:
                if expired():
                    break
                if attempt and self.trace:
                    self.trace.event("bridge_retry", reads=attempt+1,
                                     wait_ms=round(1000*(self.phone.clock()-start),2))
                return img,now,sample  # press rechecks everything, including age and focus
            rejected = img
            # Only tolerate occlusion while waiting. Foreign cards, a
            # changed base order or a newly exposed face require a replan.
            row = [o.kind for o in now.bar]
            extras = [*now.loose, *(o for o in now.faces if o.sure and o.kind >= 0
                                     and not among(o,frame.faces))]
            if (not bridge.observed(row) and not bridge.obscured(row)
                    or len(extras)>len(bridge.moving)
                    or any(o.sure and o.kind >= 0 and o.kind not in bridge.moving for o in extras)
                    or self.phone.clock()-start >= .30):
                break
        # An empty recognition result is a veto. Never click or learn
        # from it. The caller reconciles using fresh full readings.
        if rejected is not None:
            return rejected, Frame([], []), None
        return self.shoot(), Frame([], []), None

    def bridge_check(self, img, now, f):
        if self.bridge is None:
            return True
        # This comes from the live post-release image, not the stitched board.
        observed = [o.kind for o in now.bar]
        return (self.guard_next and self.local_checks() and not self.clearing
                and self.bridge == FlightBridge.from_hits(self.slots.hits,self.taken,self.world.bar)
                and self.bridge.permits(f.kind) and self.bridge.observed(observed)
                and self.aligned(now.bar, img.shape[1]) and not now.loose
                and self.same(self.frame,now,bar=False) and among(f,now.faces)
                and all(o.sure and o.kind >= 0 for o in now.faces)
                and not any(among(old,now.faces) or near(f,old,1.) for old in self.taken)
                and self.bridge_edge(img,f) and buttons(img))

    def feedback(self, sent, accepted, verdict):
        changed = self.rhythm.feedback(self.requested, sent, accepted, verdict)
        if self.trace:
            self.trace.event("tempo", requested=self.requested, sent=sent,
                             matched=accepted, cap=self.rhythm.cap, adjusted=changed,
                             verdict=verdict)
        self.requested = 1
        self.bridge = self.bridge_target = self.crossing = None

    def burst(self, line, final):
        if (not final and self.linked and len(line)==len(self.linked)
                and self.extended_prefix and self.proven_prefix(line)
                and all(f is self.linked[j][0] for j,(f,_) in enumerate(line))):
            return len(line)
        # Equal independent faces can occupy at most six slots, including
        # every possible missed tap. No reliance on when either triple fades.
        if (not final and line and self.chain_enabled and not self.used
                and self.short_taps and (self.source_ready() or self.settled and not self.clearing)
                and not self.slow("一口气") and not self.slow("接着点")
                and 3 < len(line)+len(self.world.bar) <= 6
                and len(line) <= min(self.chain_limit, self.rhythm.cap)
                and self.local_checks()
                and all(k == line[0][0].kind for k in self.world.bar)
                and all(not loose and f.kind == line[0][0].kind and f.sure and self.lit(f)
                        and self.eye.cell(f) not in self.pile_cells
                        and not any(near(f,prior,1.) for prior,_ in line[:j])
                        for j,(f,loose) in enumerate(line))):
            return len(line)
        n = super().burst(line,final)
        if (final or n == len(line) or len(line) != n+1 or not self.rolling()
                or len(line) > min(self.rhythm.cap, self.chain_limit)
                or len(self.world.bar)+3*len(self.crowding())+len(line) != 7):
            return n
        history = self.window()
        if (history and safe_window(*history, [f.kind for f,_ in line])
                and all(not loose and self.ordinary_without_capacity(f)
                        and not any(near(f,prior,1.) for prior,_ in line[:j])
                        for j,(f,loose) in enumerate(line))):
            return len(line)
        return n

    def ordinary_without_capacity(self, f):
        return (f.sure and f.kind >= 0 and self.lit(f) and self.eye.cell(f) not in self.pile_cells
                and f.kind not in self.crowding())

    extended_prefix = False

    def proven_prefix(self, group):
        return (self.source_enabled and self.rolling() and not self.item_replanned
                and len(group)<=min(self.chain_limit,self.rhythm.cap)
                and (self.source_ready() or self.settled and self.window() is not None)
                and bounded_group(self.world.bar,[f.kind for f,_ in group])
                and all(not loose and self.ordinary(f,False)
                        and any(f is o for o in self.frame.faces)
                        and not any(near(f,g,1.) for g,_ in group[:j])
                        for j,(f,loose) in enumerate(group)))


    def guarded_line(self, answer, faces, sit):
        self.linked = ()
        self.extended_prefix = False
        self.known_route = False
        self.link_window = None
        self.complete_sets = False
        result = super().guarded_line(answer, faces, sit)
        line, best, status = result
        self.requested = 1
        self.source_plan = None
        if self.source_ready():
            if (not line or status != "keep" or self.item_replanned
                    or not self.source_head(sit, faces, answer)):
                return [], None, "review" if status == "review" else "defer"
            f = line[0][0]
            self.source_plan = self.receipt, f, f.kind, f.center
        if self.crossing is not None:
            if (self.item_replanned or status != "keep" or len(line) != 1
                    or line[0][1] or not self.crossing_ok(line[0][0])):
                self.crossing = None
                return [], None, "defer"
            return result
        if self.bridge is not None:
            # Only a confirmed ordinary head can cross this observation.
            # All other choices first reconcile, then solve again.
            if (not self.guard_next or self.item_replanned or status != "keep" or len(line) != 1 or
                    not self.ordinary(*line[0]) or not self.bridge.permits(line[0][0].kind)):
                self.bridge = self.bridge_target = None
                self.guard_next = False
                return [], None, "defer"
            f = line[0][0]
            self.bridge_target = (self.frame, self.steps, f, f.kind, f.center, self.phone.stream)
        closing = (len(self.frame.faces)<=4 and self.closing_line(sit,faces,answer)
                   and (self.source_ready() or self.settled and self.window() is not None))
        if (not self.chain_enabled or self.item_replanned or status != "keep" or len(line) != 1
                or not self.short_taps or not self.local_checks()
                or self.pending or self.balked or self.guard_next or self.recovery_left
                or self.slow("一口气") or self.slow("接着点") or self.hurried >= 9
                or sit.held >= 0 or any(sit.out) or (len(self.frame.faces) <= 4 and not closing)
                or len(sit.bar) >= 6):
            return result
        history = self.window()
        if len(sit.bar) >= 4 and not self.settled and (not history or not self.rolling()):
            return result
        occupied = len(sit.bar) + 3 * len(self.crowding())
        held = set(self.crowding())
        if occupied >= 6:
            return result
        limit = min(self.chain_limit, self.rhythm.cap)
        if closing:
            # Never include the last target. Its independent image and
            # transition checks remain mandatory, including on stage one.
            limit = min(limit,len(self.frame.faces)-1)
        view = replace(sit, tiles=list(sit.tiles), bar=list(sit.bar))
        ids, group = [], []

        def eligible(i, other=()):
            if type(i) is not int or not 0 <= i < min(len(faces),len(view.tiles)):
                return False
            t, f = view.tiles[i], faces[i]
            return (t.lit and t.x < 1000 and t.pile <= 0 and f.sure and f.kind >= 0
                    and f.kind not in held and f.kind == t.kind
                    and any(f is orig for orig in self.frame.faces)
                    and self.eye.cell(f) == (t.x,t.y) and (t.x,t.y) not in self.pile_cells
                    and not any(near(f,faces[j],1.) for j in (*ids,*other)))

        def add(i, *, original=False):
            if len(group) >= limit or not eligible(i):
                return False
            if group:
                choice = self.slot_guard.advise(view, answer, i)
                if choice.status != "keep" or choice.pick != i:
                    return False
            f = faces[i]
            candidate = group + [(f,False)]
            peak = occupied + len(candidate)
            if peak == 6 and len(set(sit.bar + [o.kind for o,_ in candidate])) == 6:
                return False
            # Only the solver's actual line may use this broader proof.
            # It may never justify adding an unrequested target to that line.
            if original and peak>=7 and self.proven_prefix(candidate):
                self.extended_prefix = True
            else:
                if history and not safe_window(*history, [o.kind for o,_ in candidate]):
                    return False
                if peak >= 7 and not self.matching_finish(candidate):
                    if not history or peak > 7 or not self.rolling():
                        return False
                if self.burst(candidate,False) != len(candidate):
                    return False
            ids.append(i)
            group.append((f,False))
            view.tiles[i] = replace(view.tiles[i],lit=False)
            view.bar = solver.push(view.bar,f.kind)
            return True

        # Never override a multi-step route with a different order. Do not
        # skip a rejected ID to execute a later step of that route.
        for i in answer.line[:self.chain_limit]:
            if not add(i,original=True):
                break
        if not group or group[0][0] is not line[0][0]:
            return result
        prefix = len(group)
        fixed = best.route_moves >= 0 or answer.options[0].route_moves >= 0
        if prefix == len(answer.line) and not fixed and not self.used:
            # Extend only by *whole* sets already on the board. No hidden
            # tiles, imagined refill, changed root pick or extra blind draws.
            ranked = list(dict.fromkeys(o.tile for o in answer.options))
            def finish(kind):
                need = 3 - view.bar.count(kind) if kind is not None else 3
                if len(group)+need > limit or occupied+len(group)+need > 7:
                    return False
                for extra in projected_sets(sit, ids, ranked, eligible, kind, need):
                    rail = None
                    if self.eye.rail and self.canvas is not None:
                        top,pitch = self.eye.rail
                        rail = (self.canvas.shape[1]/2,top+.63*pitch,pitch)
                    extra = order_extras(faces,ids,extra,rail=rail,base=sit.bar)
                    old_bar, n = view.bar, len(group)
                    if all(add(j) for j in extra):
                        return True
                    for prior in ids[n:]:
                        view.tiles[prior] = sit.tiles[prior]
                    del ids[n:], group[n:]
                    view.bar = old_bar
                return False
            kind = group[0][0].kind
            if all(f.kind == kind for f,_ in group) and kind in view.bar:
                finish(kind)
            if ((self.source_ready() or self.settled and not self.clearing) and not view.bar
                    and len(sit.bar)+len(ids) == 3 and all(f.kind == kind for f,_ in group)):
                finish(None)
        if len(group) < 2:
            return result
        self.requested = len(group)
        if self.extended_prefix and self.trace:
            self.trace.event("bounded_group", count=len(group), before=len(sit.bar))
        self.linked = tuple((f, f.center, f.kind) for f,_ in group)
        self.link_frame = self.frame
        self.link_bar = tuple(sit.bar)
        self.link_step = self.steps
        self.link_window = self.window()
        self.complete_sets = all(f.kind not in view.bar for f,_ in group)
        self.known_route = (self.source_enabled and self.rolling(allow_tail=closing) and not self.used
                            and (self.source_ready() or self.settled and self.window() is not None)
                            and prefix==len(group) and answer.options[0].route_moves==0
                            and sit.hidden==0 and not sit.fog and not sit.mixed
                            and answer.left==len(sit.tiles)
                            and all(t.kind>=0 and t.pile==0 and t.x<1000 for t in sit.tiles))
        if self.trace:
            self.trace.event("field_chain", ids=ids, prefix=prefix, peak=occupied+len(ids),
                             complete=self.complete_sets, known_route=self.known_route, after=view.bar)
        return group, best, status


    def press(self, group, img):
        plan, self.source_plan = self.source_plan, None
        self.source_anchor = self.source_proof = self.dispatch_receipt = None
        if plan is not None or self.source_ready():
            if not plan or not group or not self.source_ready():
                return []
            receipt, f, kind, center = plan
            if (receipt is not self.receipt or group[0][0] is not f
                    or f.kind != kind or f.center != center
                    or any(not self.postable(t,loose) or (len(group)>1 and self.eye.cell(t) in self.pile_cells)
                           or not any(t is o for o in self.frame.faces)
                           for t,loose in group)
                    or not bounded_group(self.world.bar,[t.kind for t,_ in group])):
                return []
            self.dispatch_receipt = receipt
        if (self.slot_guard is not None and self.source_enabled and (self.dispatch_receipt or self.settled and self.window())
                and self.rolling(allow_tail=self.known_route) and not self.item_replanned
                and all(not loose and self.postable(f,False)
                        and any(f is o for o in self.frame.faces) for f,loose in group)):
            self.source_anchor = (self.phone.stream, self.steps, self.frame, tuple(self.world.bar),
                                  len(self.taken), tuple((f,f.kind,f.center) for f,_ in group))
        try:
            sent = self.press_checked(group, img)
            if self.source_anchor and 0<len(sent)<len(group):
                # A blocked tail never reached the phone. The sent prefix
                # still needs both post-release frames and exact identities.
                self.source_anchor = (*self.source_anchor[:-1], self.source_anchor[-1][:len(sent)])
            return sent
        finally:
            self.dispatch_receipt = None

    def press_checked(self, group, img):
        if self.slot_guard is None:
            return super().press(group, img)
        if self.bridge is not None:
            # A proof for one target is never valid for its neighbour,
            # even with the same symbol. Consume this plan only once.
            plan, self.bridge_target = self.bridge_target, None
            if not plan:
                return []
            frame, step, f, kind, center, stream = plan
            if (not self.guard_next or self.pending or self.settled or self.used or self.clearing
                    or self.frame is not frame or self.steps != step or self.phone.stream is not stream
                    or len(group) != 1 or group[0][1] or f is not group[0][0]
                    or f.kind != kind or f.center != center or not self.ordinary(f,False)
                    or not self.local_checks()):
                self.guard_next = False
                return []
        if self.crossing and (len(group) != 1 or group[0][1] or not self.crossing_ok(group[0][0])):
            return []
        plan, self.linked = self.linked, ()
        if not plan:
            return super().press(group, img) if len(group) == 1 else []
        if (len(group) > len(plan) or self.pending or self.link_frame is not self.frame
                or self.link_step != self.steps or self.link_bar != tuple(self.world.bar)
                or self.extended_prefix and not self.proven_prefix(group)
                or getattr(self,"link_window",None) is not None and self.link_window != self.window()
                or any(loose or f is not plan[i][0] or (f.center,f.kind) != plan[i][1:]
                       or not f.sure or not self.lit(f) or self.eye.cell(f) in self.pile_cells
                       for i,(f,loose) in enumerate(group))):
            return []
        if len(group) != len(plan) or not self.short_taps or not self.local_checks():
            return super().press(group[:1], img)
        self.linking = True
        old_pulse, old_mode = self.phone.compact_pulse, self.phone._tile_only
        self.phone._tile_only = True
        if (not any(self.brisk) and len(self.world.bar) < 4
                and all(t.whole and t.fit>=3.1 for t,_ in group)):
            self.phone.compact_pulse = (.024, .006)
        try:
            return super().press(group, img)
        finally:
            self.linking = False
            self.phone._tile_only = old_mode
            self.phone.compact_pulse = old_pulse

    def can_refresh(self, sample, f, loose):
        """Only a known, unsent first contact can renew its video sample."""
        if (not self.source_anchor or self.pending or self.balked or loose
                or self.bridge is not None or self.crossing or self.guard_next or self.item_replanned
                or not self.source_enabled or not self.rolling() or not self.ordinary(f,False)
                or not 0 <= self.phone.clock()-sample.at <= .24):
            return False
        stream,step,frame,bar,n,picks = self.source_anchor
        return (sample.stream is stream is self.phone.stream and step==self.steps
                and frame is self.frame and bar==tuple(self.world.bar)
                and len(self.taken)==n and bool(picks) and picks[0][0] is f
                and picks[0][1:]==(f.kind,f.center)
                and (self.settled and self.window() is not None
                     or self.dispatch_receipt is not None and self.source_ready()
                     and self.receipt is self.dispatch_receipt))

    def compact_target(self, f, sample, tight):
        # Use the normal single-tile pulse for a live, fully verified fifth
        # or sixth slot. Keep the ordinary long hold for independent reads,
        # recovery, piles, reserves, buttons and any in-flight bridge.
        return (not tight or (sample is not None and (self.settled or self.dispatch_receipt) and self.steps>=6
                and not self.used and not self.pending[1:] and not any(self.brisk)
                and self.bridge is None and not self.crossing and self.chain_enabled
                and not self.missed_single and not self.slow("接着点")))

    def only_tray(self,img):
        """A changing tray is not an overlay on the selectable board.

        Never subtract a predicted flight rectangle from a target. Inspect
        the untouched board, including all stack tops, in its own bounds.
        This is only a secondary check after the ordinary overlay veto.
        """
        if (not self.source_anchor or not self.source_enabled or not self.local_checks() or self.used
                or self.world.buried or self.world.held is not None or self.steps < 1
                or self.phone.stream is not self.source_anchor[0] or self.steps!=self.source_anchor[1]
                or self.source_anchor[2] is not self.frame or tuple(self.world.bar)!=self.source_anchor[3]
                or not 0 <= self.phone.clock()-self.tapped < 1.65 or img.shape!=self.canvas.shape):
            return False
        top,pitch=self.eye.rail
        bottom=round(top-.72*pitch)
        start=round(.16*len(img))
        if (not .70*len(img) <= top <= .86*len(img) or not 48<=pitch<=img.shape[1]/7
                or any(o.y<start or o.y+o.h>=bottom for o in self.frame.faces)
                or not self.still(self.canvas,img,np.s_[start:bottom],.045)
                or self.still(self.canvas,img,np.s_[bottom:round(top+1.2*pitch)],.09)):
            return False
        return True

    def anchored_target(self, f):
        """The group proof uses the logical row before this batch began.

        Once part of the group is sent, source_ready() cannot be used to
        authorize a *new* plan. Re-check the exact existing prefix, all
        possible drops, and the next face before a tray-only exception.
        """
        if not self.pending:
            return self.postable(f,False)
        if (not self.source_anchor or not self.linking or not (self.complete_sets or self.known_route)
                or any(out for _,out in self.pending) or self.item_replanned):
            return False
        stream,step,frame,bar,offset,targets = self.source_anchor
        actual = [o for o,_ in self.pending]+[f]
        return (self.phone.stream is stream and self.steps==step and frame is self.frame
                and bar==tuple(self.world.bar) and len(self.taken)==offset+len(self.pending)
                and len(actual)<=len(targets) and bounded_group(bar,[o.kind for o in actual])
                and all(o is targets[i][0] and (o.kind,o.center)==targets[i][1:]
                        and o.sure and o.kind>=0 and self.lit(o) and self.eye.cell(o) not in self.pile_cells
                        and (o is f or self.taken[offset+i] is o)
                        and not any(near(o,q,1.) for q in actual[:i])
                        for i,o in enumerate(actual)))

    def tray_effect(self, img, sample, f, loose):
        """The full-clear badge can hide the tray, never the board or target."""
        from tray_motion import empty_tray_badge
        if (sample is not None and sample.img is img and self.only_tray(img)
                and (self.settled or self.dispatch_receipt) and not loose
                and self.anchored_target(f) and any(f is o for o in self.frame.faces)
                and self.still(self.canvas,img,self.inside(f)) and buttons(img)):
            target = replace(f)
            if (self.eye._name(img,target)==f.kind and target.sure
                    and (self.eye.clean(img,target) or self.eye.confirmed_tip(img,target))
                    and self.phone.usable(sample,latest=False,limit=32)):
                if self.trace:
                    self.trace.event("tray_motion")
                return True
        if (loose or sample is None or not self.source_anchor or not self.linking
                or not self.complete_sets or not self.local_checks() or self.used
                or self.world.bar or not (self.settled or self.dispatch_receipt)
                or self.frame is not self.link_frame or self.link_step!=self.steps
                or not 1 <= len(self.pending) <= 2
                or not self.ordinary(f,False) or not any(f is o for o in self.frame.faces)
                or any(out or o.kind!=f.kind or near(o,f,1.) for o,out in self.pending)
                or not self.phone.usable(sample,latest=False,limit=28) or sample.img is not img
                or not empty_tray_badge(img,self.eye.rail)):
            return False
        top,pitch = self.eye.rail
        end = round(top-.72*pitch)
        if (any(o.y+o.h>=end for o in self.frame.faces)
                or not self.still(self.canvas,img,np.s_[round(.16*len(img)):end])
                or not self.still(self.canvas,img,self.inside(f))):
            return False
        full = self.timed("vision",self.eye.look,img,learn=False)
        if (full.loose or full.bar or len(full.faces)!=len(self.frame.faces)
                or any(not o.sure or not among(o,self.frame.faces) for o in full.faces)
                or self.missing(self.frame,[],full) or not buttons(img)
                or not self.phone.usable(sample,latest=False,limit=32)):
            return False
        if self.trace:
            self.trace.event("tray_effect")
        return True

    def tight_sample(self, f):
        """Briefly follow a bouncing tray without giving up a verified board.

        A partial tray just buys another read. The last sample has to pass
        the entire normal check itself. No splicing the tray onto an older
        target, no retries of a dispatched press.
        """
        stream = self.phone.stream
        before = self.phone.clock()
        token = None
        for attempt in range(8):
            if (self.phone.stream is not stream or self.phone.clock()-before >= .145
                    or not self.local_checks()):
                break
            sample = self.timed("capture", self.phone.sample_tile, wait_ms=17)
            if (sample is None or sample.stream is not stream or not self.phone.usable(sample)
                    or (token is not None and sample.token <= token)):
                break
            token = sample.token
            img = sample.img
            now = self.timed("vision", self.eye.look, img, learn=False)
            if (now.loose or not self.same(self.frame, now, bar=False)
                    or not all(o.sure and o.kind >= 0 for o in now.faces)
                    or not among(f,now.faces) or not buttons(img)
                    or not self.still(self.canvas,img,self.inside(f),.05)):
                break
            seen = [o.kind for o in now.bar]
            if seen == self.world.bar and self.aligned(now.bar, img.shape[1]):
                if not self.phone.usable(sample, latest=False, limit=28):
                    break
                self.phone.use_tile(sample)
                phase = "tight_retry" if attempt else "tight_live"
                self.record_frame(img, self.phone.clock(), sample.duration, phase=phase)
                if attempt and self.trace:
                    self.trace.event("tray_retry", reads=attempt+1, slots=len(seen),
                                     elapsed_ms_wait=round((self.phone.clock()-before)*1000,2))
                return img,now,sample
            if (self.phone.clock()-self.tapped > 1.2 or self.covered_up(img)
                    or not all(o.sure for o in now.bar)
                    or not (seen == self.world.bar or partial_tray(seen,self.world.bar))):
                break
        return None

    def recheck_independent(self, img, f, loose):
        """Piles, reserve and fallback reads keep an independent final image.

        A tightly bounded retry handles a transient hole in the tray without
        throwing out the decision. The first non-tray discrepancy invalidates
        the candidate. Never substitute a video crop for the required read.
        """
        started = self.phone.clock()
        for attempt in range(3):
            self.check_identity(img)
            now = self.timed("vision", self.eye.look, img, learn=False)
            seen = [o.kind for o in now.bar]
            if (not lit_playfield(img) or not buttons(img) or self.covered_up(img)
                    or not self.same(self.frame,now,bar=False)
                    or not all(o.sure and o.kind>=0 for o in (*now.faces,*now.loose,*now.bar))
                    or not among(f,now.loose if loose else now.faces)
                    or not self.still(self.canvas,img,self.inside(f),.05)):
                return img,Frame([],[]),None
            if seen == self.world.bar and self.aligned(now.bar,img.shape[1]):
                if attempt and self.trace:
                    self.trace.event("tray_retry", reads=attempt+1, slots=len(seen),
                                     independent=True, elapsed_ms_wait=round((self.phone.clock()-started)*1000,2))
                return img,now,None
            if ((seen != self.world.bar and not partial_tray(seen,self.world.bar))
                    or attempt==2 or self.phone.clock()-started>=.11):
                # A genuine row mismatch is reported as such by press().
                # A shifted complete row must also remain non-executable.
                return img,now if seen!=self.world.bar else Frame([],[]),None
            img = self.shoot()

    def upstream(self, f, stamp):
        # The latest several taps can still be crossing the board, even
        # across plan boundaries. Time only bounds the extra motion scan.
        if (not self.source_anchor or self.used or not self.source_enabled
                or len(self.slots.hits)!=len(self.taken)):
            return ()
        return tuple(t for t,(start,kind,_) in zip(self.taken[-8:],self.slots.hits[-8:])
                     if 0<=stamp-start<.70 and kind==t.kind and possible_pass(t,f)
                     and f.y-t.y<=(stamp-start+.11)*32*t.h)

    def incoming(self, f, sources, now):
        if not sources:
            return False
        return any(approaching(t,o,f) for o in (*now.loose,*now.faces)
                   if o.y<=f.y+.55*f.h and not among(o,self.frame.faces)
                   for t in sources)

    def lane_clear(self, f, prior, sample, sources):
        """Do not send directly into a preceding tile's downward path."""
        if (prior is None or prior.stream is not sample.stream or prior.token>=sample.token
                or not 0<sample.at-prior.at<=.10 or not self.different(prior.img,sample.img,0)):
            return False
        for img in (prior.img,sample.img):
            if (not self.still(self.canvas,img,self.inside(f),.002)
                    or any(self.still(self.canvas,img,self.inside(t),.15) for t in sources)):
                return False
        return all(self.still(prior.img,sample.img,self.inside(t),.035) for t in sources)

    def read_tile(self, f, loose):
        if not self.linking or not self.pending:
            if self.dispatch_receipt:
                return self.read_posted(f,loose)
            if self.bridge is not None and self.guard_next and not loose and self.local_checks():
                return self.read_bridge(f)
            if (self.crossing or (self.clearing and not loose and self.rolling()
                    and len(self.world.bar) < 5 and self.ordinary(f,loose))):
                read = self.through_clear(f)
                if read is not None:
                    return read
                if self.crossing:
                    return self.shoot(), Frame([], []), None
            # A new, fully read video frame replaces the extra synchronous
            # screenshot only when the real tray matches the prediction.
            if (not loose and 5 <= len(self.world.bar) <= 6 and self.settled
                    and not self.balked and not self.clearing and not self.guard_next
                    and self.local_checks() and self.ordinary(f, loose)):
                read = self.tight_sample(f)
                if read is not None:
                    return read
            img,now,sample = super().read_tile(f,loose)
            if (sample is None and now is None and self.require_board and self.slot_guard is not None
                    and self.paced and self.eye.rail and self.settled and len(self.world.bar) in (5,6)
                    and not self.clearing and not self.pending and not self.guard_next
                    and not self.recalled and not self.balked and not self.recovery_left
                    and not self.missed_single and not self.phone.gentle and self.lit(f)
                    and self.phone.stream is not None and 0<=self.phone.clock()-self.tapped<1.2):
                return self.recheck_independent(img,f,loose)
            return img,now,sample
        # Every target must still be present, independently recognizable
        # and unchanged on a new post-release frame. In a complete set the
        # other tile identities cannot change our immediate choice. The
        # same holds for an entirely known, item-free winning prefix.
        sources = [t for t,_ in self.pending[-2:] if below_flight(t,f)]
        prior = None
        recheck = self.source_anchor and (self.complete_sets or self.known_route)
        deadline = self.phone.clock() + (.33 if sources else .24 if recheck else .080)
        reason = "no_fresh_target"
        retry = None
        approaching_at = None
        for _ in range(19 if sources else 12 if recheck else 3):
            if loose or not self.short_taps or not self.local_checks() or self.phone.clock() >= deadline:
                break
            sample = self.timed("capture", self.phone.sample_tile, wait_ms=22)
            if sample is None or not self.phone.usable(sample, latest=False, limit=24):
                continue
            img = sample.img
            if not buttons(img) or not lit_playfield(img):
                reason = "board_or_target_changed"
                break
            if sources and not self.lane_clear(f,prior,sample,sources):
                reason = "flight_path"
                prior = sample
                continue
            if not self.still(self.canvas,img,self.inside(f),.04):
                reason = "board_or_target_changed"
                if not recheck:
                    break
                # A sprite can pass over an untouched target. Wait only;
                # never click the sprite or reuse this frame.
                retry = sample
                continue
            if retry is not None and (sample.stream is not retry.stream or sample.token<=retry.token
                    or not self.still(self.canvas,img,self.inside(f),.002)):
                continue
            read = None
            upstream = self.upstream(f,sample.at)
            if upstream:
                read = self.timed("vision",self.eye.look,img,learn=False)
                if self.incoming(f,upstream,read):
                    if approaching_at is None and self.trace:
                        self.trace.event("incoming_wait", position=len(self.pending)+1)
                    retry,reason,approaching_at = sample,"crossing",sample.at
                    continue
            # A sprite can disappear from the grid detector for a frame
            # before it hides the target. Require a fresh clear interval.
            if approaching_at is not None and sample.at-approaching_at<.065:
                continue
            target = replace(f)
            if self.eye._name(img,target) != f.kind or not target.sure:
                reason = "uncertain_icon"
                break
            if not self.eye.clean(img, target):
                if (not self.eye.confirmed_tip(img, target)
                        or not self.eye.confirmed_tip(self.canvas, f)
                        or not self.still(self.canvas,img,self.inside(f),.002)):
                    reason = "edge"
                    if recheck and self.eye.clean(self.canvas,f):
                        retry = sample
                        continue
                    break
                if self.trace:
                    self.trace.event("edge_confirmed", kind=f.kind)
            if self.complete_sets or (self.known_route and self.source_anchor
                                      and self.still(self.canvas,img,self.inside(f),.002)):
                now = Frame([target], [])
            else:
                now = read if read is not None else self.timed("vision",self.eye.look,img,learn=False)
                if (now.loose or not all(o.sure and among(o,self.frame.faces) for o in now.faces)
                        or self.missing(self.frame,[o for o,_ in self.pending],now)):
                    reason = "changed_visibility"
                    break
            if self.phone.usable(sample, latest=False, limit=28):
                self.phone.use_tile(sample)
                if retry is not None and self.trace:
                    self.trace.event("chain_recovered")
                if approaching_at is not None and self.trace:
                    self.trace.event("incoming_clear")
                if sources and self.trace:
                    self.trace.event("lane_ready")
                if self.known_route and not self.complete_sets and self.trace:
                    self.trace.event("planned_target")
                self.record_frame(img, self.phone.clock(), sample.duration, phase="field_chain")
                return img, now, sample
        if self.trace:
            self.trace.event("chain_cancelled", sent=len(self.pending), reason=reason)
        return self.shoot(), Frame([], []), None



class ItemPlayer(LiveChainPlayer):
    """Use the live board and inventory after the common safety checks."""

    def rescue(self, img, answer, faces, sit=None):
        if self.on_stuck is None:
            raise Stop("当前关卡没有道具授权，已停止。")
        return super().rescue(img, answer, faces, sit)

    def think(self, img):
        self.crossing = None
        answer, faces, sit = super().think(img)
        if self.on_stuck is None:
            return answer, faces, sit
        before = tuple(answer.line)
        planned = self.on_stuck.plan(self, sit, answer)
        self.item_replanned = planned is not answer or tuple(planned.line) != before
        return planned, faces, sit


def _run(args, phone, read, say, session, home) -> None:
    """一直玩到两关都打完。say 用来写到终端和小窗上。"""
    source = "视频流 + 独立复核" if getattr(phone, "stream", None) else "快速" if phone.fast else "screencapture"
    print(f"截图方式：{source}。动一下鼠标就会停止。建议打开专注模式、把镜像窗口放在屏幕左边，免得通知盖住画面。", flush=True)
    subprocess.Popen(["caffeinate", "-di", "-w", str(os.getpid())])  # 打完之前别让屏幕睡着，不然镜像会断开
    guide, games, idle, since, broken = Guide(phone, read, home=home, say=say), 1, 0, None, 0
    blind = getattr(args, "blind", False)
    run_id = datetime.now().astimezone().isoformat()
    capture_key, segment = None, 0
    if getattr(args, "capture_round", False):
        from plan48 import capture
        capture_key = getattr(args, "_continuation_key", None) or capture.new_game()
        segment = getattr(args, "_segment_offset", 0)
        print(f"本局编号 {capture_key[1]} · 北京日期 {capture_key[0]} · 记录仅保存在本机", flush=True)
    itemless = blind or getattr(args, "no_items", False)
    auto = getattr(args, "auto_rescue", False)
    planned = getattr(args, "plan48_items", False)
    resume = None
    revive_attempted = False
    if getattr(args, "resume_stuck", None):
        from resume_stuck import Stuck
        resume = Stuck(args.resume_stuck)
        resume.verify(phone.capture())
        run_id = resume.run_id or run_id

    def lead(*a, **k) -> bool:
        """带路。自己出了错就再看一遍，别因为一次认字失败就整个退出。"""
        for left in (2, 1, 0):
            try:
                return guide.reach(*a, **k)
            except Stop:
                raise
            except Exception as e:
                if not left:
                    raise
                say(f"  程序出了点错（{type(e).__name__}：{str(e)[:80]}），再看一遍。")
        return False

    while True:
        initial = phone.capture()
        scoped = getattr(args, "field_rescue", False) and not resume
        header = BoardHeader.identify(initial, stage, read) if scoped else None
        if scoped and header is None:
            raise Stop("未识别出官方进度或自制关标题，请等发牌结束再启动。")
        level = header.level if header else stage(initial)
        custom = scoped and level is None
        practice = getattr(args, "practice_id", None)
        if practice is not None:
            if (not custom or header.custom_id!=practice or not planned or not blind
                    or not args.no_items or not args.slot_guard or not args.plan48 or args.tries!=1
                    or auto or args.share_self or args.auto_revive or args.revive_ad
                    or not header.matches(phone.capture(),stage)):
                raise Stop("未核实指定自制关或测试范围，未点击。")
        if custom and segment:
            raise Stop("未确认原局下一关，已停止。")
        log = OUT / ("practice" if custom else "runs") / f"{datetime.now():%Y%m%d-%H%M%S}"
        segment += 1
        if blind and log.exists():
            log = log.with_name(log.name + datetime.now().strftime("-%f"))
        help_items = None if itemless else Helper(phone, read, say, log, home)
        if auto and not custom:
            if planned:
                from plan48.rescue import PlannedRescue as Rescue
            else:
                from auto_rescue import AutoRescue as Rescue
            help_items = Rescue(phone, read, say, share=args.share_self,
                                allow_revive=args.auto_revive and not revive_attempted,
                                allow_ad=getattr(args,"revive_ad",False) and not revive_attempted)
        stock = (0, 0, 0) if itemless else (args.move_out, args.shuffle, args.undo)
        if getattr(args, "plan48", False):
            cls = ItemPlayer if planned else Plan48Player
            player = cls(phone, log=log, home=home, say=say)
            if planned:
                player.chain_enabled = os.environ.get("SHEEP_FIELD_LINKS","1") != "0"
                player.source_enabled = os.environ.get("SHEEP_FIELD_RECEIPTS","1") != "0"
                player.board_header = header
                player.on_stuck = None if custom else help_items
        else:
            player = Player(phone, None if blind else Shelf(home), *stock, args.think, total=None if blind else args.total,
                            on_stuck=help_items, log=log, home=home, say=say)
        if planned and not custom and not callable(getattr(player.on_stuck, "plan", None)):
            raise Stop("道具规划未加载，未开始点牌。")
        player.session = session
        player.stack_advisor = getattr(args, "_stack", None)
        player.slot_guard = getattr(args, "_guard", None)
        if getattr(args, "slot_guard", False) and player.slot_guard is None:
            raise Stop("未加载槽位检查，未开始点牌。")
        player.resume_stuck = resume
        result, end, guide.eye = "stopped", None, None
        if blind and session is not None:
            from matchlog import MatchLog
            player.trace = MatchLog(player, session, level, run_id)
            player.session = player.trace
            if getattr(args, "plan48", False):
                from plan48 import LOCK, POLICY
                player.trace.event("policy", name=POLICY, selection=LOCK, binary=session.fingerprint,
                                   threads=1, area=1, review="off")
                player.trace.event("controller", mode="single" if custom else "daily",
                                   policy=LIVE_POLICY, items=bool(player.on_stuck))
                if planned and not custom:
                    player.trace.event("item_policy", name=ITEM_POLICY, rollouts=240, threads=1)
                if player.slot_guard is not None:
                    limit = LiveChainPlayer.chain_limit if planned and player.chain_enabled else 1
                    player.trace.event("slot_guard_policy", name="SlotGuard", max_taps=limit,
                                       checks_per_tap=True, field_links=limit>1)
                if player.stack_advisor is not None:
                    from plan48.scout import POLICY as stack_policy
                    player.trace.event("stack_policy", name=stack_policy)
            if capture_key and not player.trace.file:
                if player.tape:
                    player.tape.close()
                raise Stop("无法创建本局记录，尚未点击。请检查磁盘空间与目录权限。")
            if player.trace.file:
                print(f"完整记录写入 {log.relative_to(HERE)}", flush=True)
        say.show(level=f"第{'一二三四五'[level[0] - 1]}关" if level else "自制关" if custom else "", game=games, reset=True)
        since = since or phone.clock()
        try:
            try:
                result = player.play(args.steps)
            except Stop as e:
                if custom or (resume and not isinstance(e, Lost)):
                    raise
                old = {} if player.world else kept(player)  # 一运行就被弹窗盖着，还没认出牌：用存着的
                end, guide.eye = e, player.eye if player.world else None if idle else old.get("eye")  # 用存着的看到了牌，却接不上进度：就得重新认，剩得太少认不出的话请用户来
                guide.scene = small(player.canvas) if player.world else old.get("scene") if guide.scene is None else guide.scene
                if isinstance(e, Lost):
                    result = "lost"
                elif isinstance(e, Blocked) and guide.over(player):
                    player.slots.distrust()
                    result = "revived" if player.on_stuck and player.on_stuck.revive(player) else "lost"
                elif isinstance(e, (Blocked, NoBoard)):  # 被弹窗盖住了，或者还没进关卡
                    result = "blocked"
        except Stop:
            raise
        except Exception as e:  # 程序自己出错了，牌局还好好的：每一步都存了进度，接着玩
            if auto or getattr(args, "plan48", False):
                raise  # 外部界面可能已发生变化，禁止重启后按旧坐标重试。
            broken += 1
            log.mkdir(parents=True, exist_ok=True)
            (log / "程序出错.txt").write_text(traceback.format_exc())
            if broken > 3:
                raise
            say(f"  程序出了点错（{type(e).__name__}：{str(e)[:80]}），从刚才的进度接着玩。")
            result = "broken"
        finally:
            if auto and not custom and ("复活" in help_items.tried or help_items.ad_started):
                revive_attempted = True
            if getattr(player, "trace", None):
                issue = end if end is not None else sys.exc_info()[1]
                player.trace.finish(result, type(issue).__name__ if issue is not None else None, kinds_sheet)
                if capture_key is not None and not custom:
                    try:
                        if player.trace.file is None or not player.trace.file.closed:
                            raise ValueError("incomplete log")
                        path, report = capture.save(log, OUT, capture_key, segment)
                        print(f"本机待检查文件 {path.relative_to(OUT.parent)}，已确认 {report['accepted']} 次取牌。未上传。", flush=True)
                        if report["lost_frames"]:
                            print(f"本地录像有 {report['lost_frames']} 帧未写入，请单独检查决策记录。", flush=True)
                        if (report["errors"] or report["gaps"] or report["pending"] or report["conflicts"]
                                or report["sent"] != report["accepted"]):
                            print("记录有缺口、未核对点击或识别冲突，请单独标注。", flush=True)
                    except Exception as exc:
                        print(f"未能生成待检查文件（{type(exc).__name__}）。请在本机检查原记录，不要上传原文件。",
                              file=sys.stderr, flush=True)
                    else:
                        # Never do timing export in the frame/click loop. A
                        # diagnostic failure cannot retry an action or a level.
                        if planned and player.slot_guard is not None:
                            try:
                                from verification.stream_timing import save_local
                                save_local(log,OUT,path)
                            except Exception as exc:
                                print(f"已保留牌面记录，时序文件未生成（{type(exc).__name__}）。",
                                      file=sys.stderr,flush=True)
            if result not in ("blocked", "revived", "broken") and player.steps:
                print(f"这一关共走 {player.steps} 步，用了 {phone.clock() - since:.0f} 秒，记录在 {log.relative_to(HERE)}", flush=True)
                if result == "won":
                    say.show(steps=player.steps, left=0, won=True, items=len(player.used),
                             groups=sum(player.world.cleared.values()) // 3)
                score(level, result, player, phone.clock() - since, log)
        if custom:
            say("本关已通过。" if result == "won" else "当前自制关已停止。")
            return
        idle = idle + 1 if player.steps == player.first else 0
        if result == "broken" or (result == "revived" and idle < 3):
            continue
        if result == "blocked" and getattr(args, "plan48", False):
            raise end or Stop("Plan48 未核实到牌面，已停止。")
        if auto and result=="blocked" and (player.steps or help_items.tried):
            raise end or Stop("没有核实到本局牌面，已停止。")
        if result == "blocked" and idle < 3:  # 三次都没点成：带路的说看到牌了，这里却玩不下去
            if isinstance(end, Blocked):
                say(f"  {end.why}，我看看是怎么回事。")
            else:
                since = None
            if not lead(log=log, mid=isinstance(end, Blocked) or None):
                return
            continue
        since = None
        if result == "lost" and args.steps is None and games < args.tries:
            games += 1
            say(f"  {end}\n这一局没过，重新开始。接下来是第 {games} 局，最多打 {args.tries} 局。")
            if not lead(player, log, fill=isinstance(end, Lost)):
                return
            continue
        if end:
            raise end
        if resume:
            say("指定的这一局已通过。" if result == "won" else "指定残局已停止。")
            return
        if result == "paused":
            say("已走完指定的步数。")
            return
        guide.scene = None  # 打完了，弹窗后面再看见它也不用管
        say("这一关的牌全部消完了。")
        if args.steps is not None:
            return
        if getattr(args, "field_rescue", False):
            if segment >= 2 or level is not None and level[0] == level[1]:
                say("本局已通关。")
                return
            if not guide.next_level():
                say("本关已通过，未确认下一关，已停止。")
                return
            continue
        if level is not None and level[0] == level[1]:  # 看几眼后面是什么界面，存下来以后好改进
            say("两关都打完了。")
            with contextlib.suppress(Exception):
                guide.peek(log)
            return
        if not lead(log=log, wait=30 if level is None else None, more=level is not None):  # 第一关之后会自动进入第二关。看不出后面还有没有，就只等一会儿；知道有，就等到它出来
            say("没有看到下一关，结束。")
            return


def think_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("思考时间请填大于 0 的有限秒数")
    return seconds


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="自动玩羊了个羊")
    sub = ap.add_subparsers(required=True)
    scan = sub.add_parser("scan", help="只识别，不点击")
    scan.add_argument("--image", type=Path, help="识别一张已有的截图")
    scan.set_defaults(func=cmd_scan)
    prepare = sub.add_parser("prepare-plan48", help="校验模型并编译 Mac 本机程序，不连接手机")
    prepare.add_argument("--stack-first", action="store_true", help="同时编译和加载可选的盲堆策略")
    prepare.set_defaults(func=prepare_plan48)
    go = sub.add_parser("go", help="自动玩")
    go.add_argument("--plan48", action="store_true", help="使用研究版 Plan48，只打一次，无道具，不分享")
    go.add_argument("--plan48-items", action="store_true", help="单局实验，须同时指定 --auto-rescue，移出后可在四五格提前洗牌")
    go.add_argument("--field-rescue", action="store_true", help="本局单独授权采集时使用复活，分享与广告仍需各自开关")
    go.add_argument("--capture-round", action="store_true", help="Plan48 单局生成本机待检查的匿名记录，不上传")
    go.add_argument("--slot-guard", action="store_true", help="本局逐张重读，并检查第六格是否形成六种单牌")
    go.add_argument("--stack-first", action="store_true", help="Plan48 盲堆单步试验，保留道具与点击检查")
    go.add_argument("--steps", type=int, help="最多走几步")
    go.add_argument("--blind", action="store_true", help="盲打，不给总牌数，默认不读旧局、不使用道具，只打一次")
    go.add_argument("--auto-rescue", action="store_true", help="单局自动救场，通常等到六格无解，特定局面可能提前洗牌")
    go.add_argument("--share-self", action="store_true", help="仅为领取道具向自己的微信文件传输助手发送本游戏卡片")
    go.add_argument("--auto-revive", action="store_true", help="在确认死局且三种常规道具用尽后，允许点满一次争取免费复活，可能直接结束本局")
    go.add_argument("--revive-ad", action="store_true", help="仅为本局复活观看一次激励广告，确认奖励后关闭，不用钻石")
    go.add_argument("--resume-stuck", type=Path, help="仅当当前画面匹配指定的本局记录时接续无道具残局")
    go.add_argument("--no-items", action="store_true", help="禁用移出、复活、洗牌、撤回，卡住即结束本局")
    go.add_argument("--move-out", type=int, help="还能用几次移出（含复活）；默认看按钮是亮是暗")
    go.add_argument("--shuffle", type=int, help="还能用几次洗牌；默认看按钮是亮是暗")
    go.add_argument("--undo", type=int, help="还能用几次撤回；默认看按钮是亮是暗")
    go.add_argument("--think", type=think_seconds, help="每张牌的基础搜索秒数，默认 0.02，难局最多用十倍，另计识别和准备时间")
    go.add_argument("--total", type=int, help="这一关的总牌数；不知道就不用填，程序会自己推算")
    go.add_argument("--tries", type=int, help="最多打几局，通常为 5，盲打为 1")
    go.add_argument("--no-panel", action="store_true", help="不要浮在镜像旁边的小窗")
    go.set_defaults(func=cmd_go)
    args = ap.parse_args(argv)
    if getattr(args, "slot_guard", False) and not args.field_rescue:
        go.error("--slot-guard 需要单局实战配置 --field-rescue")
    if getattr(args, "plan48_items", False):
        if args.plan48 or not args.auto_rescue or args.resume_stuck or args.think is not None:
            go.error("--plan48-items 仅供新开单局，需 --auto-rescue，不能配合 --plan48、--resume-stuck 或 --think")
        args.plan48 = True
    if getattr(args, "field_rescue", False):
        if not (args.capture_round and args.stack_first and args.plan48_items and args.auto_rescue
                and args.auto_revive and args.tries in (None, 1) and not args.resume_stuck):
            go.error("--field-rescue 仅用于开启道具规划和盲堆判断的新开单局，需单独允许复活")
    elif hasattr(args, "capture_round") and (args.capture_round or args.stack_first):
        if (not args.plan48 or args.resume_stuck or args.share_self or args.auto_revive or args.revive_ad
                or args.tries not in (None, 1)):
            go.error("采集或盲堆试验只支持 Plan48 新开单局，不能接续、分享、复活、看广告或重开")
    if getattr(args, "plan48", False):
        if not args.plan48_items and (args.auto_rescue or args.tries not in (None, 1) or args.think is not None):
            go.error("Plan48 只支持单局无道具盲打，预算已固定，不能配合 --auto-rescue、多局或 --think 使用")
        if args.steps is not None and args.steps <= 0:
            go.error("Plan48 的 --steps 必须大于零")
        args.blind = True
        args.think = 0.0
    elif hasattr(args, "think") and args.think is None:
        args.think = 0.02
    if getattr(args,"revive_ad",False) and not (args.auto_rescue and args.auto_revive):
        go.error("--revive-ad 需要同时开启 --auto-rescue 与 --auto-revive")
    if getattr(args, "auto_rescue", False):
        if args.no_items or any(n is not None for n in (args.move_out, args.shuffle, args.undo)):
            go.error("--auto-rescue 与 --no-items、指定道具数量互斥")
        if args.tries not in (None, 1):
            go.error("自动救场仅限这一次对局")
        args.blind = True
    elif getattr(args, "share_self", False) or getattr(args, "resume_stuck", None) or getattr(args, "auto_revive",False):
        go.error("指定残局、自动复活和分享仅可随 --auto-rescue 使用")
    if hasattr(args, "tries") and args.tries is None:
        args.tries = 1 if args.blind else 5
    if getattr(args, "blind", False):
        if args.total is not None:
            go.error("盲打时无法同时指定总牌数")
        args.no_items = not args.auto_rescue
    if getattr(args, "no_items", False):
        if any(n not in (None, 0) for n in (args.move_out, args.shuffle, args.undo)):
            go.error("--no-items 与非零道具次数不能同时使用")
        args.move_out = args.shuffle = args.undo = 0
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        args.func(args)
    except Stop as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("\n已停止。")


if __name__ == "__main__":
    main()
