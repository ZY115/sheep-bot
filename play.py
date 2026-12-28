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

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import solver
from guide import Guide, stage
from items import Helper, Reader
from panel import Panel
from player import Blocked, Halt, Lost, NoBoard, Player, Stop
from vision import TILE, Eye, small
from world import Shelf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "layouts"  # 记住的布局、槽的位置和上次的进度


# ---------------------------------------------------------------- 真机


class Phone:
    """通过 iPhone 镜像窗口截图和点击。"""

    def __init__(self):
        import mirror
        import Quartz

        self.m, self.q = mirror, Quartz
        if not Quartz.CGPreflightScreenCaptureAccess():
            raise Stop("没有屏幕录制权限。请在系统设置里给“终端”打开，并从“终端”App 运行。")
        self.win = mirror.front_window()
        OUT.mkdir(exist_ok=True)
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
            return np.asarray(self.m.capture(self.win, Path(folder) / "frame.png"))

    def _fast_works(self) -> bool:
        """快速截图要和 screencapture 的结果一致才用。"""
        a, b = self._slow(), self.m.grab(self.win)
        self.frame_shape = a.shape
        return b is not None and a.shape == b.shape and float(np.abs(a.astype(np.int16) - b).mean()) < 6

    def capture(self) -> np.ndarray:
        img = self.m.grab(self.win) if self.fast else None
        self.last_capture = "quartz" if self.fast else "file"
        if img is None or img.shape != self.frame_shape:
            # 镜像切到后台时 macOS 会短暂返回缩略图。绝不能按它换算下一次点击。
            if img is not None and not self.m.survey(self.win)[0]:
                raise Halt("镜像已移开，停止点牌。请恢复原窗口后继续。")
            img = self._slow()
            self.last_capture = "fallback" if self.fast else "file"
            if img.shape != self.frame_shape:
                raise Halt("镜像截图尺寸变了。为避免错点，已暂停。")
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

    def click(self, x: float, y: float, *, expires=None) -> None:
        if not self.q.CGPreflightPostEventAccess():
            raise Stop("没有辅助功能权限，不能点击。请在系统设置里给“终端”打开。")
        h, w = self.size
        x, y = self.win.x + x * self.win.w / w, self.win.y + y * self.win.h / h
        self._ready(x, y)
        if expires is not None and self.clock() >= expires:
            raise Stop("镜像被遮挡，已放弃过期的道具操作。")
        hold, ready = (0.06, 0.05) if self.gentle else (0.04, 0.02)
        self.m.post_click(x, y, hold, ready)
        time.sleep(0.01)
        self.cursor = self._mouse()  # 读回实际位置，下次点击前没变就说明用户没动鼠标

    def _ready(self, x: float, y: float) -> None:
        """屏幕上的 (x, y) 现在能不能点。有通知横幅正盖在上面的话，等它收起来，不然点开的就是通知了。"""
        begin, moved, blink = self.clock(), False, False
        while True:
            if self.cursor and max(abs(a - b) for a, b in zip(self._mouse(), self.cursor)) > 4:
                raise Halt("你动了鼠标，已停止。再运行一次，会接着玩。")
            front, banners = self.m.survey(self.win)
            if not front and not blink:  # 也许只是别的窗口闪了一下：过半秒再看一眼
                blink = True
                self.sleep(0.5)
                continue
            if not front:
                raise Halt("镜像窗口被挡住、移动了，或者你切到了别的 App，已停止。再运行一次，会接着玩。")
            over = [b for b in banners if (b.id not in self.ignored or self._card(b)) and b.x - 8 < x < b.x + b.w + 8 and b.y - 8 < y < b.y + b.h + 8]
            if not over:
                return
            if self.clock() - begin > (60 if any(map(self._card, over)) else 8):
                if any(map(self._card, over)):  # 要手动关的那种通知：点下去就是点开它
                    raise Stop("有一条通知一直盖在镜像窗口上。请关掉它，或者把镜像窗口挪开，再运行一次，会接着玩。")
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
        self.win = self.m.front_window()
        self.cursor = None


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


def prepare_plan48(args) -> None:
    # Build and validate assets only. Never open the mirror, issue taps or run a match.
    with open_plan48() as session:
        try:
            session.check_load()
        except RuntimeError as exc:
            raise Stop(str(exc)) from exc
        if stack_advisor(args) is not None:
            print("可选盲堆策略 stack-v1 已加载。")
        print(f"Plan48 已准备好，8 份权重已加载。本机程序 {session.fingerprint[:12]}。未连接手机。")


def cmd_go(args) -> None:
    with (open_plan48() if getattr(args, "plan48", False) else solver.Session()) as session:
        args._stack = stack_advisor(args)
        if args._stack is not None:
            print("本局启用盲堆试验 stack-v1。", flush=True)
        play_session(args, session)


def play_session(args, session) -> None:
    if getattr(args, "plan48", False):
        if getattr(args, "plan48_items", False):
            print("Plan48 · 单局道具实验，移出后可能提前洗牌。基础预算 240，单线程。", flush=True)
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
        run(args, phone, read, say, session)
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

    def __init__(self, phone, *, log, home, say):
        super().__init__(phone, moves=0, shuffles=0, undos=0, seconds=0,
                         rollouts=240, threads=1, log=log, home=home, say=say)
        self.review_mode = "off"  # The original background process runs a different policy.

    def ask(self, sit, seconds, review=None):
        from verification.study.visibility import repair
        return super().ask(repair(sit, area=1), seconds)


class ItemPlayer(Plan48Player):
    """Use the live board and inventory after the common safety checks."""

    def think(self, img):
        answer, faces, sit = super().think(img)
        return self.on_stuck.plan(self, sit, answer), faces, sit


def _run(args, phone, read, say, session, home) -> None:
    """一直玩到两关都打完。say 用来写到终端和小窗上。"""
    print(f"截图方式：{'快速' if phone.fast else 'screencapture'}。动一下鼠标就会停止。建议打开专注模式、把镜像窗口放在屏幕左边，免得通知盖住画面。", flush=True)
    subprocess.Popen(["caffeinate", "-di", "-w", str(os.getpid())])  # 打完之前别让屏幕睡着，不然镜像会断开
    guide, games, idle, since, broken = Guide(phone, read, home=home, say=say), 1, 0, None, 0
    blind = getattr(args, "blind", False)
    run_id = datetime.now().astimezone().isoformat()
    capture_key, segment = None, 0
    if getattr(args, "capture_round", False):
        from plan48 import capture
        capture_key = capture.new_game()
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
        log = OUT / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}"
        segment += 1
        if blind and log.exists():
            log = log.with_name(log.name + datetime.now().strftime("-%f"))
        help_items = None if itemless else Helper(phone, read, say, log, home)
        if auto:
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
                player.on_stuck = help_items
        else:
            player = Player(phone, None if blind else Shelf(home), *stock, args.think, total=None if blind else args.total,
                            on_stuck=help_items, log=log, home=home, say=say)
        player.session = session
        player.stack_advisor = getattr(args, "_stack", None)
        player.resume_stuck = resume
        level, result, end, guide.eye = stage(phone.capture()), "stopped", None, None
        if blind and session is not None:
            from matchlog import MatchLog
            player.trace = MatchLog(player, session, level, run_id)
            player.session = player.trace
            if getattr(args, "plan48", False):
                from plan48 import LOCK, POLICY
                player.trace.event("policy", name=POLICY, selection=LOCK, binary=session.fingerprint,
                                   threads=1, area=1, review="off")
                if planned:
                    player.trace.event("item_policy", name="inventory-v1", rollouts=240, threads=1)
                if player.stack_advisor is not None:
                    from plan48.scout import POLICY as stack_policy
                    player.trace.event("stack_policy", name=stack_policy)
            if player.trace.file:
                print(f"完整记录写入 {log.relative_to(HERE)}", flush=True)
        say.show(level=f"第{'一二三四五'[level[0] - 1]}关" if level else "", game=games, reset=True)
        since = since or phone.clock()
        try:
            try:
                result = player.play(args.steps)
            except Stop as e:
                if resume and not isinstance(e, Lost):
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
            if auto and ("复活" in help_items.tried or help_items.ad_started):
                revive_attempted = True
            if getattr(player, "trace", None):
                issue = end if end is not None else sys.exc_info()[1]
                player.trace.finish(result, type(issue).__name__ if issue is not None else None, kinds_sheet)
                if capture_key is not None:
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
            if result not in ("blocked", "revived", "broken") and player.steps:
                print(f"这一关共走 {player.steps} 步，用了 {phone.clock() - since:.0f} 秒，记录在 {log.relative_to(HERE)}", flush=True)
                if result == "won":
                    say.show(steps=player.steps, left=0, bar=0, won=True, chance="")
                score(level, result, player, phone.clock() - since, log)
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


def main() -> None:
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
    go.add_argument("--capture-round", action="store_true", help="Plan48 单局生成本机待检查的匿名记录，不上传")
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
    args = ap.parse_args()
    if getattr(args, "plan48_items", False):
        if args.plan48 or not args.auto_rescue or args.resume_stuck or args.think is not None:
            go.error("--plan48-items 仅供新开单局，需 --auto-rescue，不能配合 --plan48、--resume-stuck 或 --think")
        args.plan48 = True
    if hasattr(args, "capture_round") and (args.capture_round or args.stack_first):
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
    try:
        args.func(args)
    except Stop as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit("\n已停止。")


if __name__ == "__main__":
    main()
