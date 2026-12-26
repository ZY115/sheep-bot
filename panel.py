"""浮在镜像窗口旁边的小窗：进展、提示、要你帮忙的事都写在上面，不用切回终端看。

开着台前调度时，镜像一切到台前，终端就被收到旁边去了。小窗浮在别的窗口上面，跟着镜像窗口走，不抢焦点，鼠标能从它身上点过去；
程序截图只截镜像那一个窗口，拍不到它。它是单独的一个进程：卡了、崩了都不影响玩；主程序结束以后，哪怕是被强行关掉的，它也会跟着消失。

    uv run panel.py        看看小窗长什么样（演示二十来秒，自己消失）
    uv run hud.py card.png   仅绘制离线预览，不开窗口
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

WIDTH, HEIGHT, PAD, GAP = 306, 206, 20, 12
STAY = 6.0  # 打完以后停留这么久，再把终端切回来
LINGER = 15.0  # 是你让它停的，或者你在动鼠标：不切，最后那句话多留一会儿


def on_screen(text: str) -> str:
    """终端保留完整诊断，小窗只收操作提示。旧版发来的混合消息也在这里截断。"""
    keep = []
    for raw in text.splitlines():
        t = raw.strip().lstrip("\a").strip()
        if not t or t.startswith(("截图方式", "完整记录", "程序出了点错", "程序出错了", "见过这个布局")):
            continue
        t = re.split(r"[,，。]?\s*(?:记录在|日志在|保存到|回头请|请把 out|可以先运行|详见|数据保存|记录保存)", t, 1)[0].strip()
        if "辅助功能权限" in t:
            t = "请先在系统设置中允许辅助功能。"
        if "屏幕录制权限" in t:
            t = "请先在系统设置中允许屏幕录制。"
        if re.search(r"[/\\]|写入|保存|录像|存档|日志|终端|\.json|\.jpg|\.py\b|Traceback|\.pkl", t):
            continue
        if t:
            keep.append(t)
    return ("\a" if keep and "\a" in text else "") + "\n".join(keep)


class Panel:
    """当 print 用：照样写到终端上，同时写到小窗上。win：镜像窗口，None = 不开小窗，只写终端。home：结束以后切回哪个 App。"""

    def __init__(self, win=None, home: str = ""):
        self.pipe = None
        if win is None:
            return
        try:
            cmd = [sys.executable, str(Path(__file__).resolve()), str(win.pid), home]
            self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0, start_new_session=True)
            self.pipe = self.child.stdin
            os.set_blocking(self.pipe.fileno(), False)
        except OSError:  # 开不了就算了，终端上照样有
            self.pipe = None

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        if visible := on_screen(text):
            self._send(say=visible)

    def progress(self, line: str, **now) -> None:
        """进展：终端上写 line，小窗上只更新数字。now 见 State.now。"""
        print(line, flush=True)
        self._send(now=now)

    def show(self, **now) -> None:
        self._send(now=now)

    def close(self, text: str = "", good: bool = True, back: bool = True) -> bool:
        """结束了。text：最后一句，不写就用刚才说的最后一句；back：过几秒把终端切回来。返回小窗还在不在（不在的话，要自己切）。"""
        self._send(end=on_screen(text) or ("已暂停" if not good else ""), good=good, back=back)
        alive, pipe, self.pipe = self.pipe is not None, self.pipe, None
        if pipe:
            pipe.close()
        return alive

    def _send(self, **what) -> None:
        if self.pipe is None:
            return
        data = (json.dumps(what, ensure_ascii=False) + "\n").encode()
        try:
            whole = self.pipe.write(data) == len(data)
        except (OSError, ValueError):
            whole = False
        if not whole:  # 小窗没了，或者卡住了：不管它，接着玩
            self.pipe = None


# ---------------------------------------------------------------- 写些什么


@dataclass
class Row:
    text: str
    size: float
    bold: bool = False
    dim: float = 1.0  # 多亮
    right: str = ""  # 写在同一行最右边
    part: float | None = None  # 不是字，是一条进度：走了几成
    gap: float = 4  # 和下一行隔多远


@dataclass
class State:
    now: dict = field(default_factory=dict)  # level 第几关、game 第几局、steps 走了几步、left 约剩几张、bar 槽里几张、chance 估计能不能过
    lines: deque = field(default_factory=lambda: deque(maxlen=5))
    ask: str = ""  # 正等着用户做什么
    asked: float = 0.0
    end: str | None = None
    good: bool = True
    back: bool = False
    ended: float = 0.0
    mouse: tuple | None = None  # 结束的时候鼠标在哪
    since: float | None = None
    tip: str = ""
    tip_until: float = 0.
    revision: int = 0
    pending_until: float = 0.
    cleared_at: float | None = None

    def take(self, message: dict, clock: float) -> None:
        if "now" in message:
            delta = message["now"]
            if delta.get("reset") or any(k in self.now and self.now[k] != delta[k] for k in ("game", "level") if k in delta):
                self.now, self.since, self.tip, self.ask = {}, clock, "", ""
                self.lines.clear()
                self.cleared_at = None
                self.revision += 1
            if delta.get("won") and self.cleared_at is None:
                self.cleared_at = clock
            if delta.get("action") in ("核对卡槽", "选牌中"):
                self.pending_until = clock + .2
            elif "action" in delta or delta.get("reset"):
                self.pending_until = 0.
            self.now.update(delta)
            if "steps" in message["now"]:  # 又在走了，说明不用帮忙了
                self.ask = ""
        if "say" in message:
            visible = on_screen(message["say"])
            text = visible.replace("\a", "").strip()
            if "\a" in visible:
                self.ask, self.asked = text, clock
            elif text:
                self.ask = ""
                self.lines.extend(t.strip() for t in text.split("\n") if t.strip())
                for word, label in (("没有生效","正在重试"),("没点上","重新选牌"),("画面没跟上","等待画面"),
                                    ("和预想","核对卡槽"),("自动用","使用道具"),("复活","尝试复活"),
                                    ("弹窗","等待弹窗消失"),("失去","已暂停"),("消完","已过关")):
                    if word in text:
                        self.tip, self.tip_until = label, clock+1.6
                        break
        if "end" in message:
            text = on_screen(message["end"]).strip() or (self.lines[-1] if self.lines else "结束了。")
            while self.lines and self.lines[-1] in text:
                self.lines.pop()
            self.end, self.ask, self.good, self.back, self.ended = text, "", message.get("good", True), message.get("back", False), clock

    def elapsed(self, clock: float, begin: float) -> int:
        stop = clock if self.end is None else self.ended
        if self.cleared_at is not None:
            stop = self.cleared_at
        return int(max(0., stop - (begin if self.since is None else self.since)))

    def stage(self, clock: float) -> str:
        if self.end is not None:
            return "已通关" if self.good and self.now.get("won") else ("已结束" if self.good else "已暂停")
        if self.ask:
            return "等待操作"
        if self.tip and clock < self.tip_until:
            return self.tip
        if self.now.get("won"):
            return "已过关"
        if self.now.get("left") is None:
            return "识别牌面"
        if self.pending_until > clock:
            return "出牌中"
        return self.now.get("action") or "自动出牌"

    def leave(self, clock: float, front: bool, mouse: tuple) -> str:
        """结束以后该做什么：“回去”= 把终端切回来，“收起”= 小窗消失，空的 = 再等等。front：镜像还在最前面。

        你自己切走过，或者动过鼠标，就不再切了：说不定已经又开了一局。
        """
        self.mouse = self.mouse or mouse
        if not front or max(abs(a - b) for a, b in zip(mouse, self.mouse)) > 4:
            self.back = False
        if self.back and clock - self.ended > STAY:
            self.back = False
            return "回去"
        return "收起" if clock - self.ended > LINGER else ""

    def rows(self, clock: float, begin: float) -> list[Row]:
        n, took = self.now, self.elapsed(clock, begin)
        where = " · ".join(t for t in (n.get("level", ""), f"第 {n['game']} 局" if n.get("game", 1) > 1 else "") if t) or "羊了个羊"
        left, steps = n.get("left"), n.get("steps", 0)
        out = [Row(where, 13, dim=0.75, right=f"{took // 60}:{took % 60:02d}", gap=6)]
        if self.end is not None:
            out += [Row("打完了" if self.good else "停下来了", 22, True, gap=8), Row(self.end, 14, gap=10)]
        elif self.ask:
            out += [Row("要你帮个忙", 22, True, gap=8), Row(self.ask, 15, True, gap=8), Row(f"已经等了 {int(clock - self.asked)} 秒", 12, dim=0.85, gap=10)]
        elif left is None:
            out += [Row("正在看画面……", 22, True, gap=10)]
        else:
            facts = [f"走了 {steps} 步", f"槽里 {n.get('bar', 0)} 张", n.get("chance", "")]
            out += [Row(f"约剩 {left} 张", 22, True, gap=8), Row("", 6, part=steps / max(1, steps + left), gap=8), Row(" · ".join(t for t in facts if t), 13, dim=0.85, gap=10)]
        out += [Row(t, 12, dim=0.7) for t in list(self.lines)[-3 if self.ask or self.end is not None else -5 :]]
        if self.end is None and not self.ask:
            out.append(Row("动一下鼠标就会停", 11, dim=0.5))
        return out


@dataclass
class Motion:
    """有新帧就从屏幕上现在的位置接着走。关卡切换、减少动态效果直接到位。"""
    start: tuple = (0.,0.)
    target: tuple = (0.,0.)
    since: float = 0.
    revision: int = -1
    duration: float = .24

    def value(self, now):
        if not self.active(now):
            return self.target
        rest = (1. - max(0., now-self.since)/self.duration)**3
        return tuple(b + (a-b)*rest for a,b in zip(self.start,self.target))

    def active(self, now):
        return self.start != self.target and now < self.since+self.duration

    def update(self, state: State, now: float, reduce=False):
        data = state.now
        steps = max(0, data.get("steps",0))
        left = max(0, data.get("left") or 0)
        goal = (1. if data.get("won") else min(.99, steps/max(1, steps+left)), max(0,min(7,data.get("bar",0))))
        if reduce or self.revision != state.revision:
            self.start = self.target = goal
        elif goal != self.target:
            self.start, self.target, self.since = self.value(now), goal, now
        self.revision = state.revision


def place(win: tuple, size: tuple, area: tuple) -> tuple[float, float]:
    """小窗的左上角放在哪：镜像窗口右边，放不下就放左边，都放不下就放宽的那一边、贴着屏幕边。

    win 是镜像窗口的 (x, y, 宽, 高)，area 是屏幕上能用的地方 (左, 上, 右, 下)，都以屏幕左上角为原点。
    """
    (x, y, w, _), (width, height), (left, top, right, bottom) = win, size, area
    room = right - (x + w), x - left
    at = x + w + GAP if room[0] >= width + GAP or room[0] >= room[1] else x - GAP - width
    return max(left, min(at, right - width)), max(top, min(y, bottom - height))


# ---------------------------------------------------------------- 画出来（单独的进程）


def window(pid: int, home: str, inbox: queue.Queue, picture: str = "") -> None:
    """开小窗，一直到主程序结束。inbox 里是主程序发来的话，None = 主程序结束了。picture：测试时把小窗的样子存成图片。"""
    import AppKit
    import Quartz

    import mirror

    state, begin, clock = State(), time.monotonic(), time.monotonic
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)  # 不进 Dock，不抢焦点

    import hud
    assert (WIDTH, HEIGHT) == (hud.W, hud.H)
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    reduce_motion = bool(getattr(workspace, "accessibilityDisplayShouldReduceMotion", lambda: False)())
    solid = bool(getattr(workspace, "accessibilityDisplayShouldReduceTransparency", lambda: False)())
    tween = Motion()

    class Card(AppKit.NSView):
        def isFlipped(self):
            return True

        def drawRect_(self, dirty):
            now = clock()
            hud.paint(state, now, begin, tween.value(now), solid, reduce_motion)

    style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
    pane = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(((0, 0), (WIDTH, HEIGHT)), style, AppKit.NSBackingStoreBuffered, False)
    pane.setLevel_(AppKit.NSFloatingWindowLevel)  # 不在普通窗口那一层：认“镜像还在不在最前面”的时候不会把它算进去
    pane.setCollectionBehavior_(  # 不管台前是哪个 App、在哪个桌面，都看得见
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces | AppKit.NSWindowCollectionBehaviorCanJoinAllApplications
        | AppKit.NSWindowCollectionBehaviorStationary | AppKit.NSWindowCollectionBehaviorIgnoresCycle | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
    )  # fmt: skip
    pane.setHidesOnDeactivate_(False)
    pane.setIgnoresMouseEvents_(True)
    pane.setOpaque_(False)
    pane.setBackgroundColor_(AppKit.NSColor.clearColor())
    card = Card.alloc().initWithFrame_(((0, 0), (WIDTH, HEIGHT)))
    pane.setHasShadow_(True)
    if solid:
        pane.setContentView_(card)
    else:
        blur = AppKit.NSVisualEffectView.alloc().initWithFrame_(card.frame())
        blur.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        blur.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        blur.setState_(AppKit.NSVisualEffectStateActive)
        blur.setWantsLayer_(True)
        blur.layer().setCornerRadius_(23.)
        blur.layer().setMasksToBounds_(True)
        pane.setContentView_(blur)
        blur.addSubview_(card)

    screens = AppKit.NSScreen.screens()
    top = screens[0].frame().size.height  # 系统的窗口坐标从左下角往上数，别处都从左上角往下数
    seen = {"win": None, "asked": 0.0, "rung": 0, "looked": -9.0, "drawn": -9.0}

    def area(win) -> tuple:
        x, y = win[0] + win[2] / 2, top - win[1] - win[3] / 2
        on = next((s for s in screens if AppKit.NSPointInRect((x, y), s.frame())), screens[0]).visibleFrame()
        return on.origin.x, top - on.origin.y - on.size.height, on.origin.x + on.size.width, top - on.origin.y

    def redraw(move=False) -> None:
        if move:
            if seen["win"]:
                x, y = place(seen["win"], (WIDTH,HEIGHT), area(seen["win"]))
            else:
                _, y, right, _ = area((0,0,2,2))
                x, y = right-WIDTH-GAP, y+GAP
            pane.setFrameOrigin_((x,top-y-HEIGHT))
        card.setNeedsDisplay_(True)
        if not pane.isVisible():
            pane.orderFrontRegardless()
        if picture and not tween.active(clock()):
            rep = card.bitmapImageRepForCachingDisplayInRect_(card.bounds())
            card.cacheDisplayInRect_toBitmapImageRep_(card.bounds(),rep)
            rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {}).writeToFile_atomically_(picture,True)

    def mouse() -> tuple:
        p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return p.x, p.y

    def tick(timer) -> None:
        now, dirty, move = clock(), False, False
        while not inbox.empty():
            message = inbox.get()
            if message is None:
                if state.end is None:  # 主程序被强行关掉了，没来得及说最后一句
                    state.take({"end": "程序已经不在运行了。", "good": False}, now)
            else:
                state.take(message, now)
            dirty = True
        if now - seen["looked"] > 0.5:  # 镜像窗口挪了，跟着走
            seen["looked"], w = now, mirror.find_window(pid)
            if w and (w.x, w.y, w.w, w.h) != seen["win"]:
                seen["win"], move = (w.x, w.y, w.w, w.h), True
        if state.ask and state.asked != seen["asked"]:
            seen["asked"], seen["rung"] = state.asked, 0
        if state.ask and seen["rung"] < 5 and now - state.asked >= 30 * seen["rung"]:  # 要帮忙：响一声，没人来就每半分钟再响一次，最多五次
            seen["rung"] += 1
            if sound := AppKit.NSSound.soundNamed_("Glass"):
                sound.play()
        if dirty:
            tween.update(state, now, reduce_motion)
        scanning = (not reduce_motion and not state.ask and state.end is None
                    and state.now.get("left") is None and not state.now.get("won")
                    and now - (state.since if state.since is not None else begin) < 8.)
        active = tween.active(now) or scanning
        stamp = (state.elapsed(now, begin), state.stage(now))
        if dirty or move or active or seen.get("moving") or stamp != seen.get("stamp"):
            seen.update(moving=active, stamp=stamp)
            redraw(move)
        if state.end is None or now - seen.get("exit_check", -1.) < .1:
            return
        seen["exit_check"] = now
        top = next(iter(mirror.onscreen_windows()), None)
        what = state.leave(now, top is not None and top.pid == pid, mouse())
        if what == "收起" or (what and mirror.go_home(pid, home)):
            os._exit(0)

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(1 / (15 if reduce_motion else 60), True, tick)
    redraw(True)
    app.run()


def listen(inbox: queue.Queue) -> None:
    for line in sys.stdin.buffer:
        try:
            inbox.put(json.loads(line))
        except ValueError:
            pass
    inbox.put(None)


def demo(inbox: queue.Queue) -> None:
    script = [
        (0.5, {"now": {"level": "第二关"}}), (1.5, {"say": "见过这个布局，已知 276 张牌的位置。"}),
        *((0.6, {"now": {"steps": 8 * i, "left": 276 - 8 * i, "bar": i % 6, "chance": ""}}) for i in range(1, 9)),
        (0.5, {"say": "  走不下去了，自动用“移出”。"}), (2, {"say": "\a  只能看广告，请你在镜像窗口里自己用一次“移出”。用完等几秒，我会自动接着玩。"}),
        (6, {"now": {"steps": 230, "left": 46, "bar": 2, "chance": "估计胜率 97.5%"}}), (3, {"end": "这是演示，真的打完时会像这样。", "good": True}),
    ]  # fmt: skip
    for wait, message in script:
        time.sleep(wait)
        inbox.put(message)


if __name__ == "__main__":
    box: queue.Queue = queue.Queue()
    real = len(sys.argv) > 2

    def feed() -> None:
        (listen if real else demo)(box)
        time.sleep(2 * LINGER)  # 主程序已经结束了：上面哪怕出了错，小窗也不能一直留着
        os._exit(0)

    threading.Thread(target=feed, daemon=True).start()
    window(int(sys.argv[1]) if real else 0, sys.argv[2] if real else "", box, os.environ.get("PANEL_PICTURE", ""))
