"""浮在镜像窗口旁边的小窗：进展、提示、要你帮忙的事都写在上面，不用切回终端看。

开着台前调度时，镜像一切到台前，终端就被收到旁边去了。小窗浮在别的窗口上面，跟着镜像窗口走，不抢焦点，鼠标能从它身上点过去；
程序截图只截镜像那一个窗口，拍不到它。它是单独的一个进程：卡了、崩了都不影响玩；主程序结束以后，哪怕是被强行关掉的，它也会跟着消失。

    uv run panel.py        看看小窗长什么样（演示二十来秒，自己消失）
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

WIDTH, PAD, GAP = 320, 16, 12  # 小窗多宽、四周留多少空、离镜像窗口多远
STAY = 6.0  # 打完以后停留这么久，再把终端切回来
LINGER = 15.0  # 是你让它停的，或者你在动鼠标：不切，最后那句话多留一会儿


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
        self._send(say=text)

    def progress(self, line: str, **now) -> None:
        """进展：终端上写 line，小窗上只更新数字。now 见 State.now。"""
        print(line, flush=True)
        self._send(now=now)

    def show(self, **now) -> None:
        self._send(now=now)

    def close(self, text: str = "", good: bool = True, back: bool = True) -> bool:
        """结束了。text：最后一句，不写就用刚才说的最后一句；back：过几秒把终端切回来。返回小窗还在不在（不在的话，要自己切）。"""
        self._send(end=text, good=good, back=back)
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

    def take(self, message: dict, clock: float) -> None:
        if "now" in message:
            self.now.update(message["now"])
            if "steps" in message["now"]:  # 又在走了，说明不用帮忙了
                self.ask = ""
        if "say" in message:
            text = message["say"].replace("\a", "").strip()
            if "\a" in message["say"]:
                self.ask, self.asked = text, clock
            elif text:
                self.ask = ""
                self.lines.extend(t.strip() for t in text.split("\n") if t.strip())
        if "end" in message:
            text = message["end"].strip() or (self.lines[-1] if self.lines else "结束了。")
            while self.lines and self.lines[-1] in text:
                self.lines.pop()
            self.end, self.ask, self.good, self.back, self.ended = text, "", message.get("good", True), message.get("back", False), clock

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
        n, took = self.now, int((self.ended or clock) - begin)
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

    def styled(row: Row, text: str):
        font = AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(row.size, AppKit.NSFontWeightSemibold if row.bold else AppKit.NSFontWeightRegular)
        color = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, row.dim)
        return AppKit.NSAttributedString.alloc().initWithString_attributes_(text, {AppKit.NSFontAttributeName: font, AppKit.NSForegroundColorAttributeName: color})

    def layout() -> tuple[list, float]:
        """每一行画在多高的地方，以及一共多高。"""
        out, y, lines = [], float(PAD - 4), AppKit.NSStringDrawingUsesLineFragmentOrigin
        for row in state.rows(clock(), begin):
            text = styled(row, row.text) if row.part is None else None
            h = float(text.boundingRectWithSize_options_((WIDTH - 2 * PAD, 1e4), lines).size.height) if text else row.size
            out.append((row, text, y, h))
            y += h + row.gap
        return out, y + PAD - 8

    class Card(AppKit.NSView):
        def isFlipped(self):
            return True

        def drawRect_(self, _):
            size = self.bounds().size
            r, g, b = (0.76, 0.33, 0.02) if state.ask else (0.11, 0.11, 0.13) if state.end is None else (0.09, 0.40, 0.22) if state.good else (0.42, 0.16, 0.14)
            AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, 0.94).setFill()
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((0, 0), size), 14, 14).fill()
            for row, text, y, h in layout()[0]:
                if row.part is not None:
                    for part, dim in ((1.0, 0.22), (row.part, 0.95)):
                        AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, dim).setFill()
                        AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((PAD, y), (max(h, part * (WIDTH - 2 * PAD)), h)), h / 2, h / 2).fill()
                    continue
                text.drawWithRect_options_(((PAD, y), (WIDTH - 2 * PAD, h + 2)), AppKit.NSStringDrawingUsesLineFragmentOrigin)
                if row.right:
                    right = styled(row, row.right)
                    right.drawAtPoint_((WIDTH - PAD - right.size().width, y))

    style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
    pane = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(((0, 0), (WIDTH, 100)), style, AppKit.NSBackingStoreBuffered, False)
    pane.setLevel_(AppKit.NSFloatingWindowLevel)  # 不在普通窗口那一层：认“镜像还在不在最前面”的时候不会把它算进去
    pane.setCollectionBehavior_(  # 不管台前是哪个 App、在哪个桌面，都看得见
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces | AppKit.NSWindowCollectionBehaviorCanJoinAllApplications
        | AppKit.NSWindowCollectionBehaviorStationary | AppKit.NSWindowCollectionBehaviorIgnoresCycle | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
    )  # fmt: skip
    pane.setHidesOnDeactivate_(False)
    pane.setIgnoresMouseEvents_(True)
    pane.setOpaque_(False)
    pane.setBackgroundColor_(AppKit.NSColor.clearColor())
    card = Card.alloc().initWithFrame_(((0, 0), (WIDTH, 100)))
    pane.setContentView_(card)

    screens = AppKit.NSScreen.screens()
    top = screens[0].frame().size.height  # 系统的窗口坐标从左下角往上数，别处都从左上角往下数
    seen = {"win": None, "asked": 0.0, "rung": 0, "looked": -9.0, "drawn": -9.0}

    def area(win) -> tuple:
        x, y = win[0] + win[2] / 2, top - win[1] - win[3] / 2
        on = next((s for s in screens if AppKit.NSPointInRect((x, y), s.frame())), screens[0]).visibleFrame()
        return on.origin.x, top - on.origin.y - on.size.height, on.origin.x + on.size.width, top - on.origin.y

    def redraw() -> None:
        height = layout()[1]
        if seen["win"]:
            x, y = place(seen["win"], (WIDTH, height), area(seen["win"]))
        else:  # 没看到镜像窗口：放在右上角
            _, y, right, _ = area((0, 0, 2, 2))
            x, y = right - WIDTH - GAP, y + GAP
        pane.setFrame_display_(((x, top - y - height), (WIDTH, height)), True)
        card.setNeedsDisplay_(True)
        pane.invalidateShadow()
        if not pane.isVisible():
            pane.orderFrontRegardless()
        if picture:
            rep = card.bitmapImageRepForCachingDisplayInRect_(card.bounds())
            card.cacheDisplayInRect_toBitmapImageRep_(card.bounds(), rep)
            rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {}).writeToFile_atomically_(picture, True)

    def mouse() -> tuple:
        p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return p.x, p.y

    def tick(timer) -> None:
        now, dirty = clock(), False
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
                seen["win"], dirty = (w.x, w.y, w.w, w.h), True
        if state.ask and state.asked != seen["asked"]:
            seen["asked"], seen["rung"] = state.asked, 0
        if state.ask and seen["rung"] < 5 and now - state.asked >= 30 * seen["rung"]:  # 要帮忙：响一声，没人来就每半分钟再响一次，最多五次
            seen["rung"] += 1
            if sound := AppKit.NSSound.soundNamed_("Glass"):
                sound.play()
        if dirty or now - seen["drawn"] > 1:
            seen["drawn"] = now
            redraw()
        if state.end is None:
            return
        top = next(iter(mirror.onscreen_windows()), None)
        what = state.leave(now, top is not None and top.pid == pid, mouse())
        if what == "收起" or (what and mirror.go_home(pid, home)):
            os._exit(0)

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.1, True, tick)
    redraw()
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
