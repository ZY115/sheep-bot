"""iPhone 镜像窗口的截图和点击。也可以单独运行来检查权限、截图、试点一下。

    uv run mirror.py check                  检查权限和窗口
    uv run mirror.py shot                   截图到 out/shot.png
    uv run mirror.py click X Y --dry-run    只在截图上标出落点，不点击
    uv run mirror.py click X Y              点击，并比较点击前后的画面

X Y 是 out/shot.png 里的像素坐标，左上角为原点。
"""

import argparse
import functools
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2
import Quartz
from AppKit import NSRunningApplication, NSWorkspace
from Foundation import NSURL
from PIL import Image, ImageDraw

BUNDLE_ID = "com.apple.ScreenContinuity"
NOTICES = "com.apple.notificationcenterui"  # 通知横幅归它管，桌面小组件也是
OUT = Path(__file__).resolve().parent / "out"
MIN_WINDOW_SIDE = 200  # 小于这个尺寸的是工具条、提示之类的附属窗口
DIFF_THRESHOLD = 25  # 灰度差超过这个值才算像素有变化


@dataclass
class Window:
    id: int
    pid: int
    x: float
    y: float
    w: float
    h: float


def mirror_pid() -> int:
    apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE_ID)
    if not apps:
        sys.exit("iPhone 镜像没有运行，请先打开它并连上手机。")
    return apps[0].processIdentifier()


def all_windows() -> list[tuple[int, Window]]:
    """屏幕上的窗口，从最前面排到最后面：(在第几层, 窗口)。普通窗口都在第 0 层，桌面小组件在它们下面，通知横幅在上面。"""
    infos = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    windows = []
    for info in infos or []:
        b = info["kCGWindowBounds"]
        windows.append(
            (info.get("kCGWindowLayer", 0),
             Window(info["kCGWindowNumber"], info["kCGWindowOwnerPID"],
                    b["X"], b["Y"], b["Width"], b["Height"]))
        )
    return windows


def onscreen_windows() -> list[Window]:
    """屏幕上的普通窗口，从最前面排到最后面。"""
    return [w for layer, w in all_windows() if layer == 0]


@functools.cache
def notice_pids() -> set[int]:
    apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(NOTICES)
    return {a.processIdentifier() for a in apps}


def survey(win: Window) -> tuple[bool, list[Window]]:
    """(镜像窗口还在最前面、位置大小都没变, 现在有哪些通知横幅)。

    镜像窗口的截图里看不到横幅，可是点击会落在横幅上。
    """
    windows = all_windows()
    top = next((w for layer, w in windows if layer == 0), None)
    front = top is not None and top.pid == win.pid and any(w == win for layer, w in windows if layer == 0)
    return front, [w for layer, w in windows if layer > 0 and w.pid in notice_pids()]


def find_window(pid: int) -> Window | None:
    """镜像主窗口。台前调度把它收进侧边栏时只剩缩略图大小，这里视为找不到。"""
    windows = [
        w for w in onscreen_windows() if w.pid == pid and min(w.w, w.h) >= MIN_WINDOW_SIDE
    ]
    return max(windows, key=lambda w: w.w * w.h, default=None)


def front_window(timeout: float = 5) -> Window:
    """把镜像窗口切到最前面，等切换动画停稳后返回它。"""
    pid = mirror_pid()
    subprocess.run(["open", "-b", BUNDLE_ID], check=True)
    deadline = time.time() + timeout
    last, stable = None, 0
    while time.time() < deadline:
        win = find_window(pid)
        top = next(iter(onscreen_windows()), None)
        ready = win is not None and top is not None and top.pid == pid
        stable = stable + 1 if ready and win == last else 0
        if stable >= 3:
            return win
        last = win
        time.sleep(0.1)
    sys.exit("镜像窗口没能切到最前面，已停止。请手动点一下它再试。")


def home_app() -> str:
    """这条命令是在哪个 App 里运行的，多半是“终端”。不知道就返回空的。"""
    known = {"Apple_Terminal": "com.apple.Terminal", "iTerm.app": "com.googlecode.iterm2"}
    return os.environ.get("__CFBundleIdentifier") or known.get(os.environ.get("TERM_PROGRAM", ""), "")


def go_home(pid: int | None = None, home: str | None = None) -> bool:
    """把运行命令的那个 App 切回台前：镜像切到台前以后，它就看不见了。你自己已经切到别处的话，就不动。"""
    home = home_app() if home is None else home
    if pid is None:
        pid = next((a.processIdentifier() for a in NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE_ID)), -1)
    top = next(iter(onscreen_windows()), None)
    if not home or home == BUNDLE_ID or top is None or top.pid != pid:
        return False
    return subprocess.run(["open", "-b", home], capture_output=True).returncode == 0


def in_front(win: Window) -> bool:
    """窗口仍在最前面，而且位置大小都没变。"""
    return survey(win)[0]


def pixels(image) -> np.ndarray:
    """系统图片转成 RGB 数组。截图用的是显示器自己的色彩，统一换算成 sRGB，颜色才不会因屏幕而异。"""
    w, h = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
    out = np.zeros((h, w, 4), np.uint8)
    srgb = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    canvas = Quartz.CGBitmapContextCreate(out, w, h, 8, 4 * w, srgb, Quartz.kCGImageAlphaNoneSkipLast)
    Quartz.CGContextDrawImage(canvas, Quartz.CGRectMake(0, 0, w, h), image)
    # 保留 Quartz 的 sRGB 换算，只把丢掉第四通道的逐像素复制交给 OpenCV。
    return cv2.cvtColor(out, cv2.COLOR_RGBA2RGB)


def load(path: Path) -> np.ndarray:
    """读一张图片文件，颜色同样换算成 sRGB。"""
    source = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(Path(path).resolve())), None)
    image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None) if source else None
    if image is None:
        sys.exit(f"读不了这张图片：{path}")
    return pixels(image)


def capture(win: Window, path: Path, *, timeout=None) -> Image.Image:
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    # -l 按窗口截图（被遮挡也能截），-o 去掉阴影，这样像素能直接换算成屏幕坐标
    result = subprocess.run(
        ["screencapture", "-x", "-o", f"-l{win.id}", str(path)],
        capture_output=True,
        timeout=timeout,
        text=True,
    )
    if result.returncode != 0 or not path.exists():
        sys.exit(f"截图失败：{result.stderr.strip() or '没有生成文件'}（检查“屏幕录制”权限）")
    return Image.fromarray(load(path))


def grab(win: Window) -> np.ndarray | None:
    """直接向系统要窗口画面，不经过文件，比 screencapture 快。取不到时返回 None。"""
    create = getattr(Quartz, "CGWindowListCreateImage", None)
    if create is None:
        return None
    image = create(
        Quartz.CGRectNull,
        Quartz.kCGWindowListOptionIncludingWindow,
        win.id,
        Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageBestResolution,
    )
    if image is None or Quartz.CGImageGetWidth(image) < 2:
        return None
    return pixels(image)


def to_screen(win: Window, img: Image.Image, px: float, py: float) -> tuple[float, float]:
    if not (0 <= px < img.width and 0 <= py < img.height):
        sys.exit(f"坐标 ({px}, {py}) 超出截图范围 {img.width}x{img.height}")
    return win.x + px * win.w / img.width, win.y + py * win.h / img.height


def post(kind: int, x: float, y: float) -> None:
    event = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def post_move(x: float, y: float) -> None:
    """只移动鼠标，不点。"""
    post(Quartz.kCGEventMouseMoved, x, y)


def post_click(x: float, y: float, hold: float = 0.06, ready: float = 0.05) -> None:
    """移过去，等 ready 秒，按住 hold 秒再松开。"""
    post(Quartz.kCGEventMouseMoved, x, y)
    time.sleep(ready)
    post(Quartz.kCGEventLeftMouseDown, x, y)
    time.sleep(hold)
    post(Quartz.kCGEventLeftMouseUp, x, y)


def changed_ratio(a: Image.Image, b: Image.Image, box=None) -> float:
    if box:
        a, b = a.crop(box), b.crop(box)
    ga = np.asarray(a.convert("L"), dtype=np.int16)
    gb = np.asarray(b.convert("L"), dtype=np.int16)
    return float((np.abs(ga - gb) > DIFF_THRESHOLD).mean())


def mark(img: Image.Image, px: float, py: float, path: Path) -> None:
    out = img.copy()
    d = ImageDraw.Draw(out)
    r = max(12, img.width // 30)
    d.ellipse((px - r, py - r, px + r, py + r), outline=(255, 0, 0), width=4)
    d.line((px - r, py, px + r, py), fill=(255, 0, 0), width=2)
    d.line((px, py - r, px, py + r), fill=(255, 0, 0), width=2)
    out.save(path)


def cmd_check(_args) -> None:
    screen = Quartz.CGPreflightScreenCaptureAccess()
    post = Quartz.CGPreflightPostEventAccess()
    print(f"屏幕录制权限：{'有' if screen else '无'}")
    print(f"模拟点击权限（辅助功能）：{'有' if post else '无'}")
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    print(f"当前最前面的 App：{front.localizedName() if front else '未知'}")
    win = find_window(mirror_pid())
    if win is None:
        print("镜像窗口：不在台前（可能在台前调度侧边栏、已最小化或在其他桌面），截图和点击时会自动切出来")
        return
    print(f"镜像窗口：id={win.id} 位置=({win.x:.0f},{win.y:.0f}) 大小={win.w:.0f}x{win.h:.0f}")


def cmd_shot(args) -> None:
    win = front_window()
    start = time.perf_counter()
    img = capture(win, args.output)
    ms = (time.perf_counter() - start) * 1000
    print(f"已保存 {args.output}：{img.width}x{img.height}，用时 {ms:.0f} ms")
    if np.asarray(img).std() < 2:
        print("警告：画面几乎是纯色，可能没有真正截到内容。")
    go_home(win.pid)


def cmd_click(args) -> None:
    if not args.dry_run and not Quartz.CGPreflightPostEventAccess():
        sys.exit("没有模拟点击权限：系统设置 → 隐私与安全性 → 辅助功能，勾选运行本脚本的 App。")
    win = front_window()

    before = capture(win, OUT / "before.png")
    x, y = to_screen(win, before, args.x, args.y)
    mark(before, args.x, args.y, OUT / "target.png")
    print(f"截图像素 ({args.x:.0f},{args.y:.0f}) → 屏幕坐标 ({x:.1f},{y:.1f})，落点见 out/target.png")
    if args.dry_run:
        print("dry-run：没有点击。")
        return

    # 没有点击时画面自身的变化，用作对照（广告、动画也会让画面变）
    time.sleep(args.wait)
    baseline_img = capture(win, OUT / "before.png")
    r = max(20, before.width // 14)
    box = tuple(
        int(v)
        for v in (
            max(0, args.x - r),
            max(0, args.y - r),
            min(before.width, args.x + r),
            min(before.height, args.y + r),
        )
    )
    idle_local = changed_ratio(before, baseline_img, box)
    idle_all = changed_ratio(before, baseline_img)

    # 从切到前台到现在已过了一会儿，再确认一次，避免点到别的 App 上
    if not in_front(win):
        sys.exit("点击前镜像窗口被挡住或移动了，已取消点击。")
    post_click(x, y)
    time.sleep(args.wait)
    after = capture(win, OUT / "after.png")
    if after.size != baseline_img.size:
        sys.exit("点击前后窗口尺寸变了，无法比较，请看 out/after.png。")
    print(f"落点附近变化：{changed_ratio(baseline_img, after, box):.1%}（不点击时 {idle_local:.1%}）")
    print(f"整个画面变化：{changed_ratio(baseline_img, after):.1%}（不点击时 {idle_all:.1%}）")
    print("对比 out/before.png 和 out/after.png 确认是否点中。")
    go_home(win.pid)


def main() -> None:
    parser = argparse.ArgumentParser(description="验证 iPhone 镜像窗口的截图和点击")
    sub = parser.add_subparsers(required=True)

    sub.add_parser("check", help="检查权限和窗口").set_defaults(func=cmd_check)

    shot = sub.add_parser("shot", help="截图")
    shot.add_argument("-o", "--output", type=Path, default=OUT / "shot.png")
    shot.set_defaults(func=cmd_shot)

    click = sub.add_parser("click", help="点击截图上的某个像素")
    click.add_argument("x", type=float)
    click.add_argument("y", type=float)
    click.add_argument("--dry-run", action="store_true", help="只标出落点，不点击")
    click.add_argument("--wait", type=float, default=0.8, help="点击后等待动画的秒数")
    click.set_defaults(func=cmd_click)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
