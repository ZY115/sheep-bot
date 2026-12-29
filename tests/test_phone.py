"""真机接口：用替身代替系统调用，检查坐标换算，以及各种必须停手的情况。"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import mirror
import play
from mirror import Window
from player import Stop

DATA = Path(__file__).parent / "data"
WIN = Window(id=7, pid=42, x=700, y=100, w=396, h=869)
IMG = np.full((1738, 792, 3), 200, np.uint8)


class Desk:
    """一张假桌面：记录点击，可以随时挪鼠标、换窗口。"""

    def __init__(self, monkeypatch, permission=True, fast=IMG):
        import Quartz

        self.mouse, self.front, self.clicks, self.allowed = (5.0, 5.0), True, [], permission
        self.snaps, self.banners = 0, []
        monkeypatch.setattr(Quartz, "CGPreflightScreenCaptureAccess", lambda: True)
        monkeypatch.setattr(Quartz, "CGPreflightPostEventAccess", lambda: self.allowed)
        monkeypatch.setattr(mirror, "front_window", lambda: WIN)
        monkeypatch.setattr(mirror, "survey", lambda win: (self.front, self.banners))
        monkeypatch.setattr(mirror, "post_move", self._move)
        monkeypatch.setattr(mirror, "capture", self._capture)
        monkeypatch.setattr(mirror, "grab", lambda win: fast)
        monkeypatch.setattr(mirror, "post_click", self._click)
        monkeypatch.setattr(play.Phone, "_mouse", lambda phone: self.mouse)

    def _capture(self, win, path, *, timeout=None):
        self.snaps += 1
        return Image.fromarray(IMG)

    def _move(self, x, y):
        self.mouse = (round(x), round(y))

    def _click(self, x, y, hold, ready):
        self.clicks.append((x, y))
        self.held = hold
        self.mouse = (round(x), round(y))  # 系统会把鼠标位置取整


def test_click_lands_on_the_right_screen_point(monkeypatch):
    desk = Desk(monkeypatch)
    phone = play.Phone()
    phone.capture()
    phone.click(396, 869)  # 截图正中间
    assert desk.clicks == [(700 + 198, 100 + 434.5)]
    quick, phone.gentle = desk.held, True
    phone.click(0, 0)  # 鼠标没被动过，可以继续点
    assert desk.clicks[-1] == (700, 100) and desk.held > quick


def test_moving_the_mouse_stops(monkeypatch):
    desk = Desk(monkeypatch)
    phone = play.Phone()
    phone.capture()
    phone.click(100, 100)
    desk.mouse = (desk.mouse[0] + 30, desk.mouse[1])
    with pytest.raises(Stop, match="鼠标"):
        phone.click(100, 100)
    assert len(desk.clicks) == 1
    phone.resume()  # 用户用完道具回来，重新开始计
    phone.click(100, 100)
    assert len(desk.clicks) == 2


def test_a_blink_is_not_leaving(monkeypatch):
    """别的窗口闪了一下，马上又没了：接着点。过半秒还不在最前面，才当成用户切走了。"""
    desk, looks, now = Desk(monkeypatch), [], [0.0]
    monkeypatch.setattr(play.Phone, "sleep", lambda self, s: now.__setitem__(0, now[0] + s))
    phone = play.Phone()
    phone.capture()
    monkeypatch.setattr(mirror, "survey", lambda win: (looks.append(1) or len(looks) > 1, []))
    phone.click(100, 100)
    assert len(desk.clicks) == 1 and len(looks) == 2 and now[0] == 0.5
    monkeypatch.setattr(mirror, "survey", lambda win: (False, []))
    with pytest.raises(Stop, match="切到了别的"):
        phone.click(100, 100)
    assert len(desk.clicks) == 1


def test_user_takes_over_the_mouse(monkeypatch):
    """请用户自己用道具的时候：鼠标随便动，还要知道他点了画面上的哪里。"""
    import Quartz

    desk, down = Desk(monkeypatch), [False]
    monkeypatch.setattr(Quartz, "CGEventSourceButtonState", lambda state, button: down[0])
    phone = play.Phone()
    phone.capture()
    phone.click(100, 100)
    phone.rest()
    desk.mouse = (700 + 198, 100 + 434.5)
    assert phone.finger() == (False, (396, 869))
    down[0] = True
    assert phone.finger() == (True, (396, 869))
    phone.click(100, 100)  # 用户动过鼠标，但说好了不算
    assert len(desk.clicks) == 2


def test_never_grabs_the_window_while_the_user_is_typing(monkeypatch):
    """用户正在别的 App 里打字：等手停下来再把镜像切到前面，不然后面的字会打进手机里。"""
    import Quartz

    desk, now = Desk(monkeypatch), [100.0]
    phone = play.Phone()
    phone.clock, phone.sleep = lambda: now[0], lambda s: now.__setitem__(0, now[0] + s)
    switched = []
    monkeypatch.setattr(mirror, "front_window", lambda: switched.append(now[0]) or WIN)
    monkeypatch.setattr(Quartz, "CGEventSourceSecondsSinceLastEventType", lambda state, kind: max(0.0, now[0] - 112))  # 一直敲到第 112 秒
    phone.resume()
    assert switched == [100.0]  # 镜像本来就在最前面：不用等
    desk.front = False
    phone.resume()
    assert 113.9 < switched[1] < 114.5


def test_going_back_to_the_terminal(monkeypatch):
    """打完以后把终端切回台前；用户已经切到别的 App 了，或者不知道是在哪里运行的，就不动。"""
    from types import SimpleNamespace

    ran, top = [], [WIN]
    monkeypatch.setattr(mirror, "onscreen_windows", lambda: top)
    monkeypatch.setattr(mirror.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or SimpleNamespace(returncode=0))
    for name, value, home in (("__CFBundleIdentifier", "com.apple.Terminal", "com.apple.Terminal"), ("TERM_PROGRAM", "Apple_Terminal", "com.apple.Terminal"), ("TERM_PROGRAM", "别的", "")):
        monkeypatch.delenv("__CFBundleIdentifier", raising=False)
        monkeypatch.setenv(name, value)
        assert mirror.home_app() == home
        assert mirror.go_home(WIN.pid) == bool(home)
    assert ran == [["open", "-b", "com.apple.Terminal"]] * 2 and not mirror.go_home(WIN.pid, mirror.BUNDLE_ID)
    top[:] = [Window(9, 50, 0, 0, 500, 500), WIN]
    assert not mirror.go_home(WIN.pid, "com.apple.Terminal") and len(ran) == 2


def test_failing_to_connect_also_goes_back(monkeypatch):
    """镜像已经切到台前了，却截不了图：要把终端切回来，不然看不到写了什么。"""

    def broken():
        raise SystemExit("截图失败")

    ran = []
    monkeypatch.setattr(play, "Phone", broken)
    monkeypatch.setattr(mirror, "go_home", lambda *a: ran.append(a))
    with pytest.raises(SystemExit, match="截图失败"):
        play.connect()
    assert ran == [()]


def test_other_app_in_front_stops(monkeypatch):
    desk = Desk(monkeypatch)
    phone = play.Phone()
    phone.capture()
    desk.front = False
    with pytest.raises(Stop, match="切到了别的 App"):
        phone.click(100, 100)
    assert desk.clicks == []


def test_no_permission_never_clicks(monkeypatch):
    desk = Desk(monkeypatch, permission=False)
    phone = play.Phone()
    phone.capture()
    with pytest.raises(Stop, match="辅助功能"):
        phone.click(100, 100)
    assert desk.clicks == []


@pytest.mark.parametrize("fast", [None, IMG[:100], np.zeros_like(IMG)])
def test_falls_back_when_quick_capture_is_unusable(monkeypatch, fast):
    desk = Desk(monkeypatch, fast=fast)
    phone = play.Phone()
    assert not phone.fast
    before = desk.snaps
    assert (phone.capture() == IMG).all() and desk.snaps == before + 1


def test_quick_capture_is_used_when_it_matches(monkeypatch):
    desk = Desk(monkeypatch)
    phone = play.Phone()
    before = desk.snaps
    phone.capture()
    assert phone.fast and desk.snaps == before


def test_colours_do_not_depend_on_the_display(tmp_path):
    """同一个画面，存成 Display P3（MacBook 屏幕）以后读回来，应该和标准色彩下一样。"""
    import Quartz
    from Foundation import NSURL

    want = np.zeros((40, 60, 3), np.uint8)
    want[:, :20], want[:, 20:40], want[:, 40:] = (248, 252, 217), (196, 248, 143), (25, 32, 3)  # 牌面、草地、描边
    Image.fromarray(want).save(tmp_path / "srgb.png")
    assert np.abs(mirror.load(tmp_path / "srgb.png").astype(int) - want).max() <= 1

    raw, p3 = np.zeros((40, 60, 4), np.uint8), Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceDisplayP3)
    canvas = Quartz.CGBitmapContextCreate(raw, 60, 40, 8, 240, p3, Quartz.kCGImageAlphaNoneSkipLast)
    source = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(tmp_path / "srgb.png")), None)
    Quartz.CGContextDrawImage(canvas, Quartz.CGRectMake(0, 0, 60, 40), Quartz.CGImageSourceCreateImageAtIndex(source, 0, None))
    assert np.abs(raw[..., :3].astype(int) - want).max() > 5  # 不换算的话颜色确实不一样
    assert np.abs(mirror.pixels(Quartz.CGBitmapContextCreateImage(canvas)).astype(int) - want).max() <= 2


@pytest.mark.parametrize("name, lit", [("level1.png", 9), ("level2.png", 30)])
def test_scan_on_a_saved_screenshot(name, lit, tmp_path, monkeypatch, capsys):
    """对着真机的截图跑一遍 scan --image：不碰手机，也不点击。"""
    monkeypatch.setattr(play, "OUT", tmp_path)
    monkeypatch.setattr("sys.argv", ["play.py", "scan", "--image", str(DATA / name)])
    play.main()
    assert f"能点的牌 {lit} 张" in capsys.readouterr().out
    assert (tmp_path / "scan.png").exists() and (tmp_path / "kinds.png").exists()


def test_waits_for_a_notification_to_leave(monkeypatch):
    """镜像窗口上正好盖着一条通知：不点开它，先把鼠标挪开，等它收起来再点。本来就在那里的窗口不管。"""
    desk, now = Desk(monkeypatch), [0.0]
    banner = Window(id=9, pid=1, x=860, y=80, w=360, h=90)
    old = Window(id=8, pid=1, x=0, y=0, w=4000, h=4000)
    desk.banners = [old]
    phone = play.Phone()

    def sleep(self, s):
        now[0] += s
        if now[0] > 3 and banner in desk.banners:
            desk.banners.remove(banner)

    monkeypatch.setattr(play.Phone, "sleep", sleep)
    monkeypatch.setattr(play.Phone, "clock", lambda self: now[0])
    phone.capture()
    phone.click(400, 60)
    desk.banners.append(banner)
    phone.click(100, 800)  # 不在通知下面：照点
    assert now[0] == 0 and len(desk.clicks) == 2
    phone.click(400, 60)
    assert now[0] > 3 and len(desk.clicks) == 3
    phone.click(400, 60)
    assert len(desk.clicks) == 4


CARD = Window(id=9, pid=1, x=860, y=80, w=360, h=90)


def waiting(monkeypatch, leave=None):
    """一张假桌面，一块表。leave(desk, now)：每次等待以后问一次，通知该不该收起来了。"""
    desk, now = Desk(monkeypatch), [0.0]

    def sleep(self, s):
        now[0] += s
        if leave and CARD in desk.banners and leave(desk, now[0]):
            desk.banners.remove(CARD)

    monkeypatch.setattr(play.Phone, "sleep", sleep)
    monkeypatch.setattr(play.Phone, "clock", lambda self: now[0])
    return desk, now


def test_mouse_resting_on_a_notification_is_moved_away(monkeypatch):
    """还一下都没点过，鼠标正好停在通知上：鼠标停着它就不收，所以要先挪开。"""
    over = lambda p: CARD.x < p[0] < CARD.x + CARD.w and CARD.y < p[1] < CARD.y + CARD.h
    desk, now = waiting(monkeypatch, lambda desk, t: t > 5 and not over(desk.mouse))
    phone, desk.mouse, desk.banners = play.Phone(), (900.0, 110.0), [CARD]
    phone.capture()
    phone.click(400, 60)
    assert 5 < now[0] < 7 and len(desk.clicks) == 1


def test_never_opens_a_notification(monkeypatch):
    """要手动关的那种通知一直盖着：等一分钟就停下来说清楚，不能点下去。启动时就在那里的也一样。"""
    desk, now = waiting(monkeypatch)
    desk.banners = [CARD]
    phone = play.Phone()
    phone.capture()
    phone.click(100, 800)  # 不在它下面：照点
    with pytest.raises(Stop, match="通知"):
        phone.click(400, 60)
    assert 60 < now[0] < 62 and len(desk.clicks) == 1


def test_user_moving_the_mouse_while_a_notification_is_up_stops(monkeypatch):
    """正在等通知收起来、程序刚把鼠标挪开，用户也动了鼠标：要看得出来，马上停。"""
    desk, now = waiting(monkeypatch, lambda desk, t: setattr(desk, "mouse", (300.0, 300.0)) or t > 3)
    phone, desk.banners = play.Phone(), [CARD]
    phone.capture()
    with pytest.raises(Stop, match="鼠标"):
        phone.click(400, 60)
    assert now[0] < 1 and not desk.clicks


def test_window_that_never_leaves_is_ignored(monkeypatch):
    """通知中心留下一个看不见的空窗口：等一次就够了，不会每一下都等。"""
    desk, now = Desk(monkeypatch), [0.0]
    phone = play.Phone()
    monkeypatch.setattr(play.Phone, "sleep", lambda self, s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(play.Phone, "clock", lambda self: now[0])
    phone.capture()
    desk.banners = [Window(id=9, pid=1, x=0, y=0, w=4000, h=4000)]
    phone.click(400, 60)
    assert 8 < now[0] < 10
    phone.click(400, 90)
    assert now[0] < 10 and len(desk.clicks) == 2
    desk.front = False
    with pytest.raises(Stop, match="挡住"):
        phone.click(400, 90)


def test_survey_tells_windows_apart(monkeypatch):
    """窗口列表里：最前面的普通窗口是不是镜像，哪些是通知横幅。桌面小组件在最底层，不算。"""
    import Quartz

    def info(n, pid, layer, x=0.0):
        return {"kCGWindowNumber": n, "kCGWindowOwnerPID": pid, "kCGWindowLayer": layer, "kCGWindowBounds": dict(X=x, Y=1.0, Width=300.0, Height=600.0)}

    rows = [info(3, 77, 25), info(4, 55, 25), info(1, 42, 0), info(2, 50, 0), info(5, 77, -2147483601)]
    monkeypatch.setattr(Quartz, "CGWindowListCopyWindowInfo", lambda *a: rows)
    monkeypatch.setattr(mirror, "notice_pids", lambda: {77})
    win = Window(1, 42, 0.0, 1.0, 300.0, 600.0)
    front, banners = mirror.survey(win)
    assert front and [b.id for b in banners] == [3] and mirror.in_front(win)
    assert not mirror.survey(Window(1, 42, 9.0, 1.0, 300.0, 600.0))[0]
    rows.insert(0, info(6, 50, 0))
    assert not mirror.in_front(win)
