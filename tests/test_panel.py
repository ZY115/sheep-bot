"""小窗：写什么、放在哪，以及它坏了也不影响玩。这里不会真的打开窗口。"""

import time
from types import SimpleNamespace

import pytest

import panel
import play
from fakegame import FILE, FakePhone, Look, Shop
from panel import GAP, WIDTH, Panel, State, place
from test_items import LOOK, ORDER, STUCK, run_go


def texts(state: State, clock: float = 10.0) -> str:
    return "\n".join(f"{r.text} {r.right}" for r in state.rows(clock, 0.0))


class Spy(Panel):
    """记下发给小窗的话。"""

    def __init__(self, win=None, home=""):
        super().__init__(None)
        self.sent = Spy.last = []

    def _send(self, **what):
        self.sent.append(what)


def test_goes_beside_the_mirror():
    area, size = (0, 33, 1512, 982), (WIDTH, 200)
    assert place((60, 60, 393, 862), size, area) == (60 + 393 + GAP, 60)  # 右边有地方
    assert place((1100, 60, 393, 862), size, area) == (1100 - GAP - WIDTH, 60)  # 右边放不下，放左边
    assert place((560, 900, 393, 862), size, area) == (560 + 393 + GAP, 982 - 200)  # 不会伸到屏幕外面
    assert place((222, 38, 1290, 944), size, area) == (0, 38)  # 两边都放不下，贴着宽的那一边
    x, y = place((1600, 100, 393, 862), size, (1512, 0, 3000, 1000))  # 在另一块屏幕上
    assert (x, y) == (1600 + 393 + GAP, 100)


def test_shows_progress_and_what_it_needs():
    s = State()
    assert "正在看画面" in texts(s)
    s.take({"now": {"level": "第二关", "game": 2, "steps": 123, "left": 153, "bar": 3, "chance": "估计胜率 97.5%"}}, 1)
    s.take({"say": "  走不下去了，自动用“移出”。"}, 2)
    said = texts(s, 65)
    assert all(t in said for t in ("第二关 · 第 2 局", "1:05", "约剩 153 张", "走了 123 步", "走不下去了，自动用“移出”。"))
    assert "槽里" not in said and "胜率" not in said
    assert [r.part for r in s.rows(65, 0) if r.part is not None] == [123 / 276]
    s.take({"say": "\a  只能看广告，请你自己用一次“移出”。"}, 70)
    said = texts(s, 82)
    assert "要你帮个忙" in said and "只能看广告，请你自己用一次“移出”。" in said and "已经等了 12 秒" in said and "\a" not in said
    s.take({"now": {"game": 2}}, 83)
    assert s.ask  # 还没开始走，提示要留着
    s.take({"now": {"steps": 126, "left": 150}}, 84)
    assert not s.ask and "约剩 150 张" in texts(s)
    s.take({"end": "", "good": True, "back": True}, 90)
    assert "打完了" in texts(s, 300) and "1:30" in texts(s, 300) and s.back  # 没写最后一句，就用刚才说的；时间停在打完的时候


def test_only_the_latest_lines_are_kept():
    s = State()
    for i in range(20):
        s.take({"say": f"  第一行 {i}\n第二行 {i}"}, i)
    said = texts(s)
    assert "第二行 19" in said and "第一行 19" in said and "第一行 16" not in said
    s.take({"end": "第二行 19", "good": False}, 30)
    assert texts(s).count("第二行 19") == 1 and "停下来了" in texts(s)


@pytest.mark.parametrize("child", ["raise SystemExit(1)", "import time; time.sleep(60)"], ids=["一开就崩了", "卡住了"])
def test_a_broken_panel_never_gets_in_the_way(child, tmp_path, monkeypatch, capsys):
    script = tmp_path / "child.py"
    script.write_text(child)
    monkeypatch.setattr(panel, "__file__", str(script))
    say = Panel(SimpleNamespace(pid=1), "")
    try:
        assert say.pipe is not None
        time.sleep(0.5)
        begin = time.monotonic()
        for i in range(1500):
            say(f"第 {i} 句 " + "字" * 40)
            say.progress(f"第 {i} 步", steps=i, left=9)
        assert time.monotonic() - begin < 2 and say.pipe is None and not say.close("完")
        assert capsys.readouterr().out.count("\n") == 3000  # 终端上一句不少
    finally:
        say.child.kill()
        say.child.wait()


def test_without_a_window_it_only_prints(capsys):
    say = Panel(None)
    say("你好")
    say.progress("第 1 步", steps=1)
    say.show(level="第一关")
    assert not say.close("完") and capsys.readouterr().out == "你好\n第 1 步\n"


def follow(sent: list[dict]) -> tuple[State, list[State]]:
    """把发给小窗的话重放一遍。返回最后的样子，以及每次要帮忙时的样子。"""
    s, asks = State(), []
    for i, m in enumerate(sent):
        s.take(m, float(i))
        if "\a" in m.get("say", ""):
            asks.append(s.ask)
    return s, asks


def test_go_tells_the_panel_everything(tmp_path, monkeypatch, capsys):
    """从头打到尾：小窗上有关数、步数、还剩几张；自己用道具的事也写着。"""
    monkeypatch.setattr(play, "Panel", Spy)
    phone = FakePhone([(x, y, z, k) for (x, y, z, _), k in zip(STUCK, ORDER)], Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch)
    end, asks = follow(Spy.last)
    assert phone.status == "won" and not asks and end.end == "没有看到下一关，结束。" and end.good and end.back
    assert end.now["steps"] > 0 and any("自动用" in m.get("say", "") for m in Spy.last)
    steps = [m["now"]["steps"] for m in Spy.last if "steps" in m.get("now", {})]
    assert steps == sorted(steps) and "约剩" in capsys.readouterr().out and not any("约剩" in m.get("say", "") for m in Spy.last)  # 数字另有地方写，不用再写一遍


def test_help_shows_up_and_goes_away(tmp_path, monkeypatch):
    """只能看广告时请用户来：小窗上写着要做什么，弄好接着玩以后就收回去。"""
    from test_items import Hand

    monkeypatch.setattr(play, "Panel", Spy)
    phone = FakePhone([(x, y, z, k) for (x, y, z, _), k in zip(STUCK, ORDER)], Look(**LOOK), shop=Shop(offer=("看视频获取",), extra={"看视频获取": "用"}))
    phone.hand = Hand(phone, "看视频获取")
    run_go(phone, tmp_path, monkeypatch)
    end, asks = follow(Spy.last)
    assert phone.status == "won" and FILE not in phone.sent and asks and all("请你在镜像窗口里" in a for a in asks) and not end.ask


def test_who_stopped_it_decides_whether_the_terminal_comes_back(tmp_path, monkeypatch):
    """用户自己动了鼠标、切走了，就别去抢他的窗口；别的情况停下来，才把终端切回来。"""
    for error, back in ((play.Halt("你动了鼠标，已停止。"), False), (KeyboardInterrupt(), False), (play.Stop("有一条通知一直盖着。"), True), (ValueError("坏了"), True)):
        monkeypatch.setattr(play, "Panel", Spy)
        home, phone = [], FakePhone([(0, 0, 0, 0)], Look(**LOOK))
        phone.win, phone.m = SimpleNamespace(pid=7), SimpleNamespace(home_app=lambda: "终端", go_home=home.append)

        def broken(*_, e=error):
            raise e

        monkeypatch.setattr(play, "run", broken)
        with pytest.raises((SystemExit, ValueError)):
            run_go(phone, tmp_path, monkeypatch)
        assert Spy.last[-1]["back"] is back and not Spy.last[-1]["good"], error
        assert home == ([7] if back else []), error  # 小窗没开成，得自己切


def test_goes_back_only_if_nobody_did_anything():
    """结束以后没人动，才把终端切回来。用键盘切走过、动过鼠标，哪怕镜像后来又在最前面（马上又开了一局），也不再切。"""

    def ended(back=True, moves=None, away=(0, 0)):
        state, out = State(), []
        state.take({"end": "停了", "good": False, "back": back}, 100.0)
        for k in range(200):
            t = 100 + k / 10
            if what := state.leave(t, not away[0] <= t < away[1], (500, 500) if not moves or t < moves else (520, 500)):
                out.append((what, round(t, 1)))
                if what == "收起":
                    break
        return out

    assert ended() == [("回去", 106.1), ("收起", 115.1)]
    assert ended(back=False) == ended(moves=103.0) == ended(away=(102, 104)) == [("收起", 115.1)]
