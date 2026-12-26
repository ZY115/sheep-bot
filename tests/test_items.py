"""自动用道具：在仿真手机上走弹窗、分享、复活，以及弄不了的时候请用户来。"""

import json
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import play
from fakegame import FILE, REAL, FakePhone, Look, Shop, Word, daily_shape, deal
from guide import Guide, done, pick
from items import Helper, Reader, Text, blur, buttons, choose, floor, in_wechat, spell
from player import Halt, Player, Stop, names
from solver import Answer
from test_player import LOOK, STUCK, forced
from vision import Face, small

SAY = lambda *a: None
spent = lambda phone: not any(n for name, n in phone.items.items() if name != "撤回")  # 复活以后槽里没有刚点的牌，“撤回”用不上，剩着是正常的
HARD = forced(11)  # 四个道具都用上也打不通
DATA = play.HERE / "tests" / "data"


def words(phone):
    """假的文字识别：直接告诉它屏幕上写着什么。"""
    read = lambda img: [Text(q.text, q.x - q.size * len(q.text) / 2, q.y - q.size / 2, q.size * len(q.text), q.size) for q in phone.words() if q.text]
    return read


def set_up(shop, tmp_path=None, tiles=HARD, look=None, say=SAY, **kw):
    phone = FakePhone(tiles, look or Look(**LOOK), shop=shop)
    helper = Helper(phone, words(phone), say, log=tmp_path and tmp_path / "log", home=tmp_path)
    return phone, helper, Player(phone, seconds=20.0, rollouts=300, threads=1, say=say, on_stuck=helper, **kw)


def finish(p) -> str:
    """一直玩到打通，或者道具全用完。"""
    try:
        return p.play()
    except Stop as e:
        return str(e)


@pytest.mark.parametrize("shop", [
    Shop(),
    Shop(offer=("看视频获取", "分享给好友")),
    Shop(twice=True, recent=("一家人", FILE)),
    Shop(offer=("免费使用",)),
], ids=["分享", "也能看视频", "分享完还要再按一次", "免费"])  # fmt: skip
def test_uses_every_item_by_itself(shop):
    """必然卡住的一关：道具一个个自己用上，只分享给文件传输助手；没有用得上的了才停。"""
    phone, helper, p = set_up(shop)
    said = []
    helper.say = said.append
    assert "走不下去" in finish(p)
    assert spent(phone) and (p.moves, p.shuffles, p.undos) == (0, 0, phone.items["撤回"]) and p.revived
    assert set(phone.sent) == ({FILE} if any("分享" in t for t in shop.offer) else set())
    assert len(phone.sent) in (0, 4 - phone.items["撤回"]) and phone.under != "买" and phone.page != "输了"
    assert not any("请你" in t for t in said) and "没有用得上的道具了" in said[-1]
    assert len(phone.bar) == 6 and phone.status == "playing"  # 没有点到输


def test_shuffle_that_changes_nothing_visible_still_counts():
    """洗牌以后露在外面的牌正好没变：按钮变暗了就是用过了，不能白等，也不能再照洗牌前的图案打。"""
    phone, helper, p = set_up(Shop())
    asked, phone.use_shuffle = [], lambda: phone.items.update(洗牌=0)
    helper.ask = lambda name, why, shut=False: asked.append(why)
    finish(p)
    assert not asked and p.shuffles == 0 and p.world.mixed


def test_notices_a_shuffle_done_by_the_user_that_changes_nothing_visible():
    """同样的情形，只是洗牌是用户自己弄的（要看广告）：也要马上看出来，接着玩。"""
    said = []
    phone, helper, p = set_up(Shop(offer=("看视频获取",), extra={"看视频获取": "用"}), say=said.append)
    phone.use_shuffle, phone.hand = lambda: phone.items.update(洗牌=0), Hand(phone, "看视频获取")
    finish(p)
    assert p.world.mixed and p.used.count("洗牌") == 1 and not any("拿不到" in t for t in said)


def test_leaves_long_enough_for_the_share_to_count():
    phone, _, p = set_up(Shop(stay=3.9))
    finish(p)
    assert len(phone.sent) == 4 - phone.items["撤回"] and spent(phone)


def test_wins_with_items(tmp_path):
    """先来六张不一样的，后面才一对对地来：移出一次就能打通。"""
    order = [0, 1, 2, 3, 4, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0]
    phone, _, p = set_up(Shop(), tmp_path, tiles=[(x, y, z, k) for (x, y, z, _), k in zip(STUCK, order)])
    assert p.play() == "won" == phone.status and phone.sent
    shots = list((tmp_path / "log").glob("道具*.jpg"))
    assert len(shots) >= 2  # 每一步都留了截图


class Hand:
    """假装的用户：弹窗上有 text 这几个字就点一下，别的不管。"""

    def __init__(self, phone, text):
        self.text, self.did = text, []

    def __call__(self, phone):
        for q in phone.words():
            if q.text == self.text:
                self.did.append(q.text)
                return q.x, q.y
        return None


def test_waits_until_the_buttons_are_uncovered():
    """微信的“转发截图”正好盖住了半个“洗牌”：等它自己消失，不用麻烦用户。"""
    phone, helper, p = set_up(Shop())
    asked, until, real = [], [0.0], phone.capture

    def capture():
        img = np.array(real())
        if len(phone.bar) == 6 and not until[0]:
            until[0] = phone.now + 5
        if phone.now < until[0]:
            x, y = phone._buttons()["洗牌"]
            img[int(y) - 120 :, int(x) - 10 :] = 255
        return img

    phone.capture, helper.ask = capture, lambda name, why, shut=False: asked.append(why)
    assert "走不下去" in finish(p)
    assert until[0] and not asked and spent(phone)


def test_never_touches_the_forward_screenshot_bubble():
    """微信的“转发截图”一直不走，盖在“撤回”和“洗牌”之间（位置照真机量的）：道具照样自己用上，一下也不碰它。"""
    phone, helper, p = set_up(Shop())
    asked, hits, real, click, said = [], [], phone.capture, phone.click, phone.words
    bx, by = phone._buttons()["洗牌"]
    box = bx - 142, by - 86, bx + 98, by - 16

    def capture():
        img = np.array(real())
        cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 255), -1)
        return img

    def tap(x, y):
        hits.append((x, y)) if box[0] - 8 < x < box[2] + 8 and box[1] - 8 < y < box[3] + 8 else None
        click(x, y)

    phone.capture, phone.click, helper.ask = capture, tap, lambda name, why, shut=False: asked.append(why)
    phone.words = lambda: [*said(), Word("转发截图", (box[0] + box[2]) / 2 - 20, (box[1] + box[3]) / 2, 40)]
    assert all(ready for *_, ready in buttons(capture()).values()) and len(buttons(capture())) == 3
    assert "走不下去" in finish(p)
    assert not hits and not asked and spent(phone) and set(phone.sent) == {FILE}


def run_go(phone, tmp_path, monkeypatch, *args) -> None:
    """照用户的用法运行 play.py go。"""
    phone.fast = True
    for name, new in dict(Phone=lambda: phone, Reader=lambda: words(phone), HERE=tmp_path, OUT=tmp_path / "out", DATA=tmp_path / "layouts").items():
        monkeypatch.setattr(play, name, new)
    monkeypatch.setattr(play, "subprocess", SimpleNamespace(Popen=lambda *a: None))
    monkeypatch.setattr("sys.argv", ["play.py", "go", *args])
    play.main()


def test_go_from_start_to_finish(tmp_path, monkeypatch, capsys):
    """照用户的用法，从 play.py go 开始：卡住了自己用道具、只分享给文件传输助手，打通以后等不到下一关就结束。"""
    phone = FakePhone([(x, y, z, k) for (x, y, z, _), k in zip(STUCK, ORDER)], Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and "自动用" in said and "消完了" in said and "没有看到下一关" in said
    assert phone.sent and set(phone.sent) == {FILE}
    assert list((tmp_path / "out" / "runs").glob("*/道具*-发送.jpg")) and not (tmp_path / "layouts" / "session.pkl").exists()


def test_both_levels_in_a_row(tmp_path, monkeypatch, capsys):
    """认得出是第几关：第一关打完自己等第二关，中间不用请人；第二关打完就结束，不再等下一关。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    phone.next_level = [(x, y, z, 4 - k) for x, y, z, k in EASY]
    monkeypatch.setattr(play, "stage", lambda img: (1, 2) if phone.next_level else (2, 2))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.next_level is None and "两关都打完了" in said
    assert "没有看到下一关" not in said and "请在镜像窗口里" not in said and "  点“" not in said
    scores = [json.loads(line) for line in (tmp_path / "out" / "成绩.jsonl").open()]
    assert [(s["level"], s["result"], s["steps"]) for s in scores] == [([1, 2], "won", len(EASY)), ([2, 2], "won", len(EASY))]


def test_only_an_ad_is_left_to_the_user():
    """只能看广告的时候，请用户自己来；用户弄好以后自己接着玩，不用按任何键。"""
    shop = Shop(offer=("看视频获取",), extra={"看视频获取": "用"})  # 用户看完了广告
    said = []
    phone, helper, p = set_up(shop, say=said.append)
    phone.hand = Hand(phone, "看视频获取")
    assert "走不下去" in finish(p)
    assert sum("请你" in t for t in said) == 4 - phone.items["撤回"] and phone.sent == []
    assert spent(phone)


def test_learns_an_unknown_button_from_the_user(tmp_path):
    """弹窗上的按钮不认识：第一次请用户点，记下来，以后自己点。"""
    shop, said = Shop(offer=("收入囊中",)), []
    phone, helper, p = set_up(shop, tmp_path, say=said.append)
    phone.hand = Hand(phone, "收入囊中")
    finish(p)
    assert sum("请你" in t for t in said) == 1 and phone.hand.did == ["收入囊中"]
    assert spent(phone)
    assert json.loads((tmp_path / "items.json").read_text()) == {"收入囊中": False}
    phone, helper, p = set_up(shop, tmp_path, say=said.append)  # 下一次运行也还记得
    finish(p)
    assert sum("请你" in t for t in said) == 1 and spent(phone)


@pytest.mark.parametrize("shop", [
    Shop(opens="小明"),  # 点的是文件传输助手，确认框里却是别人
    Shop(chats=("小明", "一家人")),  # 列表里没有
    Shop(chats=("小明", FILE, FILE)),  # 有两个同名的，分不清
], ids=["换了人", "找不到", "两个同名"])  # fmt: skip
def test_never_sends_to_anyone_else(shop):
    phone, helper, p = set_up(shop)
    asked = []
    helper.ask = lambda name, why, shut=False: asked.append(name)
    assert "走不下去" in finish(p)
    assert phone.sent == [] and len(asked) == 2  # 请用户自己用；没等到，再请用户把选人的界面关掉


def test_does_without_items_nobody_can_get():
    """只能看广告，又没有人来：等一会儿就关掉弹窗，换别的道具；都拿不到才认输。第一次没等到人，后面就不多等了。"""
    phone, helper, p = set_up(Shop(offer=("看广告",), shut="取消"))
    assert "走不下去" in finish(p)
    assert 180 < phone.clock() < 300 and phone.items == {"移出": 1, "撤回": 1, "洗牌": 1, "复活": 1} and phone.sent == []
    assert p.denied == {"移出", "撤回", "洗牌", "复活"} - ({"复活"} - p.denied) and phone.page == "弹窗" and phone.under == "复活"


ORDER = [0, 1, 2, 3, 4, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0]  # STUCK 照这样发牌，用一次“移出”就能打通


def test_popup_that_cannot_be_closed_ends_the_game():
    """弹窗只有一个读不出来的 ×：没有人在，就多等一会儿，最后才算输。"""
    phone, helper, p = set_up(Shop(offer=("看广告",)))
    assert "走不下去" in finish(p)
    assert 1080 < phone.clock() < 1120 and all(phone.items.values()) and phone.sent == []


@pytest.mark.parametrize("closes", [False, True], ids=["看完广告", "只是关掉"])
def test_waits_for_the_user_when_a_popup_cannot_be_closed(closes):
    """用户过了 4 分钟才回来，看完广告把道具用上了，或者只是把弹窗关掉：都从这里接着玩，这一局不能算输。"""
    phone, helper, p = set_up(Shop(offer=("看视频获取",)), tiles=[(x, y, z, k) for (x, y, z, _), k in zip(STUCK, ORDER)])
    sleep, back = phone.sleep, []

    def later(s):
        sleep(s)
        if phone.now > 240 and phone.page == "弹窗" and not back:
            back.append(phone.under)
            if closes:
                phone.page, phone.shop = "", Shop()  # 之后分享就行了
            else:
                phone._gain(phone.under)

    phone.sleep = later
    assert finish(p) == "won" and phone.games == 1 and back == ["移出"] and p.denied == ({"移出"} if closes else set())


def test_revive_comes_before_a_worthless_shuffle():
    """只剩复活和洗牌：洗了多半也打不通的话，先复活。可要是一个道具都没拿到过，复活就排在最后，免得白白输掉。"""
    for used, best in ((["移出"], "移出"), ([], "洗牌")):
        phone, helper, p = set_up(Shop())
        p.begin()
        phone.items["移出"], p.used, wish = 0, used, []
        img = phone.capture()
        p.count_items(img)
        p.sober = p.steps, len(p.used), len(p.denied)  # 当作已经仔细看过一遍了
        p.on_stuck = lambda player, name: wish.append(name)
        with pytest.raises(Stop, match="走不下去"):
            p.rescue(img, Answer([], move_out=0.4, shuffle=0.0, undo=-1.0), p.frame.faces)
        assert wish == [best]


@pytest.mark.parametrize("shop, clicks", [
    (Shop(), ["开始游戏", "重新挑战"]),
    (Shop(over=("返回首页",), home="加入羊群"), ["加入羊群", "返回首页", "加入羊群"]),
    (Shop(sure=True), ["开始游戏", "重新挑战", "确定"]),
], ids=["重新挑战", "回首页再进", "还要再问一句"])  # fmt: skip
def test_starts_over_until_it_wins(shop, clicks, tmp_path, monkeypatch, capsys):
    """从首页自己进去；第一局怎么都打不通，道具用完就点满、重新开始；第二局打通。"""
    phone = FakePhone(HARD, Look(**LOOK), shop=shop)
    phone.page, phone.again = "首页", [[(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(9)]]
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 2 and set(phone.sent) == {FILE} and phone.wasted == 0  # 没有隔着弹窗乱点
    guided = [t for t in said.splitlines() if t.startswith("  点“")]
    assert guided == [f"  点“{t}”。" for t in clicks], said
    assert "第 2 局" in said and list((tmp_path / "out" / "runs").glob("*/界面*.jpg"))
    scores = [json.loads(line) for line in (tmp_path / "out" / "成绩.jsonl").open()]
    assert [s["result"] for s in scores] == ["lost", "won"] and {"移出", "复活"} <= set(scores[0]["items"]) and scores[1]["items"] == []


EASY = [(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(15)]


def pop_up(phone, page, after=5):
    """点了 after 下以后，突然冒出一个弹窗。"""
    click, seen = phone.click, []

    def tap(x, y):
        click(x, y)
        if phone.clicks == after and not seen:
            seen.append(page)
            page(phone)

    phone.click = tap


def test_closes_a_surprise_popup_and_plays_on(tmp_path, monkeypatch, capsys):
    """打到一半冒出一个活动公告：自己关掉，接着打完，不看广告，也不会把这一局扔掉。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    pop_up(phone, lambda ph: setattr(ph, "page", "公告"))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and "点“我知道了”" in said and "接着上次的进度" in said
    scores = [json.loads(line) for line in (tmp_path / "out" / "成绩.jsonl").open()]
    assert [(s["result"], s["steps"]) for s in scores] == [("won", 15)]


def test_surprise_defeat_starts_over(tmp_path, monkeypatch, capsys):
    """槽快满的时候游戏说输了，可是程序没料到：也算输，自己重新开始。"""
    monkeypatch.setattr(play.Player, "brim", lambda player: True)
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    phone.again = [EASY]

    def lose(ph):
        ph.status, ph.page = "lost", "输了"

    pop_up(phone, lose)
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 2 and "点“重新挑战”" in said
    scores = [json.loads(line) for line in (tmp_path / "out" / "成绩.jsonl").open()]
    assert [s["result"] for s in scores] == ["lost", "won"]


def test_popup_that_never_goes_away_stops_in_the_end(tmp_path, monkeypatch, capsys):
    """弹窗上没有认得的按钮，也没有人来关：不乱点，等够了就停，还要说清楚是没有人来，不能像打完了一样结束。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop(offer=("看视频领取",)))

    def ad(ph):
        ph.page, ph.under = "弹窗", "移出"

    pop_up(phone, ad)
    monkeypatch.setattr(play.Guide, "ALONE", 5.0)
    monkeypatch.setattr(play.Guide, "WAIT", 60.0)
    with pytest.raises(SystemExit, match="没有人来，已停止"):
        run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "playing" and phone.sent == [] and phone.wasted == 0 and "把弹窗关掉" in capsys.readouterr().out


def test_never_clicks_through_a_popup(tmp_path, monkeypatch, capsys):
    """要复活只能看广告，又没有人来：弹窗还开着就去重新开始，不能隔着弹窗点下面的牌。"""
    phone = FakePhone(HARD, Look(**LOOK), shop=Shop(offer=("看视频复活",)))
    phone.items.update(移出=0, 撤回=0, 洗牌=0)
    phone.again = [[(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(9)]]
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and phone.games == 2 and phone.sent == [] and phone.wasted == 0
    assert "点“重新挑战”" in capsys.readouterr().out


def test_stops_after_the_last_try(tmp_path, monkeypatch):
    phone = FakePhone(HARD, Look(**LOOK), shop=Shop())
    phone.again = [HARD, HARD]
    with pytest.raises(SystemExit, match="走不下去"):
        run_go(phone, tmp_path, monkeypatch, "--tries", "2")
    assert phone.games == 2 and len(phone.again) == 1


def test_does_nothing_outside_the_game(tmp_path, monkeypatch, capsys):
    """手机停在微信聊天里：什么都不点，也不存截图，等用户自己进去。"""
    phone = FakePhone([(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(9)], Look(**LOOK), shop=Shop())
    phone.page, phone.under = "选人", "移出"
    look = phone.capture

    def capture():
        if phone.now > 30:  # 过一会儿用户自己进了关卡
            phone.page = ""
        return look()

    phone.capture = capture
    kept, keep = [], play.Guide.keep
    monkeypatch.setattr(play.Guide, "keep", lambda *a: kept.append(phone.page) or keep(*a))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.sent == [] and "没看到牌" in said and "  点“" not in said
    assert "选人" not in kept


def test_user_who_plays_on_by_hand_is_understood():
    """请用户用道具，用户却自己点了几张牌消掉了：不能当成用掉了道具。"""
    phone, _, p = set_up(Shop(), tiles=[(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(9)])
    img = p.begin()

    def by_hand(player, advice):
        for i in (0, 1, 2):
            x, y = phone._place(i)
            phone.click(x + 40, y + 40)
            phone.sleep(0.6)
        return ""

    kind = min(p.frame.faces, key=lambda f: (round(f.y / 20), f.x)).kind
    p.on_stuck = by_hand
    p.rescue(img, Answer([]), [])
    assert (p.moves, p.shuffles, p.undos) == (2, 1, 1) and p.world.cleared == {kind: 3}
    assert p.world.taken == 3 and len(p.frame.faces) == 6 and p.world.bar == []
    assert p.play() == "won"


# ---------------------------------------------------------------- 每一步怎么决定


def text(*lines) -> list[Text]:
    return [Text(t, x - 17 * len(t), y - 17, 34 * len(t), 34) for t, x, y in lines]


@pytest.mark.parametrize("lines, act, target", [
    ([("移出道具", 390, 600), ("分享获取", 390, 900), ("看视频获取", 390, 1000)], "点", "分享获取"),
    ([("撤回道具", 390, 600), ("看视频获取", 390, 900)], "广告", None),
    ([("确认使用", 390, 900), ("取消", 200, 900)], "点", "确认使用"),
    ([("移出道具", 390, 600), ("免费获取", 390, 900)], "点", "免费获取"),
    ([("看完视频即可免费获得", 390, 600), ("免费获取", 390, 900)], "广告", None),
    ([("花1元购买", 390, 900), ("取消", 200, 900)], "求助", None),
    ([("挑战失败", 390, 600), ("分享复活", 390, 900), ("重新挑战", 390, 1000), ("放弃", 390, 1100)], "点", "分享复活"),
    ([("确定要放弃吗", 390, 600), ("确定", 500, 900), ("取消", 200, 900)], "求助", None),
    ([("同意授权并登录", 390, 900)], "求助", None),
    ([("发送给：", 220, 640), (FILE, 370, 720), ("取消", 240, 1000), ("发送", 540, 1000)], "点", "发送"),
    ([("发送给：" + FILE, 370, 640), ("取消", 240, 1000), ("发送", 540, 1000)], "点", "发送"),
    ([("发送给：", 220, 640), ("小明", 300, 720), (FILE, 370, 800), ("取消", 240, 1000), ("发送", 540, 1000)], "求助", None),
    ([("分别发送给：", 220, 640), (FILE, 370, 720), ("取消", 240, 1000), ("发送(2)", 540, 1000)], "求助", None),
    ([("发送给：", 220, 640), (FILE, 370, 720), ("小明", 560, 722), ("取消", 240, 1000), ("发送", 540, 1000)], "求助", None),
    ([("发送给：", 220, 640), ("回", 230, 720), (FILE, 370, 720), (">", 620, 722), ("取消", 240, 1000), ("发送", 540, 1000)], "点", "发送"),
    ([("发送给：", 220, 640), (FILE, 370, 720), ("共3人", 300, 780), ("取消", 240, 1000), ("发送", 540, 1000)], "求助", None),
    ([("撤回道具", 390, 600), ("分享给好友", 390, 900), ("分享到朋友圈", 390, 1000)], "点", "分享给好友"),
    ([("撤回道具", 390, 600), ("今日分享次数已用完", 390, 900), ("看视频获取", 390, 1000)], "广告", None),
    ([("撤回道具", 390, 600), ("使用20金币", 390, 720), ("使用", 390, 900)], "求助", None),
    ([("更新提示", 390, 600), ("新版本已经准备好", 390, 720), ("好的", 390, 900)], "求助", None),
    ([("需同意用户协议", 390, 600), ("好的", 390, 900)], "求助", None),
])  # fmt: skip
def test_what_to_do_next(lines, act, target):
    got = choose(text(*lines), {})
    assert got[0] == act and (got[1].text if got[1] else None) == target


def test_message_banner_is_not_a_button():
    """弹窗开着的时候来了一条消息：通知里也写着“分享”，不能去点。"""
    lines = [("快来分享领红包", 300, 130), ("撤回道具", 390, 600), ("看视频获取", 390, 900)]
    assert choose(text(*lines), {}, top=240) == ("广告", None)
    assert choose(text(*lines, ("分享获取", 390, 1000)), {}, top=240)[1].text == "分享获取"


def test_names_in_wechat_are_not_saved():
    phone = FakePhone(STUCK, REAL, shop=Shop())
    phone.page, phone.under = "选人", "移出"
    img, seen = phone.capture(), words(phone)(None)
    safe = blur(img, seen)
    assert in_wechat(seen)
    at = {t.text: np.s_[int(t.y) : int(t.y + t.h), int(t.x) : int(t.x + t.w)] for t in seen}
    assert safe[at["小明"]].std() < 8 < img[at["小明"]].std()
    assert (safe[at[FILE]] == img[at[FILE]]).all()


# ---------------------------------------------------------------- 真的文字识别


def test_real_text_recognition_on_every_screen():
    """用系统的文字识别，从按下道具到发送走一遍。"""
    phone = FakePhone(deal(daily_shape(), seed=1), REAL, shop=Shop(offer=("看视频获取", "分享获取"), recent=("一家人", FILE)))
    helper = Helper(phone, Reader(), SAY)
    p = Player(phone, say=SAY)
    p.begin()
    assert helper(p, "洗牌") == "洗牌"
    assert phone.sent == [FILE] and phone.items == {"移出": 1, "撤回": 1, "洗牌": 0, "复活": 1}


def test_buttons_on_real_screenshots():
    for name, ready in (("level2.png", [True] * 3), ("1225-开局.jpg", [True] * 3), ("1225-移出三张.jpg", [False, True, True])):
        img = play.Still(DATA / name).capture()
        spots = buttons(img)
        assert [n for n in spots] == ["移出", "撤回", "洗牌"] and [ok for *_, ok in spots.values()] == ready
    assert buttons(np.zeros_like(img)) == {}


def test_last_tile_set_aside_is_clicked_on_a_real_screen():
    """移出的牌比牌堆里的大一点。以前在真机上没认出来：明明再点一张就打通了，却停下来让用道具。"""
    p = Player(play.Still(DATA / "1225-开局.jpg"), seconds=0.1, say=SAY)
    p.begin()
    p.eye.bar = Face(59, 1400, 89, 91)  # 真机上点过第一张以后学到的
    now = p.eye.look(play.Still(DATA / "1225-移出三张.jpg").capture())
    assert [len(now.faces), len(now.bar), len(now.loose)] == [14, 3, 3]
    img = play.Still(DATA / "1225-只剩一张.jpg").capture()
    p.frame = now = p.eye.look(img)
    assert not now.faces and len(now.loose) == 1 and names(now.bar) == names(now.loose) * 2
    p.world.bar = names(now.bar)
    assert p.line(*p.think(img)) == [(now.loose[0], True)]


# ---------------------------------------------------------------- 弹窗上写着什么，不等于发生了什么


def notice(phone, lines, act) -> None:
    """游戏上面盖一个弹窗：lines 是上面的字和点了会怎样。"""
    real = phone.words
    phone.words = lambda: [Word(t, 396, 620 + 130 * k, 40, a, color=(255, 255, 255), back=(70, 160, 240)) for k, (t, a) in enumerate(lines)] if phone.page == "弹窗" and phone.under == act else real()
    phone.page, phone.under = "弹窗", act


@pytest.mark.parametrize("lines, click", [
    ([("网络连接失败", None), ("重新连接", "关")], "重新连接"),
    ([("网络不给力，加载失败", None), ("重试", "关")], "重试"),
    ([("游戏暂停", None), ("继续游戏", "关"), ("重新开始", "输了"), ("返回首页", "首页")], "继续游戏"),
    ([("限时活动", None), ("复活卡大放送", None), ("看视频领取", "广告"), ("×", "关")], "×"),
    ([("更新提示", None), ("新版本已经准备好，是否重启应用？", None), ("取消", "关"), ("确定", "首页")], "取消"),
])  # fmt: skip
def test_living_game_is_not_given_up(lines, click, tmp_path, monkeypatch, capsys):
    """槽里没几张牌，弹窗上却有“失败”“复活”“重新开始”：把弹窗关掉接着玩，不能当成输了，更不能自己点满。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    pop_up(phone, lambda ph: notice(ph, lines, "怪弹窗"))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and phone.wasted == 0 and f"点“{click}”" in said, said
    scores = [json.loads(line) for line in (tmp_path / "out" / "成绩.jsonl").open()]
    assert [(s["result"], s["steps"]) for s in scores] == [("won", 15)]


def test_revives_after_an_unexpected_full_bar(tmp_path, monkeypatch, capsys):
    """没料到槽满了（多点了一张）：先复活，这一局接着打，不急着重来。"""
    phone = FakePhone([(x, y, z, k) for (x, y, z, _), k in zip(STUCK, ORDER)], Look(**LOOK), shop=Shop())
    click, slipped = phone.click, []

    def tap(x, y):
        click(x, y)
        if len(phone.bar) == 6 and not slipped and phone.page == "":
            slipped.append(1)
            phone.sleep(0.6)
            i = next(i for i in reversed(phone.order) if phone.tiles[i]["where"] == "board" and not phone.covered(i) and phone.tiles[i]["t"] not in [phone.tiles[j]["t"] for j in phone.bar])
            click(*(v + 40 for v in phone._place(i)))

    phone.click = tap
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert slipped and phone.status == "won" and phone.games == 1 and phone.items["复活"] == 0 and "试试复活" in said and "停下以后用过“复活”" in said, said


def test_recipient_is_checked_again_right_before_sending():
    """在微信里等够时间再发送：等的时候收件人变了，就不能发。"""
    phone, helper, p = set_up(Shop())
    sleep, asked = phone.sleep, []

    def drift(s):
        sleep(s)
        if s > 1 and phone.page == "确认":
            phone.to = "小明"

    phone.sleep, helper.ask = drift, lambda name, why, shut=False: asked.append(name)
    finish(p)
    assert phone.sent == [] and asked


@pytest.mark.parametrize("state, lines, target", [
    ("中途", [("网络异常", 390, 600), ("重新连接", 390, 900)], "重新连接"),
    ("中途", [("更新提示", 390, 600), ("新版本已经准备好，是否重启应用？", 390, 720), ("取消", 240, 900), ("确定", 546, 900)], "取消"),
    ("中途", [("更新提示", 390, 600), ("新版本已经准备好，即将重启", 390, 720), ("确定", 390, 900)], None),
    ("中途", [("提示", 390, 600), ("返回首页将丢失当前进度", 390, 720), ("取消", 240, 900), ("确认", 546, 900)], "取消"),
    ("中途", [("新的一天开始啦", 390, 600), ("关卡已更新，点击确定刷新", 390, 720), ("确定", 390, 900)], None),
    ("中途", [("服务器维护中", 390, 600), ("确定", 390, 900)], "确定"),
    ("开局", [("游戏暂停", 390, 600), ("看视频得道具", 390, 800), ("继续游戏", 390, 900), ("重新开始", 390, 1000), ("返回首页", 390, 1100)], "继续游戏"),
    ("开局", [("你有一局未完成的挑战", 390, 600), ("继续挑战", 390, 900), ("重新开始", 390, 1000), ("看视频领皮肤", 390, 1100)], "继续挑战"),
    ("开局", [("广告", 90, 150), ("天天爱消除", 390, 600), ("进入游戏", 390, 900), ("×", 700, 150)], "×"),
    ("开局", [("小明邀请你PK", 390, 600), ("去挑战", 390, 900), ("残忍拒绝", 390, 1000)], "残忍拒绝"),
    ("开局", [("隐私政策更新", 390, 600), ("继续使用即表示你已阅读并同意", 390, 720), ("确定", 390, 900)], None),
    ("开局", [("服务协议及隐私政策", 390, 600), ("暂不使用", 240, 900), ("同意", 546, 900)], None),
    ("输了", [("体力不足", 390, 600), ("是否使用60钻石补充体力", 390, 720), ("取消", 240, 900), ("确定", 546, 900)], "取消"),
    ("中途", [("确定要重新开始吗", 390, 600), ("确定", 500, 900), ("取消", 200, 900)], "取消"),
    ("中途", [("花费10元解锁", 390, 600), ("确定", 390, 900), ("继续", 390, 1000)], None),
    ("中途", [("观看广告领取奖励", 390, 600), ("好的", 390, 900), ("关闭", 390, 1000)], "关闭"),
    ("输了", [("挑战失败", 390, 600), ("看广告复活", 390, 900), ("确定", 390, 950), ("重新挑战", 390, 1000)], "重新挑战"),
    ("开局", [("看视频得皮肤", 390, 600), ("开始游戏", 390, 900)], "开始游戏"),
    ("开局", [("开通会员", 390, 600), ("确定", 390, 900)], None),
    ("开局", [("恭喜过关", 390, 600), ("获得金币x20", 390, 720), ("继续", 390, 900)], "继续"),  # 送的，不是要花钱
    ("开局", [("恭喜过关", 390, 600), ("金币 x20", 390, 720), ("继续", 390, 900)], "继续"),
    ("中途", [("获得撤回道具", 390, 600), ("金币x20", 390, 720), ("确定", 390, 900)], None),  # 这是价钱
    ("中途", [("看视频领取金币x20", 390, 600), ("好的", 390, 900)], None),
    ("中途", [("恭喜获得金币礼包", 390, 600), ("看视频翻倍", 390, 720), ("继续", 390, 900)], None),
    ("输了", [("挑战失败", 390, 600), ("重新挑战", 390, 900), ("广告", 60, 1650)], "重新挑战"),  # 底下有一条横幅广告
    ("开局", [("游戏暂停", 390, 600), ("继续游戏", 390, 900), ("重新开始", 390, 1000), ("广告", 60, 1650), ("查看详情", 700, 1650)], "继续游戏"),
    ("中途", [("网络连接失败", 390, 600), ("重试", 390, 900), ("广告", 60, 1650)], "重试"),
    ("开局", [("加入羊群", 390, 900), ("广告", 60, 1650)], "加入羊群"),
    ("开局", [("开始游戏", 390, 900), ("广告", 60, 1650), ("立即下载", 700, 1650)], None),  # 说不清是谁家的“开始游戏”
    ("开局", [("邀请你的好友一起玩", 390, 600), ("羊羊大对战", 390, 700), ("开始游戏", 390, 900)], "开始游戏"),
    ("开局", [("小红向你发起了挑战", 390, 600), ("去挑战", 390, 900)], None),
    ("开局", [("设置", 390, 600), ("音乐", 390, 700), ("重新开始", 390, 900), ("返回首页", 390, 1000)], None),  # 没说输了，不能重新开始
    ("中途", [("网络连接已断开，是否重新开始本局？", 390, 600), ("确定", 390, 900)], None),
    *((s, [("是否花费10金币继续游戏？", 390, 600), ("取消", 240, 900), ("继续", 546, 900)], "取消") for s in ("开局", "中途")),
    *((s, [("体力不足", 390, 600), ("观看视频恢复体力后继续游戏", 390, 700), ("继续", 390, 900)], None) for s in ("开局", "中途")),
    *((s, [(t, 390, 600), ("继续", 390, 900)], None) for s in ("开局", "中途") for t in ("看广告继续挑战", "开通会员继续挑战", "消耗1点体力继续挑战", "分享给好友继续挑战")),
    *((s, [("是否继续未完成的挑战？", 390, 600), ("取消", 240, 900), ("确定", 546, 900)], "确定") for s in ("开局", "中途")),
    ("中途", [("不再继续挑战了吗？", 390, 600), ("取消", 240, 900), ("确定", 546, 900)], "取消"),
    ("中途", [("确定放弃，不继续挑战了吗？", 390, 600), ("取消", 240, 900), ("确定", 546, 900)], "取消"),
    *(("开局", [("羊羊挑战赛", 390, 600), (t, 390, 900), ("×", 700, 500)], "×") for t in ("立即挑战", "去挑战", "开始挑战", "开始")),
    ("开局", [("羊了个羊", 390, 300), ("今日挑战", 390, 900)], "今日挑战"),
    *((s, [("是否花费10金币", 390, 600), ("继续游戏？", 390, 660), ("取消", 240, 900), ("继续", 546, 900)], "取消") for s in ("开局", "中途")),
    *((s, [("是否花费10金币", 390, 600), ("继续游戏？", 390, 660), ("放弃", 240, 900), ("继续", 546, 900)], None) for s in ("开局", "中途")),
    *((s, [("体力不足", 390, 600), ("看视频恢复体力", 390, 660), ("继续游戏", 390, 900), ("返回首页", 390, 1000)], None) for s in ("开局", "中途")),
    ("中途", [("暂停", 390, 500), ("看视频得道具", 390, 660), ("继续游戏", 390, 900), ("重新开始", 390, 1000)], "继续游戏"),
    *((s, [("观看视频后可", 390, 600), ("继续挑战", 390, 660), ("继续", 390, 900), ("重新开始", 390, 1000)], None) for s in ("开局", "中途")),
    *((s, [("继续游戏", 390, 900), ("重新开始", 390, 1000), ("看视频得复活机会", 390, 1100)], None) for s in ("开局", "中途")),  # 标题是图标的暂停页：没输，不能重新开始
    ("开局", [("挑战失败", 390, 500), ("观看视频后可", 390, 600), ("继续挑战", 390, 660), ("重新开始", 390, 1000)], "重新开始"),
    ("开局", [("看广告复活", 390, 900), ("重新挑战", 390, 1000)], "重新挑战"),
    *((s, [("本局未完成", 390, 600), ("看视频继续游戏", 390, 660), ("继续", 390, 900), ("重新开始", 390, 1000)], None) for s in ("开局", "中途")),
    ("中途", [("这一局还没打完", 390, 500), ("继续游戏", 390, 900), ("广告", 60, 1500)], "继续游戏"),
    *((s, [(t, 390, 600), ("取消", 240, 900), ("确定", 546, 900)], "取消") for s in ("开局", "中途") for t in (
        "关闭后无法继续游戏，确定吗？", "关闭后将不能继续挑战，是否确定？", "确定不要继续游戏了吗？", "是否不再继续挑战？")),
    *((s, [(t, 390, 600), ("取消", 240, 900), ("确定", 546, 900)], "确定") for s in ("开局", "中途") for t in (
        "要不要继续游戏？", "继续未完成的挑战吗？", "检测到未完成的对局，是否恢复？")),
    *((s, [("是否继续未完成的挑战？放弃后无法恢复", 390, 600), ("取消", 240, 900), ("确定", 546, 900)], None) for s in ("开局", "中途")),
    ("开局", [("羊了个羊", 390, 300), ("继续游戏", 390, 900), ("开始游戏", 390, 1000)], "继续游戏"),
    ("开局", [("恭喜过关", 390, 300), ("继续", 390, 900), ("下一关", 390, 1000)], "下一关"),
    ("中途", [("发现新版本", 390, 600), ("请重新加载小程序", 390, 700), ("取消", 240, 900), ("重新加载", 546, 900)], "取消"),
    ("中途", [("服务器已更新，请刷新", 390, 600), ("刷新", 390, 900)], None),
    *(("中途", [("提示", 390, 600), (t, 390, 900)], t) for t in ("我知道啦", "知道了！", "我已知晓", "稍后再说", "下次吧", "残忍拒绝", "暂时不要", "开心收下", "点击空白处关闭", "不了谢谢", "X")),
])  # fmt: skip
def test_which_button_on_the_way(state, lines, target):
    got = pick(text(*lines), state, Counter())
    assert (got.text if got else None) == target


def test_the_same_button_on_several_popups():
    """连着弹好几个公告，按钮都叫“我知道了”：都要关掉，但不能没完没了。别的按钮点两次没用就算了。"""
    page = text(("公告", 390, 600), ("我知道了", 390, 900))
    assert pick(page, "中途", Counter({"我知道了": 3})) and not pick(page, "中途", Counter({"我知道了": 4}))
    assert not pick(text(("羊了个羊", 390, 300), ("开始游戏", 390, 900)), "开局", Counter({"开始游戏": 2}))
    ready = text(("第一关", 390, 600), ("开始挑战", 390, 900), ("×", 700, 500))  # 点了“开始游戏”才问的，就是接着往里走
    assert pick(ready, "开局", Counter()).text == "×" and pick(ready, "开局", Counter({"开始游戏": 1})).text == "开始挑战"


@pytest.mark.parametrize("card, sends", [
    (["[小程序]已有12345人通关"], True), (["今天已有8866人加入羊群"], True), (["[小程序]羊了个羊(1)"], True), (["羊了个羊", "还差3人就能领道具"], True),  # 卡片的标题
    (["共3人"], False), (["群聊(5)"], False),
])  # fmt: skip
@pytest.mark.parametrize("face", ["", "文", ">"])
def test_a_number_in_the_card_is_not_a_group(card, sends, face):
    """确认发送的框里，名字下面是小程序的卡片，标题里常有“几人通关”：那不是一个群。头像里读出来一个字，也不算另一个收件人。"""
    at = lambda s, x, y, h=34: Text(s, x, y - h / 2, h * len(s) * 0.95, h)
    first = 810 if sends else 770  # 人数紧跟在名字下面，卡片离得远一些
    page = [at("发送给：", 150, 640), at(FILE, 215, 720, 32), *(at(t, 160, first + 36 * k, 26) for k, t in enumerate(card)), at("取消", 200, 1000, 36), at("发送", 510, 1000, 36)]
    page += [at(face, 160, 716, 30)] if face else []
    act, spot = choose(page, {})
    assert (act, spot and spot.text) == (("点", "发送") if sends else ("求助", None))


def test_share_button_beside_a_note_about_updates():
    """说明里有“每日更新次数”，按钮是“分享获取”：照样点；“重新分享”也一样。"""
    for button in ("分享获取", "重新分享"):
        act, spot = choose(text(("撤回道具", 390, 600), ("每日0点更新次数", 390, 700), (button, 390, 900)), {})
        assert act == "点" and spot.text == button
    assert choose(text(("用户协议更新", 390, 600), ("好的", 390, 900)), {}) == ("求助", None)


def test_never_confirms_a_payment():
    assert choose(text(("需要花费10羊毛", 390, 600), ("确定使用", 390, 900)), {}) == ("求助", None)
    assert choose(text(("解锁高级道具", 390, 600), ("使用", 390, 900)), {}) == ("求助", None)


def test_finds_the_item_buttons_by_their_names():
    """按钮换了颜色（节日皮肤）：靠上面的字也找得到，还看得出哪个用过了。"""
    read = Reader()
    for name, ready in (("1225-开局.jpg", [True] * 3), ("1225-移出三张.jpg", [False, True, True])):
        img = play.Still(DATA / name).capture()
        was, got = buttons(img), spell(read(img), img)
        assert [n for n in got] == ["移出", "撤回", "洗牌"] and [ok for *_, ok in got.values()] == ready
        assert all(abs(got[n][0] - was[n][0]) < 12 and 0 < got[n][1] - was[n][1] < 40 for n in was)  # 字在按钮的下半截，点字也算点按钮
    assert spell([], img) == {}


SNOW = (235, 244, 252)  # 冬天的皮肤：雪地


def test_closes_a_popup_on_a_snowy_board(tmp_path, monkeypatch, capsys):
    """换了皮肤，背景不是草地的绿色：弹窗后面还看得见刚才那副牌，就知道是在游戏里。"""
    phone = FakePhone(EASY, Look(**LOOK, background=SNOW), shop=Shop())
    pop_up(phone, lambda ph: notice(ph, [("停服公告", None), ("我知道了", "关")], "怪弹窗"))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and "点“我知道了”" in said and "请在镜像窗口里" not in said, said


@pytest.mark.parametrize("lines, click", [
    ([("停服公告", None), ("我知道了", "关")], "我知道了"),
    ([("游戏暂停", None), ("看视频得道具", "广告"), ("继续游戏", "关"), ("重新开始", "首页")], "继续游戏"),
], ids=["公告", "暂停"])  # fmt: skip
def test_popup_over_the_board_at_start_keeps_the_progress(lines, click, tmp_path, monkeypatch, capsys):
    """停下以后再运行，正好有弹窗盖着：关掉它，从上次的进度接着玩，不能重新认一遍，更不能重新开始。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch, "--steps", "5")
    capsys.readouterr()
    notice(phone, lines, "怪弹窗")
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and f"点“{click}”" in said and "接着上次的进度继续" in said, said


AD = [("羊羊挑战赛", None), ("赢限定皮肤", None), ("立即挑战", "首页")]


@pytest.mark.parametrize("cross", ["×", "⊗"], ids=["叉读得出来", "叉只是个图标"])
def test_never_leaves_a_game_for_an_event(cross, tmp_path, monkeypatch, capsys):
    """停下以后再运行，正好盖着一个活动弹窗：关得掉就关掉，读不出叉就请用户关，绝不点“立即挑战”，那会丢掉正打着的一局。"""
    phone, asked = FakePhone(EASY, Look(**LOOK), shop=Shop()), []
    run_go(phone, tmp_path, monkeypatch, "--steps", "5")
    capsys.readouterr()
    notice(phone, [*AD, (cross, "关")], "怪弹窗")
    phone.rest = lambda: asked.append(phone.now) or setattr(phone, "page", "")
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and "接着上次的进度继续" in said and "立即挑战" not in said, said
    assert len(asked) == (cross != "×") and ("把弹窗关掉" in said) == (cross != "×")


@pytest.mark.parametrize("cross", ["×", "⊗"], ids=["叉读得出来", "叉只是个图标"])
def test_second_popup_right_after_the_first(cross, tmp_path, monkeypatch, capsys):
    """关掉一个弹窗，刚要接着玩，又冒出来一个活动弹窗：还是只能关。"""
    phone, asked, begin, times = FakePhone(EASY, Look(**LOOK), shop=Shop()), [], Player.begin, []
    pop_up(phone, lambda ph: setattr(ph, "page", "公告"))

    def again(self):
        times.append(1)
        if len(times) == 2:
            notice(phone, [*AD, (cross, "关")], "怪弹窗")
        return begin(self)

    monkeypatch.setattr(Player, "begin", again)
    phone.rest = lambda: asked.append(phone.now) or setattr(phone, "page", "")
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and "点“我知道了”" in said and "立即挑战" not in said and len(asked) == (cross != "×"), said


@pytest.mark.parametrize("lines, yes", [
    (("公告", "我知道了"), True), (("羊羊挑战赛", "通关赢皮肤", "立即挑战"), True), (("羊羊挑战赛", "开始游戏", "×"), True),
    (("羊了个羊", "加入羊群"), False), (("恭喜过关", "下一关"), False), (("恭喜你已通关！", "挑战第二关"), False),
    (("今日已通关", "明日再来"), False), (("挑战失败", "重新挑战"), False),
], ids=lambda v: v[0] if isinstance(v, tuple) else "")  # fmt: skip
def test_is_the_same_game_behind_the_popup(lines, yes):
    """首页、过关页的背景和牌局差不多，光看颜色分不出来：上面写着“加入羊群”“下一关”，就不能只顾着关弹窗。"""
    img, guide = FakePhone(EASY, Look(**LOOK)).capture(), Guide(None, None)
    guide.scene = small(img)
    page = text(*((t, 390, 500 + 100 * k) for k, t in enumerate(lines)))
    assert guide.held((img * 0.5).astype(np.uint8), page, Counter()) == yes
    if "×" in lines:  # 点了四次都关不掉，就不再当它是弹窗
        assert not guide.held((img * 0.5).astype(np.uint8), page, Counter({"×": 4}))


def finish_by_hand(phone) -> None:
    """用户自己把剩下的牌点完。"""
    while left := [i for i in reversed(phone.order) if phone.tiles[i]["where"] in ("board", "out") and not phone.covered(i)]:
        x, y = phone._place(left[0])
        phone.click(x + 40, y + 40)
        phone.sleep(1.5)
    phone.sleep(3)


@pytest.mark.parametrize("lines, click", [
    ([("恭喜过关", None), ("下一关", "关")], "下一关"), ([("羊了个羊", None), ("今日已通关", None), ("明日再来", None)], None),
], ids=["过关页", "今日已通关"])  # fmt: skip
def test_run_again_after_finishing_by_hand(lines, click, tmp_path, monkeypatch, capsys):
    """停下以后，用户自己把最后两张点完了，再运行：存着的那一局已经没有了，该点“下一关”就点，都通关了就直说，别响铃叫人去关弹窗。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch, "--steps", str(len(EASY) - 2))
    finish_by_hand(phone)
    assert phone.status == "won"
    capsys.readouterr()
    notice(phone, lines, "怪弹窗")
    tap = phone.click

    def enter(x, y):
        tap(x, y)
        if not phone.page and phone.status == "won" and not phone.games > 1:
            phone.games += 1
            phone._load([(x, y, z, 4 - k) for x, y, z, k in EASY])
            phone.status = "playing"

    phone.click, phone.rest = enter, lambda: pytest.fail("不该请用户")
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 + bool(click) and ("点“下一关”" in said) == bool(click) and ("今天已经通关了" in said) == (not click), said


@pytest.mark.parametrize("lines, fresh", [
    ([("羊了个羊", None), ("加入羊群", "关")], False), ([("羊了个羊", None), ("加入羊群", "关")], True), ([("羊了个羊", None), ("加入羊群", "再问")], True),
    ([("羊了个羊", None), ("好友小明", None), ("已通关", None), ("加入羊群", "关")], False), ([("恭喜过关", None), ("下一关", "关")], True),
], ids=["首页，还是那一局", "首页，新的一局", "首页，再问一句", "首页有好友榜", "过关页"])  # fmt: skip
def test_goes_back_in_after_the_game_restarts_itself(lines, fresh, tmp_path, monkeypatch, capsys):
    """打到一半，小程序自己重启、回到了首页：自己点进去接着打，不能当成弹窗，光等着用户来关。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    pop_up(phone, lambda ph: notice(ph, lines, "怪弹窗"), 6)
    tap = phone.click

    def click(x, y):
        was = phone.page
        tap(x, y)
        if phone.page == "再问":
            notice(phone, [("第一关", None), ("开始挑战", "关")], "怪弹窗")
        elif was and not phone.page and fresh:
            phone._load([(x, y, z, 4 - k) for x, y, z, k in EASY])

    phone.click, phone.rest = click, lambda: pytest.fail("不该请用户")
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and f"点“{lines[-1][0]}”" in said and "今天已经通关" not in said, said


def test_rings_when_the_few_tiles_left_cannot_be_read(tmp_path, monkeypatch, capsys):
    """停下以后用户自己洗了牌，场上只剩三张：进度接不上，重新认又太少，就响铃请用户来，不能一句“没认出牌”就退出。"""
    phone = FakePhone([(8 * (i % 5), 8 * (i // 5), 0, i // 3) for i in range(12)], Look(**LOOK), 1, shop=Shop())
    run_go(phone, tmp_path, monkeypatch, "--steps", "9")
    phone.sleep(3)
    phone.use_shuffle()
    phone.sleep(3)
    asked = []
    phone.rest = lambda: asked.append(phone.now) or finish_by_hand(phone) or setattr(phone, "again", [EASY]) or phone._load(EASY) or setattr(phone, "status", "playing")
    run_go(phone, tmp_path, monkeypatch)
    assert len(asked) == 1 and phone.status == "won", capsys.readouterr().out


@pytest.mark.parametrize("hold", [1.5, 2.8])
@pytest.mark.parametrize("button", ["我知道了", "×"])
def test_does_not_tap_through_a_popup_that_is_already_gone(button, hold, tmp_path, monkeypatch, capsys):
    """关弹窗的那一下，镜像正好卡住：弹窗其实已经关了，画面上却还在。照着旧画面再点一下，就点到底下的牌了。"""
    phone, taps = FakePhone(EASY, Look(**LOOK), shop=Shop()), []
    pop_up(phone, lambda ph: notice(ph, [("限时活动", None), (button, "关")], "怪弹窗"))
    click = phone.click

    def tap(x, y):
        if not phone.page:
            return click(x, y)
        was, lines = phone.capture(), phone.words()
        click(x, y)
        phone.freeze, phone.stuck, now = (phone.now, phone.now + hold), was, phone.words
        phone.words = lambda: lines if phone.now < phone.freeze[1] else now()
        taps.append(phone.now)

    phone.click = tap
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and len(taps) == 1 and phone.wasted == 0 and capsys.readouterr().out.count(f"点“{button}”") == 1


def test_taps_again_when_the_popup_stays(tmp_path, monkeypatch, capsys):
    """点了一下没点上，弹窗还在：过三秒再点一下。"""
    phone, times = FakePhone(EASY, Look(**LOOK), shop=Shop()), []
    pop_up(phone, lambda ph: notice(ph, [("限时活动", None), ("我知道了", "关")], "怪弹窗"))
    click = phone.click

    def tap(x, y):
        if phone.page:
            times.append(phone.now)
        if len(times) != 1 or not phone.page:  # 第一下漏了
            click(x, y)

    phone.click = tap
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and len(times) == 2 and 3 <= times[1] - times[0] < 4


@pytest.mark.parametrize("hold", [0.0, 2.0])
def test_closing_the_item_popup_taps_once(hold):
    """关道具弹窗的时候也一样：画面卡住了就等一等，不能隔着已经关掉的弹窗再点。"""
    phone, helper, p = set_up(Shop(offer=("看视频获取",)), tiles=EASY)
    p.play(3)
    helper.player, helper.spots = p, buttons(phone.capture())
    helper.shape, helper.tone = phone.capture().shape, floor(phone.capture(), helper.spots)
    notice(phone, [("移出", None), ("×", "关")], "怪弹窗")
    click, taps = phone.click, []

    def tap(x, y):
        was, lines = phone.capture(), phone.words()
        click(x, y)
        taps.append(phone.now)
        if hold:
            phone.freeze, phone.stuck, now = (phone.now, phone.now + hold), was, phone.words
            phone.words = lambda: lines if phone.now < phone.freeze[1] else now()

    phone.click = tap
    assert helper.close() and len(taps) == 1 and phone.wasted == 0


def test_progress_from_another_day_is_not_behind_the_popup(tmp_path, monkeypatch):
    """昨天剩下的进度，弹窗后面再像也不是那一局：关卡早换了，该点“立即挑战”还得点。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch, "--steps", "5")
    p = Player(phone, home=tmp_path / "layouts")
    p.shape = phone.capture().shape
    old = play.kept(p)
    assert old["scene"].shape == small(phone.capture()).shape and old["eye"].size
    monkeypatch.setattr(play.time, "time", lambda: old["when"] + 86400)
    assert play.kept(p) == {}


@pytest.mark.parametrize("left", [1, 2])
def test_popup_over_the_last_tiles_at_start(left, tmp_path, monkeypatch, capsys):
    """只剩一两张的时候停下，再运行时正好盖着弹窗：关掉以后，这一两张也要认得出是牌局。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    run_go(phone, tmp_path, monkeypatch, "--steps", str(len(EASY) - left))
    phone.sleep(3)
    phone.page, phone.rest = "公告", lambda: pytest.fail("不该请用户")
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and "接着上次的进度继续" in capsys.readouterr().out


@pytest.mark.parametrize("lines, click", [
    ([("游戏暂停", None), ("继续游戏", "关"), ("重新开始", "首页")], "继续游戏"),
    ([*AD, ("×", "关")], "×"),
], ids=["暂停", "活动"])  # fmt: skip
def test_popup_at_the_moment_only_a_hidden_pile_is_left(lines, click, tmp_path, monkeypatch, capsys):
    """只剩一摞盲牌、槽刚空，弹窗正好盖上来：一张牌都看不到，不等于走不下去了，不能去点“重新开始”。"""
    flat = [(8 * (i % 3) + 24, 8 * (i // 3), 0, 3 + i // 3) for i in range(6)]
    phone = FakePhone(flat + [(8, 40 + i, i, (5 - i) // 3) for i in range(6)], Look(**LOOK), shop=Shop())
    settle, at = phone._settle, []

    def cover():
        settle()
        rest = [i for i, t in enumerate(phone.tiles) if t["where"] == "board"]
        if not at and len(rest) == 3 and min(rest) >= 6 and not phone.moving and all(phone.tiles[i]["where"] == "fading" for i in phone.bar):
            at.append(phone.now)
            notice(phone, lines, "怪弹窗")

    phone._settle = cover
    run_go(phone, tmp_path, monkeypatch, "--tries", "1")
    said = capsys.readouterr().out
    assert at and phone.status == "won" and phone.games == 1 and f"点“{click}”" in said and "走不下去" not in said, said


def test_failing_to_look_after_the_end_is_not_a_failure(tmp_path, monkeypatch, capsys):
    """两关都打完了，最后那几眼只是为了存几张截图：出错也不能说成程序出错。"""
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    monkeypatch.setattr(play, "stage", lambda img: (2, 2))
    monkeypatch.setattr(Guide, "peek", lambda self, log: [][1])
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and capsys.readouterr().out.strip().endswith("两关都打完了。")


def test_keeps_waiting_for_the_item_while_the_screen_is_locked():
    """等用户用道具，没人来，想自己接着玩，可是锁着屏、镜像切不到前面：接着等，不能退出。"""
    phone, helper, p = set_up(Shop(offer=("看视频获取",)), tiles=EASY)
    p.play(3)
    tried = []

    def resume():
        tried.append(phone.now)
        if len(tried) < 3:
            raise SystemExit("镜像窗口没能切到最前面")

    helper.player, helper.spots, phone.resume = p, buttons(phone.capture()), resume
    helper.shape, helper.tone = phone.capture().shape, floor(phone.capture(), helper.spots)
    begin = phone.now
    assert helper.ask("移出", "只能看广告") is None and helper.alone
    assert len(tried) == 3 and [round((t - begin) / helper.WAIT) for t in tried] == [1, 2, 3]


def test_plays_on_after_a_bug_of_its_own(tmp_path, monkeypatch, capsys):
    """程序自己出了错，牌局还好好的：记下来，从存好的进度接着玩。老是出错才停。"""
    phone, think, hurt = FakePhone(EASY, Look(**LOOK), shop=Shop()), Player.think, []

    def broken(self, img):
        if len(hurt) < 2 and self.steps - self.first >= 3:
            hurt.append(self.steps)
            raise IndexError("哪里算错了")
        return think(self, img)

    monkeypatch.setattr(Player, "think", broken)
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert phone.status == "won" and phone.games == 1 and len(hurt) == 2 and said.count("程序出了点错") == 2 and "接着上次的进度继续" in said, said
    assert "哪里算错了" in next((tmp_path / "out" / "runs").glob("*/程序出错.txt")).read_text()
    phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
    monkeypatch.setattr(Player, "think", lambda self, img: [][1])
    with pytest.raises(IndexError):
        run_go(phone, tmp_path / "2", monkeypatch)


def test_asks_early_on_a_page_it_does_not_know(tmp_path, monkeypatch, capsys):
    """首页上的按钮不认识，界面也一直没变：二十来秒就请用户点，不用闷等一分钟。用户点进去以后自动开始。"""
    phone, asked = FakePhone(EASY, Look(**LOOK), shop=Shop(home="出发咯")), []
    phone.page = "首页"
    phone.rest = lambda: asked.append(phone.now) or setattr(phone, "page", "")
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and phone.wasted == 0 and len(asked) == 1 and 20 < asked[0] < 32 and "请在镜像窗口里进到关卡里" in capsys.readouterr().out


def test_carries_on_when_nobody_comes(tmp_path, monkeypatch, capsys):
    """加载得特别慢，程序已经请过用户了，可是用户不在。后来首页出来了：没人动鼠标，就自己点进去；有人在动，就先让着。"""
    for busy in (0, 30):
        phone = FakePhone(EASY, Look(**LOOK), shop=Shop())
        phone.page, asked, sleep, entered = "加载", [], phone.sleep, []
        phone.rest = lambda: asked.append(phone.now)
        phone.finger = lambda: (False, (int(phone.now) if phone.now < 45 + busy else 0, 0))  # 鼠标一直动到第几秒

        def tick(s):
            sleep(s)
            if phone.page == "加载" and phone.now > 45:
                phone.page = "首页"
            elif not phone.page and not entered:
                entered.append(phone.now)

        phone.sleep = tick
        run_go(phone, tmp_path / str(busy), monkeypatch)
        assert phone.status == "won" and phone.wasted == 0 and len(asked) == 1 and 54 + busy < entered[0] < 62 + busy, (busy, asked, entered)


def test_a_chat_about_sheep_is_not_the_game():
    """微信的聊天列表里有“羊了个羊”的通知、和“羊羊”的聊天：不是游戏，什么都不点，也不存图。首页上的大字才算。"""
    page = np.full((1724, 786, 3), 247, np.uint8)
    page[::110] = 200
    guide = Guide(None, None)
    chats = [("微信", 390, 150), ("羊了个羊星球", 300, 330), ("好的", 300, 380), ("通讯录", 290, 1650), ("发现", 490, 1650), ("我", 690, 1650)]
    assert not guide.ours(page, text(*chats)) and not guide.ours(page, text(("羊羊", 390, 150), ("知道了", 300, 500)))
    assert guide.ours(page, [Text("羊了个羊", 200, 400, 400, 95)])
    lawn = np.full((1724, 786, 3), (195, 254, 138), np.uint8)
    assert guide.ours(lawn, text(("停服公告", 390, 600)))


@pytest.mark.parametrize("line, yes", [
    ("今日已通关", True), ("恭喜你已通关！明天再来", True), ("今日关卡已通关", True), ("你今日已通关", True), ("明日再来挑战吧", True), ("恭喜你已通关第一关", False),
    ("恭喜你已通关第二关", True), ("今日已通关 第二关", True),
    ("今日已通关 23456 人", False), ("昨日已通关人数", False), ("已通关：0.01%", False), ("你的好友小明已通关", False), ("签到成功，明天再来", False), ("今日次数已用完，明天再来", False),
])  # fmt: skip
def test_has_today_been_finished(line, yes):
    assert done(text(("羊了个羊", 390, 300), (line, 390, 600))) == yes
    assert done(text(("第二关已通关", 390, 300), (line, 390, 600))) == yes and not done(text((line, 390, 600), ("前往第二关", 390, 900)))


def test_dark_chat_is_not_the_dimmed_board():
    """微信的深色模式：整页深灰，不能当成“弹窗后面压暗了的牌局”。真的压暗了才算。"""
    board = FakePhone(deal(daily_shape(), seed=1), REAL).capture()
    for grey in (17, 22, 25, 28, 30, 35, 44):
        chat = np.full(board.shape, grey, np.uint8)
        for k in range(8):  # 一来一往的聊天气泡
            chat[260 + 170 * k : 350 + 170 * k, 60 if k % 2 else 360 : 420 if k % 2 else 730] = grey + 18 if k % 2 else (58, 160, 95)
        assert not Guide.behind(chat, small(board)), grey
    for dim in (0.3, 0.45, 0.6):
        page = (board * dim).astype(np.uint8)
        page[600:1000, 120:660] = 250
        assert Guide.behind(page, small(board)), dim


def test_the_game_over_page_may_say_unfinished():
    """“本关未完成 / 重新挑战”，又没有“继续”：槽满了的话就是输了。暂停页、“放弃后本局结束”的确认框都不是。"""
    guide = Guide(None, None)
    guide.board, guide.ours = lambda img: False, lambda img, texts: True
    player = SimpleNamespace(canvas=None, brim=lambda: True)
    for lines, lost in (
        (["本关未完成", "剩余15张", "重新挑战"], True), (["挑战失败", "重新挑战"], True), (["槽位已满", "复活"], True), (["上次的挑战未完成", "重新开始", "继续挑战"], False),
        (["游戏暂停", "继续游戏", "重新开始"], False), (["确认放弃本局？", "放弃后本局结束", "取消", "确定"], False), (["网络连接失败", "重试"], False),
    ):  # fmt: skip
        guide.phone, guide.words = SimpleNamespace(capture=lambda: None), lambda img, lines=lines: text(*((t, 390, 600 + 100 * k) for k, t in enumerate(lines)))
        assert guide.over(player) == lost, lines


class Waiting:
    """只有界面和时间的假手机：page(t) 是那一刻界面上的字，“牌局” = 可以玩了。moved：用户最后一次动鼠标是什么时候。"""

    def __init__(self, page, moved=lambda t: 0.0, front=True, locked=False):
        self.now, self.page, self.moved, self.front, self.locked, self.did, self.mark = 0.0, page, moved, front, locked, [], None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def capture(self):
        self.now += 0.15
        return np.zeros((1724, 786, 3), np.uint8)

    def finger(self):
        return False, (self.moved(self.now), 0)

    def idle(self):
        return self.now - self.moved(self.now)

    def ahead(self):
        return self.front

    def rest(self):
        self.did.append((round(self.now), "请用户"))

    def resume(self):
        if self.locked:
            raise SystemExit("镜像窗口没能切到最前面")
        self.did.append((round(self.now), "接手"))
        self.mark = self.moved(self.now)

    def click(self, x, y):
        if self.mark is not None and self.moved(self.now) != self.mark:
            raise Halt("你动了鼠标，已停止。")
        self.did.append((round(self.now), next(t for t, _, h in self.page(self.now) if abs(h - y) < 40)))


def led(phone, monkeypatch, ours=lambda img, texts: True, **kw) -> bool:
    guide = Guide(phone, None, say=lambda t: None)
    words = lambda img: [] if phone.page(phone.now) == "牌局" else text(*phone.page(phone.now))
    monkeypatch.setattr(guide, "words", words)
    monkeypatch.setattr(guide, "board", lambda img, new=False: phone.page(phone.now) == "牌局")
    monkeypatch.setattr(guide, "ours", ours)
    return guide.reach(**kw)


ODD, HOME = [("新奇的界面", 390, 600)], [("羊了个羊", 390, 300), ("开始游戏", 390, 900)]


def test_steps_in_only_when_nobody_is_there(monkeypatch):
    """请过用户以后：没有人，才自己接着点；他正在看广告、在忙别的，都不去抢。"""
    later = lambda page, at=30, end=200: lambda t: ODD if t < at else page if t < end else "牌局"
    phone = Waiting(later(HOME))
    assert led(phone, monkeypatch) and [w for _, w in phone.did] == ["请用户", "接手", "开始游戏", "开始游戏", "请用户", "接手"] and 39 <= phone.did[1][0] <= 42
    ad = [("广告", 90, 190), ("关闭", 700, 190)]
    phone = Waiting(later(ad))
    assert led(phone, monkeypatch, mid=True) and not any(w == "关闭" for _, w in phone.did)  # 替他关掉，奖励就没了
    phone = Waiting(later(HOME), front=False)
    assert led(phone, monkeypatch) and phone.did[1][1] == "接手" and phone.did[1][0] >= 89  # 他切去别的 App 了：一分钟没人碰才算
    phone = Waiting(later(HOME), moved=lambda t: min(t, 210))  # 一直在动鼠标、敲键盘：他自己点进去了，也等他手停下来再接着玩
    assert led(phone, monkeypatch) and [w for _, w in phone.did] == ["请用户", "接手"] and 212 <= phone.did[1][0] <= 215
    phone = Waiting(later(HOME), moved=lambda t: t)  # 手一直不停（或者鼠标自己在抖）：最多等一分钟
    assert led(phone, monkeypatch) and [w for _, w in phone.did] == ["请用户", "接手"] and 259 <= phone.did[1][0] <= 264


def test_gives_way_when_the_user_comes_back(monkeypatch):
    """刚接手点了一下，用户就回来动了鼠标：让给他，不是整个退出。"""
    pages = lambda t: ODD if t < 30 else [("公告", 390, 600), ("我知道了", 390, 900)] if t < 41.5 else HOME if t < 90 else "牌局"
    phone = Waiting(pages, moved=lambda t: 0.0 if t < 41.6 else 42.0)
    assert led(phone, monkeypatch) and [w for _, w in phone.did][:4] == ["请用户", "接手", "我知道了", "请用户"]


def test_waits_while_the_screen_is_locked(monkeypatch):
    """锁着屏，镜像切不到前面来：接着等，不能退出。等满 15 分钟才停，而且不能说成“打完了”。"""
    phone = Waiting(lambda t: ODD if t < 30 else HOME, locked=True)
    with pytest.raises(Stop, match="没有人来"):
        led(phone, monkeypatch)
    assert phone.did == [(20, "请用户")] and phone.now > 899


def test_done_page_does_not_end_a_game_in_progress(monkeypatch):
    """打到一半，弹窗上写着“次数已用完，明天再来”“你已通关”：都不能退出。还没开始的时候看到“今日已通关”，才算。"""
    for line in ("次数已用完，明天再来", "今日已通关"):
        phone = Waiting(lambda t, line=line: [(line, 390, 600), ("我知道了", 390, 900)] if t < 3 else "牌局")
        assert led(phone, monkeypatch, mid=True)
    phone = Waiting(lambda t: [("羊了个羊", 390, 300), ("今日已通关", 390, 600)])
    assert not led(phone, monkeypatch) and 10 <= phone.now < 12


def test_level_one_done_is_not_all_done(monkeypatch):
    """过了第一关，界面上写着“恭喜你已通关”：说的是第一关。有按钮就点；一直停在那里、又没有认得的按钮，就请用户来，不能说一句打完了就退出。"""
    for line in ("恭喜你已通关", "今日已通关", "恭喜你已通关第一关！"):
        phone = Waiting(lambda t, line=line: [("羊了个羊", 390, 300), (line, 390, 600)] if t < 6 else "牌局")
        assert led(phone, monkeypatch, more=True), line
    phone = Waiting(lambda t: [("恭喜你已通关！", 390, 600), ("新奇的按钮", 390, 900)] if t < 40 else "牌局")
    assert led(phone, monkeypatch, more=True) and phone.did[0] == (20, "请用户") and [what for _, what in phone.did] == ["请用户", "接手"]
    for button in ("进入下一关", "挑战第二关", "开始第二关", "前往第2关"):
        phone = Waiting(lambda t, button=button: [("恭喜你已通关！", 390, 600), (button, 390, 900)] if not phone.did else "牌局")
        assert led(phone, monkeypatch, more=True) and phone.did == [(0, button)], button


@pytest.mark.parametrize("lines", [("好友排行", "小明", "已通关"), ("今日已通关", "23456人"), ("明日再来",)], ids=["好友榜", "人数另起一行", "明日再来"])
def test_a_button_to_play_beats_a_line_saying_done(lines, monkeypatch):
    """首页上哪里写着“已通关”，可还有“加入羊群”：先点了再说。点完页面过几秒才换，也别急着下结论。"""
    page = [("羊了个羊", 390, 200), *((t, 390, 400 + 100 * k) for k, t in enumerate(lines)), ("加入羊群", 390, 1200)]
    phone = Waiting(lambda t: page if t < 9 else "牌局")
    assert led(phone, monkeypatch) and phone.did == [(0, "加入羊群"), (3, "加入羊群")]


@pytest.mark.parametrize("kw", [dict(more=True), dict()], ids=["过了第一关", "点了开始游戏"])
def test_does_not_ring_during_a_change_of_scene(kw, monkeypatch):
    """换场的画面又不是草地、字也不认识：等它换完，别过三秒就响铃叫人。"""
    start = [] if kw else HOME
    phone = Waiting(lambda t: start if t < 1 and start else [("难度飙升", 390, 600)] if t < 12 else "牌局")
    assert led(phone, monkeypatch, ours=lambda img, texts: bool(start) and phone.now < 1, **kw)
    assert not any(what == "请用户" for _, what in phone.did)
    phone = Waiting(lambda t: [("难度飙升", 390, 600)] if t < 30 else "牌局")  # 一上来就是不认识的画面，才马上请用户
    assert led(phone, monkeypatch, ours=lambda img, texts: False) and phone.did[0] == (3, "请用户")


def test_reading_error_on_the_way_is_not_the_end(tmp_path, monkeypatch, capsys):
    """带路的时候文字识别碰巧出了一次错：再看一遍，接着打完。"""
    phone, hurt, real = FakePhone(EASY, Look(**LOOK), shop=Shop()), [], Guide.words
    pop_up(phone, lambda ph: setattr(ph, "page", "公告"))

    def shaky(self, img):
        if phone.page and len(hurt) < 3:
            hurt.append(1)
            raise ValueError("文字识别出错")
        return real(self, img)

    monkeypatch.setattr(Guide, "words", shaky)
    run_go(phone, tmp_path, monkeypatch)
    assert phone.status == "won" and phone.games == 1 and len(hurt) == 3 and "程序出了点错" in capsys.readouterr().out


def test_asks_when_the_second_level_does_not_show_up(tmp_path, monkeypatch, capsys):
    """第一关打完了，知道后面还有一关，却冒出一个不认识的界面：请用户来，不能说一句“没有下一关”就结束。"""
    phone, asked = FakePhone(EASY, Look(**LOOK), shop=Shop(home="出发咯")), []
    phone.next_level = None
    settle = phone._settle

    def hold():
        settle()
        if phone.status == "won" and not asked and not phone.page:
            phone.page = "首页"

    def enter():
        asked.append(phone.now)
        phone.page = ""
        phone._load(EASY)
        phone.status = "playing"

    phone._settle, phone.rest = hold, enter
    levels = iter([(1, 2)])
    monkeypatch.setattr(play, "stage", lambda img: next(levels, (2, 2)))
    run_go(phone, tmp_path, monkeypatch)
    said = capsys.readouterr().out
    assert len(asked) == 1 and phone.status == "won" and "没有看到下一关" not in said and "两关都打完了" in said


def test_a_shuffle_by_the_user_saves_the_game():
    """说好放弃的那一局，用户自己洗了牌：槽里没有变少，可是“洗牌”的按钮暗了，牌也变了，就接着玩。"""
    phone, _, p = set_up(Shop(offer=("看广告",)))
    finish(p)
    p.canvas = phone.capture() if not phone.page else p.canvas
    phone.page = ""
    p.canvas, before = phone.capture(), len(phone.bar)
    p.frame, p.world.bar = p.eye.look(p.canvas, learn=False), names(p.eye.look(p.canvas, learn=False).bar)
    assert not Guide.rescued(phone.capture(), p) and phone.items["洗牌"]
    phone.use_shuffle()
    phone.sleep(1)
    assert len(phone.bar) == before and Guide.rescued(phone.capture(), p)
