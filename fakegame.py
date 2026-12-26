"""仿真的羊了个羊，用来离线测试识别和自动游玩，不需要手机。

牌的画法照真实截图量出来的比例和颜色：浅绿背景，米白牌面，牌面下面有一条伸到格子外的厚度边，
会盖住正下方同一层牌的顶部；被压住的牌整张变暗；盲堆只露出一条条边。
接口和真机一致：capture() 截图，click(x, y) 点截图上的像素，sleep(s) 等待。
时间是虚拟的，所以测试跑得很快。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE = 8
ICONS = ["🥕", "🌽", "🧤", "🔔", "🥬", "🧶", "🪵", "🍴", "🧹", "🔥", "🥛", "🪣", "🌿", "✂️", "🐑", "🍓", "⚡"]


@dataclass(frozen=True)
class Art:
    """一张牌怎么画。长度以牌宽为 1。"""

    line: float = 0.03  # 描边
    face: float = 0.945  # 牌面的高
    lip: float = 0.088  # 厚度边
    radius: float = 0.1  # 圆角
    icon: float = 0.76  # 图案大小
    cream: tuple = (248, 252, 217)
    edge: tuple = (25, 32, 3)
    lips: tuple = ((110, 138, 48), (130, 168, 75))  # 厚度边上半和下半的颜色
    fade: float = 0.0  # 牌面从上到下逐渐变暗多少
    tint: tuple = (1.0, 1.06, 0.94)  # 被压住时三种颜色各变暗多少（再乘上 Look.dim）
    veil: tuple = (0, 0, 0)  # 被压住时另外蒙上的颜色


@dataclass
class Look:
    """画面参数，测试里会随机改动，检验识别是否依赖某个固定数值。"""

    width: int = 792
    height: int = 1738
    unit: float = 9.77  # 每个单位多少像素，一张牌 8 个单位
    left: float = 86.0  # 坐标 (0,0) 的牌左上角在截图里的位置
    top: float = 330.0
    bar_top: float = 1330.0
    dim: float = 0.6  # 被压住的牌的亮度
    background: tuple = (196, 248, 143)
    art: Art = Art()
    jpeg: int = 88  # 模拟镜像视频流的压缩噪声
    icons: tuple = tuple(ICONS)
    banner: bool = False  # 顶部弹出一条通知
    buttons: tuple = ()  # 和牌一样大的白色按钮，考验识别
    bar_scale: float = 1.0  # 槽里的和移出的牌，画得比牌堆里大多少
    bar_gap: float = 8.6  # 槽里两张牌隔多远（再乘上 bar_scale）


# 2026 年 12 月在 iPhone 镜像里量到的画法。被压住的牌就是整张乘以 0.604
REAL = Look(
    width=786, height=1724, unit=11.333, left=31.0, top=300.0, bar_top=1405.0, bar_scale=1.06, bar_gap=8.08,
    dim=0.604, background=(195, 254, 138), jpeg=95,
    art=Art(line=0.03, face=0.94, lip=0.11, radius=0.09, cream=(245, 255, 206), edge=(48, 66, 18), lips=((113, 163, 22), (113, 163, 22)), tint=(1.0, 1.0, 1.0)),
)  # fmt: skip


NAMES = "移出", "撤回", "洗牌"
FILE = "文件传输助手"


@dataclass
class Shop:
    """按下道具按钮以后会遇到什么。真机上的弹窗还没见过，这里把想得到的情况都造出来。"""

    offer: tuple[str, ...] = ("分享获取",)  # 弹窗上的按钮
    twice: bool = False  # 分享回来只是送了一个，还要再按一次才用上
    stay: float = 3.0  # 离开游戏不到这么久，就不算真的分享过
    chats: tuple[str, ...] = ("小明", FILE, "一家人", "快递通知")  # 微信“最近聊天”里从上到下是谁
    recent: tuple[str, ...] = ()  # “最近转发”里有谁
    opens: str = ""  # 点了某个人，确认框里却是另一个人
    extra: dict = field(default_factory=dict)  # 按钮上的字 → 点了会怎样："用"“广告”“关”
    shut: str = ""  # 道具弹窗上不要了的按钮
    home: str = "开始游戏"  # 首页上的按钮
    over: tuple[str, ...] = ("返回首页", "重新挑战")  # 输了以后的按钮，从上到下
    sure: bool = False  # 重新开始之前还要再问一句


@dataclass
class Word:
    """弹窗上的一行字。act：点了会怎样；pad：字外面多大一圈也算点中。"""

    text: str
    x: float  # 中心
    y: float
    size: int = 34
    act: object = None
    pad: tuple[float, float] = (40, 24)
    color: tuple = (40, 40, 40)
    back: tuple | None = None  # 按钮底色


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", size)


@lru_cache(maxsize=None)
def _icon(ch: str, size: int) -> Image.Image:
    font = ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", 160)
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((100, 100), ch, font=font, embedded_color=True, anchor="mm")
    im = im.crop(im.getbbox())
    k = size / max(im.size)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)


@lru_cache(maxsize=None)
def _tile(ch: str, side: int, art: Art, dim: float | None) -> Image.Image:
    """画一张牌。4 倍超采样后缩小。"""
    q, w = 4, side * 4
    line, face, lip = art.line * w, art.face * w, art.lip * w
    tall = round(side * (2 * art.line + art.face + art.lip))
    im = Image.new("RGBA", (w, tall * q), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r, right = art.radius * w, w - 1 - line
    d.rounded_rectangle((0, 0, w - 1, tall * q - 1), r, fill=art.edge + (255,))
    d.rounded_rectangle((line, line, right, line + face + lip), r - line, fill=art.lips[1] + (255,))
    d.rounded_rectangle((line, line, right, line + face + lip / 2), r - line, fill=art.lips[0] + (255,))
    d.rounded_rectangle((line, line, right, line + face), r - line, fill=art.cream + (255,))
    im = im.resize((side, tall), Image.LANCZOS)
    icon = _icon(ch, round(side * art.icon))
    im.alpha_composite(icon, ((side - icon.width) // 2, max(0, round(side * (art.line + art.face / 2) - icon.height / 2))))
    a = np.asarray(im).astype(np.float32)
    if art.fade:
        a[..., :3] *= np.linspace(1, 1 - art.fade, tall)[:, None, None]
    if dim is not None:
        a[..., :3] = a[..., :3] * dim * np.array(art.tint) + np.array(art.veil) * (1 - dim)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


class FakePhone:
    """tiles: [(x, y, z, type)]，坐标单位和真实关卡一致。"""

    BAR = 7
    _drawn = _picture = None
    banner_height = 160

    def __init__(
        self, tiles, look: Look | None = None, seed: int = 0, fly: float = 0.25, vanish: float = 0.25, lag: float = 0.0, deaf: float = 0.0, shop: Shop | None = None
    ):
        self.look = look or Look()
        self.shop, self.page, self.under = shop, "", ""  # page：游戏上面盖着什么：弹窗、广告、选人、确认；under：为了哪个道具
        self.ready, self.sent, self.away = "", [], 0.0  # sent：发给过谁；away：什么时候离开游戏的
        self.hand, self.hold, self.spot, self.next_hand = None, None, (0.0, 0.0), 0.0  # hand：假装的用户，每秒问一次要点哪里
        self.rng = random.Random(seed)
        self.now = 0.0
        self.fly, self.vanish = fly, vanish
        self.swift = False  # 凑齐的三张一落定就不占格子了，只是画面上还没消失。真机是不是这样还不知道
        self.lag, self.touches = lag, []  # 从点击到画面有反应隔多久；还没有反应的点击
        self.deaf, self.heard = deaf, -9.0  # 点中一张以后，这么久之内的点击都不理会；上次点中是什么时候
        self.clicks = self.wasted = self.crowd = 0  # crowd：槽里最挤的时候有几张，凑齐了还没消失的也算。到 7 就输了
        self.drop_clicks = 0.0  # 点击丢失的概率
        self.gentle, self.hasty = False, 0.0  # hasty：不是慢慢点的时候，点击丢失的概率
        self.banner_until = -1.0  # 通知横幅显示到什么时候
        self.next_level = None  # 通关后自动进入的下一关
        self.again, self.games = [], 1  # again：重新开始以后依次是哪几副牌；games：打到第几局
        self.change_kind = False  # 变色牌：每次三消后，随机一张亮牌换图案
        self.freeze, self.stuck = (-1.0, -1.0), None  # freeze：从什么时候到什么时候，镜像的画面卡住不动；stuck：卡住的那一张
        self.toast: tuple | None = None  # 游戏里“只剩一半了”之类的提示条：(x, y, 宽, 高, 从什么时候, 到什么时候)
        self.crumbs: list[tuple[float, float]] = []  # 三张消掉以后，从槽里往下掉的碎屑：(中间的 x, 什么时候开始掉)
        self._bg = self._background()
        self._load(tiles)

    def _load(self, tiles) -> None:
        self.tiles = [dict(x=x, y=y, z=z, t=t, where="board") for x, y, z, t in tiles]
        mix = random.Random(len(self.tiles))  # 同一层里谁先画没有规律，所以厚度边可能盖住邻居，也可能被邻居盖住
        self.order = sorted(range(len(self.tiles)), key=lambda i: (self.tiles[i]["z"], mix.random()))
        self.bar: list[int] = []  # 槽里的牌，从左到右
        self.moving: list[tuple[int, float]] = []  # (牌, 到达时间)
        self.fading: list[tuple[list[int], float, int]] = []
        self.status = "playing"
        self.items = {"移出": 1, "撤回": 1, "洗牌": 1, "复活": 1}  # 这一局还能用几次

    # ---- 规则 ----
    def _over(self, a, b) -> bool:
        return abs(a["x"] - b["x"]) < TILE and abs(a["y"] - b["y"]) < TILE

    def covered(self, i: int) -> bool:
        me = self.tiles[i]
        return any(o["where"] == "board" and o["z"] > me["z"] and self._over(o, me) for o in self.tiles)

    def left(self) -> int:
        return sum(t["where"] in ("board", "out") for t in self.tiles)

    def _enter_bar(self, i: int) -> None:
        t = self.tiles[i]["t"]
        same = [k for k, j in enumerate(self.bar) if self.tiles[j]["t"] == t]
        trio = sum(self.tiles[self.bar[k]]["where"] == "bar" for k in same) == 2  # 正好凑齐三张的不算挤
        self.bar.insert(same[-1] + 1 if same else len(self.bar), i)
        self.tiles[i]["where"] = "bar"
        if not trio:
            self.crowd = max(self.crowd, len(self.bar))

    def _settle(self) -> None:
        """处理到时间的点击和动画：飞牌落槽、三张消除。"""
        while self.touches and self.touches[0][0] <= self.now:
            self._touch(*self.touches.pop(0))
        for i, at in list(self.moving):
            if at <= self.now:
                self.moving.remove((i, at))
                t = self.tiles[i]["t"]
                flying = [j for j, _ in self.moving]
                trio = [j for j in self.bar if self.tiles[j]["t"] == t and self.tiles[j]["where"] == "bar" and j not in flying]
                if len(trio) == 3:
                    for j in trio:
                        self.tiles[j].update(where="fading", slot=self.bar.index(j))
                    if self.swift:
                        self.bar = [j for j in self.bar if j not in trio]
                    self.fading.append((trio, at + self.vanish, 0))
        for item in list(self.fading):
            if item[1] <= self.now:
                self.fading.remove(item)
                self.crumbs = [c for c in self.crumbs if c[1] > self.now - 2] + [(self._bar_x(self.tiles[item[0][1]]["slot"]) + 4 * self.look.unit, item[1])]
                for j in item[0]:
                    self.tiles[j]["where"] = "gone"
                if not self.swift:
                    self.bar = [j for j in self.bar if j not in item[0]]
                if self.change_kind:
                    free = [i for i, t in enumerate(self.tiles) if t["where"] == "board" and not self.covered(i)]
                    kinds = [t["t"] for t in self.tiles if t["where"] == "board"]
                    if free:
                        self.tiles[self.rng.choice(free)]["t"] = self.rng.choice(kinds)
        if self.status == "playing" and not self.moving and not self.fading:
            if len(self.bar) >= self.BAR:
                self.status = "lost"
                if self.shop:
                    self.page, self.under = ("弹窗", "复活") if self.items["复活"] else ("输了", "")
            elif not self.bar and self.left() == 0:
                self.status = "won"
                if self.next_level:
                    self._load(self.next_level)
                    self.next_level = None

    # ---- 道具（由测试代码代替用户按下）----
    def use_move_out(self) -> None:
        self.sleep(1)
        self.items["复活" if self.status == "lost" else "移出"] = 0
        for k, i in enumerate(self.bar[:3]):
            self.tiles[i].update(where="out", slot=k)
        self.bar = self.bar[3:]
        if self.status == "lost":
            self.status = "playing"

    def use_revive(self) -> None:
        """用户再点一张让槽满（输掉），然后选择复活：槽里最左边三张移到一旁。"""
        free = [i for i in reversed(self.order) if self.tiles[i]["where"] in ("board", "out") and not self.covered(i)]
        x, y = self._place(min(free, key=lambda i: self.tiles[i]["where"]))  # 先点牌堆里的，没有了再点移出的
        self.click(x + 4 * self.look.unit, y + 4 * self.look.unit)
        self.sleep(1)
        assert self.status == "lost"
        self.use_move_out()

    def use_undo(self) -> None:
        """撤回：最近点进槽里的一张放回原来的地方。"""
        self.sleep(1)
        self.items["撤回"] = 0
        i = self.last
        self.bar.remove(i)
        self.tiles[i]["where"] = self.tiles[i]["was"]

    def use_shuffle(self) -> None:
        self.sleep(1)
        self.items["洗牌"] = 0
        live = [t for t in self.tiles if t["where"] == "board"]
        kinds = [t["t"] for t in live]
        self.rng.shuffle(kinds)
        for t, k in zip(live, kinds):
            t["t"] = k

    # ---- 道具按钮、弹窗和微信（设了 shop 才有）----
    def _buttons(self) -> dict[str, tuple[float, float]]:
        """三个道具按钮的中心。大小 144×109，是在真机上量的。考验白色按钮的时候不画，免得盖住它们。"""
        if self.look.buttons:
            return {}
        return {n: (self.look.width * x, self.look.bar_top + 16.2 * self.look.unit + 54) for n, x in zip(NAMES, (0.206, 0.5, 0.794))}

    def words(self) -> list[Word]:
        """现在盖在游戏上面的东西。"""
        w, shop, blue = self.look.width, self.shop, (70, 160, 240)
        out: list[Word] = []
        if self.page == "弹窗":
            title = "槽位已满" if self.under == "复活" else self.under + "道具"
            tip = {"移出": "移出三张牌，放到一旁", "撤回": "撤回刚刚点的一张牌", "洗牌": "随机打乱还没点的牌", "复活": "复活后移出三张牌"}[self.under]
            out = [Word(title, w / 2, 620, 48), Word(tip, w / 2, 720, 30)]
            for k, text in enumerate(shop.offer):
                what = shop.extra.get(text) or ("选人" if "分享" in text else "广告" if "视频" in text or "广告" in text else "用")
                out.append(Word(text, w / 2, 860 + 130 * k, 40, what, color=(255, 255, 255), back=blue))
            if self.under == "复活":
                out.append(Word("重新挑战", w / 2, 860 + 130 * len(shop.offer), 34, "输了", back=(220, 220, 220)))
            elif shop.shut:
                out.append(Word(shop.shut, w / 2, 860 + 130 * len(shop.offer), 34, "关", back=(220, 220, 220)))
        elif self.page == "公告":
            out = [Word("活动公告", w / 2, 620, 48), Word("每日挑战更新啦", w / 2, 720, 30), Word("看视频领取", w / 2, 860, 40, "广告", color=(255, 255, 255), back=blue)]
            out += [Word("我知道了", w / 2, 990, 40, "关", color=(255, 255, 255), back=blue)]
        elif self.page == "首页":
            out = [Word("羊了个羊", w / 2, 420, 90), Word(shop.home, w / 2, 1240, 48, "开局", color=(255, 255, 255), back=blue), Word("排行榜", 130, 1500, 30, "关")]
        elif self.page == "输了":
            out = [Word("挑战失败", w / 2, 620, 48), Word("差一点就打通了，再接再厉", w / 2, 720, 30)]
            out += [Word(t, w / 2, 860 + 130 * k, 40, "首页" if "首页" in t else "问一句" if shop.sure else "开局", color=(255, 255, 255), back=blue) for k, t in enumerate(shop.over)]
        elif self.page == "问一句":
            out = [Word("确定要重新开始吗", w / 2, 700, 36), Word("取消", w / 2 - 150, 900, 36, "输了", back=(220, 220, 220)), Word("确定", w / 2 + 150, 900, 36, "开局", back=(220, 220, 220))]
        elif self.page == "广告":
            out = [Word("广告", 90, 150, 28), Word("15秒后可领取奖励", w - 190, 150, 28), Word("立即下载", w / 2, 1200, 40, "买", color=(255, 255, 255), back=blue)]
        elif self.page in ("选人", "确认"):
            tap = "选人" if self.page == "选人" else ""  # 弹出确认框以后，后面的就点不到了
            out = [Word("取消", 80, 160, 32, tap and "回游戏"), Word("选择一个聊天", w / 2, 160, 34), Word("多选", w - 80, 160, 32), Word("搜索", w / 2, 240, 30)]
            y = 330
            if shop.recent:
                out.append(Word("最近转发", 100, y, 26))
                out += [Word(n, 110 + 180 * k, y + 170, 24, tap and "给" + n) for k, n in enumerate(shop.recent)]
                y += 240
            out += [Word("最近聊天", 100, y, 26), Word("创建新的聊天", w - 130, y, 26)]
            out += [Word(n, 160 + 18 * len(n), y + 90 + 110 * k, 34, tap and "给" + n, (300, 40)) for k, n in enumerate(shop.chats)]
            if self.page == "确认":
                out = [q for q in out if not (580 < q.y < 1060 and q.x + q.size * len(q.text) / 2 > 110)]  # 被确认框盖住了
                out.append(Word("", w / 2, 800, 1, None))  # 白色的确认框，画的时候用
                out += [Word("发送给：", 220, 640, 34), Word(self.to, 260 + 17 * len(self.to), 720, 32), Word("[小程序]羊了个羊", 290, 820, 26), Word("给朋友留言", 250, 900, 26)]
                out += [Word("取消", w / 2 - 150, 1000, 36, "选人"), Word("发送", w / 2 + 150, 1000, 36, "发", color=(80, 170, 90))]
        return out

    def _tap(self, x: float, y: float) -> None:
        """点了弹窗上的东西。"""
        for q in reversed(self.words()):
            half = q.size * len(q.text) / 2 + q.pad[0], q.size / 2 + q.pad[1]
            if q.act and abs(x - q.x) < half[0] and abs(y - q.y) < half[1]:
                break
        else:
            self.wasted += 1
            return
        name = self.under
        if q.act == "用":
            self._gain(name)
        elif q.act == "关":
            self.page = ""
        elif q.act == "买":
            self.page, self.under = "", q.act  # 测试里绝不该走到这里
        elif q.act == "输了":
            self.page, self.under = "输了", ""
        elif q.act == "开局":
            self.page, self.games = "", self.games + (self.status == "lost")
            if self.status == "lost":
                self._load(self.again.pop(0))
        elif q.act == "发":
            self.sent.append(self.to)
            self.page = "弹窗" if name == "复活" else ""
            if self.now - self.away >= self.shop.stay:
                self._gain(name)
        elif q.act == "回游戏":
            self.page = "弹窗" if name == "复活" else ""
        elif q.act.startswith("给"):
            self.page, self.to = "确认", self.shop.opens or q.act[1:]
        else:
            if self.page != "确认" and q.act == "选人":
                self.away = self.now
            self.page = q.act

    def _gain(self, name: str) -> None:
        self.page = ""
        if self.shop.twice and name != "复活" and self.ready != name:
            self.ready = name
            return
        self.ready = ""
        {"移出": self.use_move_out, "复活": self.use_move_out, "撤回": self.use_undo, "洗牌": self.use_shuffle}[name]()

    # 假装的用户：hand(phone) 每秒被问一次，返回要点的地方
    def rest(self) -> None:
        self.next_hand = self.now + 1

    def resume(self) -> None:
        pass

    def idle(self) -> float:
        return 1e9

    def ahead(self) -> bool:
        return True

    def finger(self) -> tuple[bool, tuple[float, float]]:
        if self.hold is not None and self.now >= self.hold + 0.15:
            self.hold = None
            self.click(*self.spot)
        elif self.hold is None and self.hand and self.now >= self.next_hand:
            self.next_hand = self.now + 1
            if at := self.hand(self):
                self.spot, self.hold = at, self.now
        return self.hold is not None, self.spot

    # ---- 设备接口 ----
    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self._settle()

    def clock(self) -> float:
        return self.now

    def click(self, x: float, y: float) -> None:
        self.clicks += 1
        self.touches.append((self.now + self.lag, x, y))
        self._settle()

    def _touch(self, at: float, x: float, y: float) -> None:
        if self.page:
            return self._tap(x, y)
        if self.shop and self.status == "playing":
            for name, (bx, by) in self._buttons().items():
                if abs(x - bx) < 72 and abs(y - by) < 54:
                    if self.items[name] and (name != "撤回" or self.bar):
                        self.under = name
                        self._gain(name) if self.ready == name else setattr(self, "page", "弹窗")
                    return
        if self.status != "playing" or at - self.heard < self.deaf or self.rng.random() < self.drop_clicks + (0 if self.gentle else self.hasty):
            self.wasted += 1
            return
        for i in [*reversed(self.order)]:
            t = self.tiles[i]
            if t["where"] not in ("board", "out"):
                continue
            px, py = self._place(i)
            side = TILE * self.look.unit * (self.look.bar_scale if t["where"] == "out" else 1)
            if px <= x < px + side and py <= y < py + side:
                if t["where"] == "board" and self.covered(i):
                    break
                t["from"], t["was"], self.heard = (px, py), t["where"], at
                self._enter_bar(i)
                self.last = i
                self.moving.append((i, self.now + self.fly))
                return
        self.wasted += 1

    def _place(self, i: int) -> tuple[float, float]:
        t, k = self.tiles[i], self.look
        if t["where"] == "out":
            return self._bar_x(t["slot"] + 2), k.bar_top - 11.2 * k.unit * k.bar_scale
        return k.left + t["x"] * k.unit, k.top + t["y"] * k.unit

    def _bar_x(self, k: int) -> float:
        pitch = self.look.unit * self.look.bar_gap * self.look.bar_scale
        return self.look.width / 2 - pitch * 3.5 + pitch * k + 0.3 * self.look.unit

    def _background(self) -> Image.Image:
        k, r = self.look, random.Random(7)
        im = Image.new("RGB", (k.width, k.height), (38, 38, 38))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((16, 76, k.width - 16, k.height - 16), 60, fill=k.background)
        for _ in range(60):
            x, y = r.randint(40, k.width - 60), r.randint(230, k.height - 80)
            for a in (-6, 0, 6):
                d.line((x, y, x + a, y - r.randint(8, 16)), fill=(110, 170, 70), width=2)
        for x, y in k.buttons:
            s = TILE * k.unit
            d.rounded_rectangle((x, y, x + s, y + s), 10, fill=(255, 255, 255), outline=(40, 40, 40), width=3)
            d.line((x + s * 0.3, y + s * 0.5, x + s * 0.7, y + s * 0.5), fill=(90, 90, 90), width=8)
        d.ellipse((40, 170, 100, 230), fill=(255, 255, 255), outline=(40, 40, 40), width=4)
        d.rounded_rectangle((k.width // 2 - 90, 165, k.width // 2 + 90, 225), 18, fill=(255, 255, 255), outline=(40, 40, 40), width=4)
        u = k.unit
        x0, x1, tall = self._bar_x(0) - 1.2 * u, self._bar_x(7) + 0.6 * u, 8.8 * u * k.bar_scale
        d.rounded_rectangle((x0, k.bar_top - 1.4 * u, x1, k.bar_top + tall + 0.8 * u), 14, fill=(150, 88, 38), outline=(70, 36, 14), width=5)
        d.rounded_rectangle((x0 + 9, k.bar_top - 0.6 * u, x1 - 9, k.bar_top + tall), 8, fill=(196, 128, 62))
        return im

    def capture(self) -> np.ndarray:
        self._settle()
        state = repr((self.tiles, self.bar, self.status, self.now < self.banner_until, self.now if self.moving else 0, self.look, self.items, self.page, self.under))
        if state != self._drawn:  # 画面没变就不重画，测试快很多
            self._drawn, self._picture = state, self._draw()
        shot = self._picture.copy()
        top = int(self.look.bar_top + 10.5 * self.look.unit * self.look.bar_scale)
        for x, since in self.crumbs if not self.page else ():  # 真机上，除了这些碎屑和飞着的牌，画面是完全静止的
            if 0 <= (f := self.now - since) < 1:
                for j in range(9):
                    cx, cy = int(x + (j * 67) % 260 - 130), int(top + (len(shot) - 40 - top) * (0.8 * f + 0.2 * (j * 5 % 9) / 9))
                    shot[cy : cy + 7, max(0, cx) : cx + 7] = (235, 190, 90) if j % 2 else (150, 200, 120)
        if self.toast and self.toast[4] <= self.now < self.toast[5]:  # 半透明的黑底，边上是糊的
            x, y, w, h = map(int, self.toast[:4])
            dark = np.zeros(shot.shape[:2], np.float32)
            dark[max(0, y) : y + h, max(0, x) : x + w] = 0.95
            shot = (shot * (1 - cv2.GaussianBlur(dark, (0, 0), 6))[..., None]).astype(np.uint8)
        if self.freeze[0] <= self.now < self.freeze[1]:
            self.stuck = shot = shot if self.stuck is None else self.stuck
        else:
            self.stuck = None
        shot.flags.writeable = False  # 真机上有一种截图方式给的就是只读的
        return shot

    def _draw(self) -> np.ndarray:
        k, side = self.look, round(TILE * self.look.unit)
        im = self._bg.copy()

        def paste(i, xy, dim=None, scale=1.0):
            tile = _tile(k.icons[self.tiles[i]["t"]], round(side * scale), k.art, dim)
            im.paste(tile, (round(xy[0]), round(xy[1])), tile)

        for i in self.order:
            t = self.tiles[i]
            if t["where"] == "board":
                paste(i, self._place(i), k.dim if self.covered(i) else None)
            elif t["where"] == "out":
                paste(i, self._place(i), scale=k.bar_scale)
        flying = {i: at for i, at in self.moving}
        for slot, i in enumerate(self.bar):
            goal, scale = (self._bar_x(slot), k.bar_top), k.bar_scale
            if i in flying:
                f = 1 - max(0.0, flying[i] - self.now) / self.fly
                a = self.tiles[i]["from"]
                goal, scale = (a[0] + (goal[0] - a[0]) * f, a[1] + (goal[1] - a[1]) * f), 1 + (scale - 1) * f
            paste(i, goal, scale=scale)
        for i in [i for trio, *_ in self.fading for i in trio if self.swift]:
            paste(i, (self._bar_x(self.tiles[i]["slot"]), k.bar_top), scale=k.bar_scale)
        d = ImageDraw.Draw(im)
        for name, (x, y) in self._buttons().items():
            lit = self.items[name] > 0
            d.rounded_rectangle((x - 72, y - 54, x + 72, y + 54), 22, fill=(34, 163, 254) if lit else (19, 81, 126), outline=(16, 40, 60), width=5)
            d.text((x, y + 8), name, font=_font(40), fill=(255, 255, 255) if lit else (128, 128, 128), anchor="mm", stroke_width=3, stroke_fill=(20, 30, 40))
            if lit:
                d.ellipse((x + 48, y - 68, x + 84, y - 32), fill=(250, 90, 60), outline=(255, 255, 255), width=3)
                d.text((x + 66, y - 50), "+", font=_font(30), fill=(255, 255, 255), anchor="mm")
        if self.page:
            self._cover(im)
            d = ImageDraw.Draw(im)
        elif self.status != "playing":
            d.rounded_rectangle((90, 560, k.width - 90, 1100), 40, fill=(255, 255, 255), outline=(40, 40, 40), width=6)
            d.rounded_rectangle((220, 940, k.width - 220, 1040), 30, fill=(90, 200, 90) if self.status == "won" else (240, 120, 90))
        if k.banner or self.now < self.banner_until:
            d.rounded_rectangle((40, 100, k.width - 40, 100 + self.banner_height), 40, fill=(235, 235, 240))
        out = np.asarray(im)
        if k.jpeg < 100:
            ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, k.jpeg])
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
        return np.ascontiguousarray(out)


    def _cover(self, im: Image.Image) -> None:
        """把弹窗、广告或微信画在游戏上面。"""
        w, h, words = self.look.width, self.look.height, self.words()
        inside = (16, 76, w - 16, h - 16)
        if self.page in ("弹窗", "输了", "问一句", "公告"):
            im.paste(Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), 0.6).crop(inside), inside[:2])
            ImageDraw.Draw(im).rounded_rectangle((90, 540, w - 90, 1000 + 130 * len(self.shop.offer)), 40, fill=(255, 255, 255))
        elif self.page == "首页":
            ImageDraw.Draw(im).rectangle(inside, fill=self.look.background)
        else:
            ImageDraw.Draw(im).rectangle(inside, fill=(246, 246, 246) if self.page != "广告" else (120, 90, 140))
        d = ImageDraw.Draw(im)
        for q in words:
            if not q.text:  # 确认框
                im.paste(Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), 0.5).crop(inside), inside[:2])
                d = ImageDraw.Draw(im)
                d.rounded_rectangle((110, 580, w - 110, 1060), 24, fill=(255, 255, 255))
                continue
            if q.back:
                half = q.size * len(q.text) / 2 + q.pad[0], q.size / 2 + q.pad[1]
                d.rounded_rectangle((q.x - half[0], q.y - half[1], q.x + half[0], q.y + half[1]), 20, fill=q.back)
            d.text((q.x, q.y), q.text, font=_font(q.size), fill=q.color, anchor="mm")


# ---- 关卡 ----
def modern_shape(rng: random.Random | None = None) -> list[tuple[int, int, int]]:
    """和真实关卡同一风格的牌位：顶部大片、四座窄塔、两摞盲堆、两个下角。"""
    rng = rng or random.Random(0)
    out: list[tuple[int, int, int]] = []

    def pair(x, y, z):
        for a in {x, 56 - x}:
            if not any(p[2] == z and abs(p[0] - a) < TILE and abs(p[1] - y) < TILE for p in out):
                out.append((a, y, z))

    tower = rng.randint(13, 17)
    for z in range(1, tower + 1):
        for ey in (16, 32):
            if z % 2:
                pair(24, ey - 4, z), pair(16, ey + 4, z)
            else:
                pair(20, ey, z)
    for k in range(3):
        ox, oy = (0, 4) if k % 2 == 0 else (4, 0)
        spots = [(x, y) for x in range(ox + 8, 29, 8) for y in range(oy, 45, 8)]
        for x, y in rng.sample(spots, min(len(spots), rng.randint(12, 16))):
            pair(x, y, tower + 1 + k)
    for k in range(rng.randint(8, 11)):
        pair(24, 53 + k, k + 1)
    for y in (56, 64):
        for x in (4, 12):
            pair(x, y, 1), pair(x, y, 3)
    pair(8, 60, 2)
    while len(out) % 3:
        out.pop(rng.randrange(len(out)))
    return out


def daily_shape(rng: random.Random | None = None) -> list[tuple[int, int, int]]:
    """照近期每天第二关的套路造一关：4 个塔单元叠 19 层，上面几层大片刚好盖住下一层，两个下角有小堆，正下方有两摞盲堆。"""
    rng = rng or random.Random(0)
    out: list[tuple[int, int, int]] = []

    def put(x, y, z):
        if 0 <= x <= 56 and 0 <= y <= 48 and not any(p[2] == z and abs(p[0] - x) < TILE and abs(p[1] - y) < TILE for p in out):
            out.append((x, y, z))

    # 每个单元是“一张”和夹着它的“两张”，一层一层交替；左右对称
    x0, y0 = rng.choice((16, 20)), rng.choice((12, 16))
    dx, dy = rng.choice(((4, -4), (4, 4), (4, 0)))
    top_is_pair = rng.random() < 0.6
    for z in range(1, 20):
        for y in (y0, y0 + 20):
            if (z % 2 == 1) == top_is_pair:
                for s in (1, -1):
                    put(x0 + s * dx, y + s * dy, z)
                    put(56 - x0 - s * dx, y + s * dy, z)
            else:
                put(x0, y, z)
                put(56 - x0, y, z)
    # 大片：每一层的每张牌都斜着被上面四张盖住，越往上越宽；最上面一两层只有一部分
    wide = rng.choice((3, 4, 4, 5))
    for z in range(20, 20 + wide):
        below = [p for p in out if p[2] == z - 1]
        spots = sorted({(x + a, y + b) for x, y, _ in below for a in (-4, 4) for b in (-4, 4)})
        left = 20 + wide - 1 - z  # 上面还有几层
        keep = (0.25, 0.7, 0.9, 1.0, 1.0)[left]
        for x, y in spots:
            if x <= 28 and rng.random() < keep:
                put(x, y, z)
                put(56 - x, y, z)
    for x in (4, 12, 44, 52):
        for y in (56, 64):
            out += [(x, y, 1), (x, y, 3)]
    out += [(8, 60, 2), (48, 60, 2)]
    for k in range(rng.randint(10, 13)):
        out += [(24, 57 + k, k + 1), (32, 57 + k, k + 1)]
    while len(out) % 3:
        top = max(p[2] for p in out)
        out.remove(next(p for p in out if p[2] == top))
    return out if 219 <= len(out) <= 264 else daily_shape(rng)  # 真实关卡都在这个范围里


def deal(shape, kinds: int = 15, seed: int = 0, neat: bool = False) -> list[tuple[int, int, int, int]]:
    """给每张牌发图案。neat=False：完全随机。True：照真机的规律，上面一半只用 6 种，下面用别的，凑成三张的都离得不远。"""
    rng = random.Random(seed)
    if neat:
        order = sorted(range(len(shape)), key=lambda i: (-shape[i][2], rng.random()))
        names, half = rng.sample(range(kinds), kinds), len(shape) // 6
        bag = [t for g in range(len(shape) // 3) for t in [names[g % 6] if g < half else names[6 + g % (kinds - 6)]] * 3]
        bag = [t for _, t in sorted((i + rng.random() * 10, t) for i, t in enumerate(bag))]  # 附近的打乱一点
        return [(*shape[i], t) for i, t in sorted(zip(order, bag))]
    bag = [t for g in range(len(shape) // 3) for t in [g % kinds] * 3]
    rng.shuffle(bag)
    return [(*p, t) for p, t in zip(shape, bag)]


if __name__ == "__main__":  # 看一眼仿真画面
    from pathlib import Path

    phone = FakePhone(deal(daily_shape(), seed=1))
    side = TILE * phone.look.unit
    for _ in range(4):
        i = next(i for i in reversed(phone.order) if phone.tiles[i]["where"] == "board" and not phone.covered(i))
        x, y = phone._place(i)
        phone.click(x + side / 2, y + side / 2)
        phone.sleep(1)
    out = Path(__file__).parent / "out" / "fake.png"
    out.parent.mkdir(exist_ok=True)
    Image.fromarray(phone.capture()).save(out)
    print(out, len(phone.tiles), "张牌")
