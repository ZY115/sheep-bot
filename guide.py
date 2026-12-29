"""带路：从游戏首页进关卡，过了一关等下一关，输了重新开始，直到看见一副新的牌。

和 items.py 一样靠读屏幕上的字，只点认得的按钮；不看广告，不分享，不登录授权。认不出来就请用户自己点，看到牌会自动接着玩。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from items import lit_playfield, NOPE, Text, bare, buttons, floor, in_wechat, spell
from player import ExpiredClick, Halt, Stop
from tape import hide_top
from vision import Eye, Face, small

AGAIN = re.compile("重新(挑战|开始|来过|闯关)|再来(一次|一局|一把)?|再(次|战)?挑战(一次)?|再试(一次)?|再玩(一次|一局)|重来(一次|一局)?|重玩|重试")
GO = re.compile("(开始|进入)(游戏|闯关|关卡)|(点击)?(进入|开始|挑战|前往|去)第?[一二三四12]关|加入羊群|(进入|开始|挑战|前往|去)?下一关")
NEXT = re.compile("加入羊群|(进入|开始|挑战|前往|去)?下一关")  # 只有首页、过关页才有：看见它，原来那一局就肯定不在眼前了
MAYBE_GO = re.compile("(开始|进入|今日|每日|立即|马上|去)挑战|开始")  # 也可能是活动弹窗上的，点了就跑到别处去了
ON = re.compile("继续(游戏|挑战|闯关)?")  # 输了以后的“继续”多半是要看广告复活，不点
YES = re.compile("好的?|确定|确认|是的?")
QUIT = re.compile("放弃(复活|挑战|机会)?|不复活(了)?|结束(游戏|挑战|本局)?|返?回到?(首页|主页)")
SHUT = re.compile("我?已?(知道|知晓)(了|啦)?[！!]?|关闭|取消|跳过|暂不(?!使用).{0,2}|(开心|直接)?收下(奖励)?|" + NOPE)  # 公告、活动之类的弹窗。“暂不使用”是不同意协议，点了会退出去
COSTLY = re.compile("广告|视频|观看|购买|充值|支付|付费|花费|消耗|解锁|开通|会员|订阅|¥|￥|[0-9一二两三五六十百]元|钻石|金币|元宝|点券|余额|兑换|礼包|[特优]惠|抢购|首充|月卡|特权|仅需|[0-9]折")  # 页面上有这些字，“确定”“好的”“继续”就可能是同意看广告、花钱
GIFT = re.compile("(获得|得到|奖励|恭喜).{0,6}(钻石|金币|元宝|点券|礼包)|(钻石|金币|元宝|点券|礼包) ?[+＋] ?[0-9]+")  # 已经送到手的，不是要花钱
BEG = re.compile("(分享|邀请|转发).*继续")  # 要分享才能继续
CARRY = re.compile("(是否|要不要)[^不，。]{0,6}(继续|恢复)|(?<![不再能可会法])(?<!不[想要])继续[^不，。！!]{0,12}[吗嘛？?]")  # 问要不要接着玩。“无法继续”“不再继续”是反着问的
PRIZE = re.compile("(钻石|金币|元宝|点券|礼包) ?[xX×*] ?[0-9]+")  # 单独一行。页面上说了恭喜，才是送的，不然是价钱
NETWORK = re.compile("网络|联网|断网|连接|超时|断开|断线|掉线|加载|服务器")  # 网不好时的弹窗，点了没有坏处
RENEW = re.compile("更新|升级|版本|重启|新的一天")  # 这时候的“重新加载”“刷新”会换掉这一局
RETRY = re.compile("(点击)?(重试|重连|刷新)|重新(连接|加载)|再试(一次)?")
RISKY = re.compile("退出|离开|删除|授权|登录|支付|购买|下载|安装|重启|更新|升级|版本|协议|隐私|条款|同意|允许|申请|认证|实名|身份|手机号|绑定|跳转|打开|前往|小程序|关注|公众号|添加")  # 问的是这些事，就不点“确定”
LEAVE = re.compile("重新|重来|放弃|结束|返回|首页|丢失|不会保存|清空|重置|作废|刷新")  # 还没输的时候，这些也不能确定
LOSS = re.compile("(挑战|闯关|通关|游戏|本局)失败|很遗憾|差一点|槽.{0,3}满|复活|(?<!后)(挑战|游戏|本局)结束")  # 明说输了
MAYBE = re.compile("失败|重新(挑战|开始)|再来一(次|局)")  # 输了会有，暂停、断网时也会有
PAUSED = re.compile("暂停|未完成|继续(游戏|挑战|闯关)")  # 这一局还在，“重新开始”会把它扔掉
ELSE = re.compile("广告.?|推广|赞助.?|(立即|免费|马上|点击)?(下载|试玩|体验|安装)|查看详情|了解(更多|详情)|打开应用|.*邀请你(?!的).*|.*[和跟向与约]你.{0,4}(PK|对战|挑战).*|.*(PK|对战)邀请.*")  # 有一整行是这样的：别家的广告、好友的邀请，上面的“开始游戏”“去挑战”不是这一关的
OURS = re.compile("加入羊群")  # 只有这个游戏才这么写
BAD = re.compile("广告|视频|购买|充值|支付|付费|开通|会员|订阅|¥|￥|授权|允许|同意|登录|下载|安装|分享|邀请|转发|删除")
DONE = re.compile("^(恭喜)?[你您]?(今日|今天)?的?(关卡|挑战)?[你您]?已经?(成功)?通关(?![^！!。~]*([0-9人率%％]|第一关))")  # “今日已通关 23456 人”“好友小明已通关”不是说你
LATER = re.compile("签到|次数|道具|抽奖|领取|奖励|分享")  # “明天再来”说的是这些事，不是关卡


def pick(texts: list[Text], state: str, tried: Counter) -> Text | None:
    """接下来点哪个按钮。state：“开局”= 还没进关卡；“中途”= 正打着，被弹窗盖住了；“输了”= 可以点“放弃”“重新挑战”。

    tried：每个按钮点过几次，点两次没用就不再点。
    """
    label = [t for t in texts if len(t.text) <= 8 and not BAD.search(t.text) and tried[t.text] < (4 if SHUT.fullmatch(t.text) else 2)]  # 连着几个弹窗，可能都叫“我知道了”
    some = lambda words: any(words.search(t.text) for t in texts)
    happy = some(re.compile("恭喜|过关|通关|签到"))
    price = [t for t in texts if BEG.search(t.text) or (COSTLY.search(GIFT.sub("", t.text)) and not (happy and PRIZE.fullmatch(t.text)))]
    cost = [t for t in price if not re.fullmatch("广告.?", t.text)]  # 只有“广告”两个字的，是底下那条横幅的角标
    alive = going = any(PAUSED.search(t.text) for t in texts if t not in price)
    over = any(LOSS.search(t.text.replace("复活", "") if going else t.text) for t in texts)  # 写着“继续游戏”的页面上，光有“看视频得复活机会”不算输
    menu = some(re.compile("暂停")) or (some(re.compile("未完成")) and any(AGAIN.fullmatch(t.text) for t in texts))  # 看得出是暂停的页面，或者问接着打还是重新开始
    if cost and (not menu or any(re.search("继续|恢复", t.text) for t in cost)):  # 花了钱才能继续。一句话也许认成了两行，“是否花费10金币”下面那行“继续游戏？”看不出要花钱
        alive = False
    on = [ON] if alive or not price else []  # 暂停的页面上也许还有“看视频得道具”，不碍事
    net = [RETRY] if some(NETWORK) and not some(RENEW) and not cost else []
    yes = [] if price or some(RISKY) or (state != "输了" and any(LEAVE.search(RETRY.sub("", t.text)) for t in texts)) else [YES]
    ask = alive and some(CARRY)  # 问要不要接着打没打完的那一局：答应
    on, shut = on + (yes if ask else []), [] if ask and not yes else [SHUT]  # 说不准点哪个是接着打，就别点“取消”
    maybe = (MAYBE_GO, *shut) if any(GO.fullmatch(t) for t in tried) else (*shut, MAYBE_GO)  # 点过“开始游戏”以后问的“开始挑战”，才是接着往里走；不然能关掉就先关掉
    ways = {"开局": (*((*on, GO) if alive else (GO, *on)), *([AGAIN] if over and not alive else []), *maybe, *yes), "中途": (*net, *on, *shut, *yes), "输了": (AGAIN, GO, MAYBE_GO, *yes, QUIT, SHUT)}[state]  # 牌局还在的时候，能关掉就不点“确定”
    if any(ELSE.fullmatch(t.text) for t in texts):  # 也可能只是自家页面底下的一条横幅：别处看得出是自己的页面，就只不点那几个说不清是谁家的
        ways = [w for w in ways if w not in (GO, MAYBE_GO, YES)] if some(LOSS) or alive or net else [OURS, SHUT]
    for words in ways:
        if found := [t for t in label if words.fullmatch(t.text)]:
            return max(found, key=lambda t: (round(t.h / 6), t.y))  # 按钮上的字大，也靠下
    return None


def done(texts: list[Text]) -> bool:
    """页面上写着今天已经通关了。"""
    said = " ".join(t.text for t in texts)
    if any(re.search("第[二2]关|下一关", t.text) and "通关" not in t.text for t in texts):  # 后面还有一关
        return False
    return any(DONE.search(t.text) for t in texts) or (bool(re.search("明(日|天)再来", said)) and not LATER.search(said))


def stage(img: np.ndarray) -> tuple[int, int] | None:
    """最上面日期底下的小圆点：两个圆点连成一条线，实心的是正在打或者打过的。返回 (第几关, 一共几关)，看不清就是 None。"""
    h, w = img.shape[:2]
    part = cv2.cvtColor(np.ascontiguousarray(img[int(0.125 * h) : int(0.158 * h), int(0.42 * w) : int(0.58 * w)]), cv2.COLOR_RGB2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats((cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) < 60).astype(np.uint8))
    boxes = [s for s in stats[1:].tolist() if 0.08 * w < s[2] < 0.14 * w and 0.014 * h < s[3] < 0.026 * h]
    if len(boxes) != 1:
        return None
    x, y, bw, bh, _ = boxes[0]
    r = max(1, bh // 12)
    on = [float(part[y + bh // 2 - r : y + bh // 2 + r + 1, int(x + f * bw) - r : int(x + f * bw) + r + 1].mean()) > 150 for f in (0.22, 0.78)]
    return (2 if on[1] else 1, 2) if on[0] else None


def recall(home: Path | None, shape: tuple) -> Face | None:
    """槽的位置只跟窗口大小有关，以前学到过就直接用。"""
    file = home / "screen.json" if home else None
    if file and file.exists():
        try:
            d = json.loads(file.read_text())
            if tuple(d["shape"]) == tuple(shape):
                return Face(*d["bar"])
        except (ValueError, KeyError, TypeError):  # 坏了就当没有
            pass
    return None


class Guide:
    ALONE = 60.0  # 自己最多试这么久，还不行就请用户来
    IDLE = 20.0  # 这么久界面没变、也没有可点的，就不再等了，早点请用户来
    AWAY = 10.0  # 请过用户，可这么久鼠标没动、界面也没变，又有认得的按钮：没人来，自己接着点
    WAIT = 900.0  # 请了用户以后，最多等这么久

    def __init__(self, phone, read, home: Path | None = None, say=print):
        self.phone, self.read, self.home, self.say = phone, read, home, say
        self.last, self.shots = None, 0  # 存过的上一张界面，存了几张
        self.seen: tuple = None, []  # 最近读过的一张图，和上面的字
        self.scene: np.ndarray | None = None  # 正打着的那一局没被盖住时的样子（缩略图）：弹窗后面还看得见它，就是在游戏里
        self.due: float | None = None  # 从什么时候起，就等用户的手停下来了
        self.eye: Eye | None = None  # 正打着的那一局认牌用的：牌有多大、在哪里都知道了，剩下一两张也认得出

    def words(self, img: np.ndarray) -> list[Text]:
        if self.seen[0] is not img:
            self.seen = img, self.read(img)
        return self.seen[1]

    def board(self, img: np.ndarray, new: bool = False) -> bool:
        """牌局摆在面前，没有弹窗盖着。new：还得是新开的一局，道具都没用过，槽是空的。"""
        spots = buttons(img) or spell(self.words(img), img)
        if not spots or (new and not all(ready for *_, ready in spots.values())):
            return False
        eye = self.eye if not new else None
        if eye is None:
            eye = Eye()
            eye.bar = recall(self.home, img.shape)
        frame = eye.look(img, learn=eye is not self.eye)
        return len(frame.faces) + len(frame.loose) >= (4 if new else 1) and len(frame.bar) < (1 if new else 7)

    def keep(self, log: Path | None, img: np.ndarray) -> None:
        """和上一张不一样的界面都存下来，下次好改进。"""
        last = self.last
        if not log or self.shots >= 20 or (last is not None and last.shape == img.shape and (np.abs(last[::4, ::4].astype(np.int16) - img[::4, ::4]).max(axis=2) > 30).mean() < 0.05):
            return
        self.last, self.shots = img, self.shots + 1
        log.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(log / f"界面{self.shots:02d}.jpg"), hide_top(img)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])

    def peek(self, log: Path | None, seconds: float = 6.0) -> None:
        """两关都打完了：只看看后面是什么界面，什么都不点。"""
        self.last, self.shots, begin = None, 0, self.phone.clock()
        while self.phone.clock() - begin < seconds:
            img = self.phone.capture()
            if self.ours(img, self.words(img)):
                self.keep(log, img)
            self.phone.sleep(0.5)

    @staticmethod
    def laid(img: np.ndarray, lost) -> bool:
        """输掉的那一局还摆在那里，上面没有弹窗。"""
        spots, was = buttons(img), lost.canvas
        return bool(spots) and was is not None and was.shape == img.shape and bare(img, spots, floor(was, spots))

    def over(self, player) -> bool:
        """牌局被盖住了，上面写着失败、复活之类的字，槽也确实可能满了：这一局已经输了。

        网络断了、暂停了，弹窗上也会有“失败”“重新开始”。槽没满就不可能输，不能把好好的一局扔掉。
        """
        img, self.scene = self.phone.capture(), small(player.canvas)
        texts = self.words(img)
        some = lambda words: any(words.search(t.text) for t in texts)
        paused = some(PAUSED) and (some(re.compile("暂停|继续")) or not some(MAYBE))  # “本关未完成 / 重新挑战”，又没有“继续”：是输了
        lost = some(LOSS) if paused or some(NETWORK) else some(LOSS) or some(MAYBE)
        if paused and not some(re.compile("失败|槽.{0,3}满|复活")):  # “暂停 / 继续游戏 / 结束游戏”
            lost = False
        return player.brim() and not self.board(img) and self.ours(img, texts) and lost

    @staticmethod
    def rescued(img: np.ndarray, lost) -> bool:
        """说好放弃的那一局又活了：用户自己用上了道具，槽里比刚才空，或者洗了牌（那个按钮暗了）。还是那副牌，就接着玩，不能再往里点。"""
        if lost.world is None or not lost.frame or not (spots := buttons(img)):
            return False
        now, was = lost.eye.look(img, learn=False), buttons(lost.canvas) if lost.canvas is not None else {}
        mixed = len(now.bar) < 7 and bool(was) and was["洗牌"][2] and not spots["洗牌"][2]
        return bool(now.faces or now.loose) and (mixed or len(now.bar) < min(6, len(lost.world.bar))) and lost.changed(now)

    def next_level(self, timeout=35.0):
        """单局模式只等待自动换关，或在两次核对后点击一次明确的下一关。"""
        phone = self.phone
        start, tapped, previous = phone.clock(), False, None
        while phone.clock() - start < timeout:
            img = phone.capture()
            if lit_playfield(img) and self.board(img):
                phone.sleep(.55)
                again = phone.capture()
                if lit_playfield(again) and self.board(again):
                    return True
                previous = None
                continue
            words = self.words(img)
            targets = [t for t in words if re.fullmatch(
                r"(点击)?(进入|开始|挑战|前往|去)?(下一关|第[二2]关)", t.text)
                and .3 * len(img) < t.center[1] < .94 * len(img)]
            if (tapped or not self.ours(img, words) or in_wechat(words) or len(targets) != 1
                    or any(BAD.search(t.text) or COSTLY.search(t.text) or AGAIN.search(t.text) for t in words)):
                previous = None
            else:
                hit = targets[0]
                if (previous and previous.text == hit.text
                        and max(abs(a-b) for a,b in zip(previous.center, hit.center)) < 5):
                    try:
                        phone.guarded_click(*hit.center)
                    except ExpiredClick:
                        previous = None
                        continue
                    tapped = True
                previous = hit
            phone.sleep(.28)
        return False

    def reach(self, lost=None, log: Path | None = None, wait: float | None = None, mid: bool | None = False, fill: bool = True, more: bool = False) -> bool:
        """走到牌局面前。lost：上一局没有办法了的 Player，要重新开始。wait：只等这么久，也不请用户来（过了一关、等下一关的时候用）。

        mid：有一局正打到一半，被弹窗盖住了。只关弹窗，不能重新开始。None = 说不准，看弹窗后面还有没有那一局。
        fill：上一局确实走不下去了，可以自己点满、输掉。不是的话，关掉弹窗以后要是又看到了原来那副牌，就接着玩。
        more：刚过了一关，知道后面还有。这时候写着的“已通关”说的是刚才那一关，不是今天的都打完了。
        """
        fresh = lost is not None and fill
        self.scene = small(lost.canvas) if lost is not None else self.scene
        phone, begin, tried, asked = self.phone, self.phone.clock(), Counter(), False
        self.last, self.shots, self.due, filled, taken = None, 0, None, 0, False  # filled：为了重新开始，自己点满了几次；taken：请过用户，没有人来，又自己接手了
        fresh_at, seen, alone, hand = begin, None, begin, None  # 界面上的字（或者用户的鼠标）最近一次有动静，是什么时候；从什么时候起又是自己在试
        to_do = begin  # 最近一次看着不像“今天已经通关”，是什么时候
        page, tapped = set(), -1e9  # 上次点按钮的时候界面上有哪些字，是什么时候点的
        while (now := phone.clock()) - begin < (wait or self.WAIT):
            img = phone.capture()
            if (ready := self.board(img, new=fresh)) or (fresh and self.rescued(img, lost)):
                phone.sleep(1.0)  # 再看一眼：牌可能还在一张张摆出来，或者正在飞
                again = phone.capture()
                if (self.board(again, new=fresh) if ready else self.rescued(again, lost)) and (not asked or self.back()):
                    if not ready:
                        self.say("  这一局又能玩了，接着玩。")
                    return True
                continue
            self.due, texts = None, [t for t in self.words(img) if t.y > 0.06 * len(img)]
            if (now_texts := sorted(t.text for t in texts)) != seen:
                fresh_at, seen = now, now_texts
            if asked:
                was, hand = hand, phone.finger()
                if hand != was:
                    fresh_at = now
            still = min(now - fresh_at, phone.idle()) / (1 if phone.ahead() else 6) if asked else 1e9  # 请过用户以后，他和界面都多久没动静了。他切去别的 App 了，就要等得更久才算没人
            full = still >= 3 * self.AWAY and fresh and filled < 3 and self.laid(img, lost)  # 要先点满输掉，才会问要不要重新开始
            ours = self.ours(img, texts)
            if ours:  # 微信聊天之类的不存
                self.keep(log, img)
            halfway = self.held(img, texts, tried, mid) if ours else bool(mid)
            if mid and not halfway:  # 打到一半，小程序自己重启、回到了首页；或者这一关其实已经打完了。后面一定还有，写着“已通关”也不能就此结束
                mid, more = False, True
            spot = pick(texts, "输了" if lost else "中途" if halfway else "开局", tried) if ours else None
            if lost or halfway or more or spot or wait is not None or not done(texts):
                to_do = now
            elif still >= self.AWAY and now - to_do >= self.AWAY:  # 没有可以点的了，还一直写着今天已经通关
                self.say("看起来今天已经通关了。")
                return False
            if spot and (asked or taken) and SHUT.fullmatch(spot.text) and any(re.search("广告|视频|奖励|[0-9]+ ?[秒sS]", t.text) for t in texts):
                spot = None  # 用户也许正在看广告领道具，别替他关掉
            if asked:
                if (full or (spot and still >= self.AWAY)) and self.back():
                    taken, asked, alone, fresh_at = True, False, phone.clock(), phone.clock()
                else:
                    phone.sleep(0.5)
                continue
            if full or (spot and now - alone < self.ALONE):
                if not full and now - tapped < 3 and page.issuperset(seen):  # 刚点过，也没有冒出新的字：也许只是镜像卡住了，弹窗其实已经关掉，再点就点到底下的牌了
                    phone.sleep(0.3)
                    continue
                try:
                    if full:
                        filled += 1
                        lost.overfill()
                    else:
                        self.say(f"  点“{spot.text}”。")
                        tried[spot.text] += 1
                        page, tapped = set(seen), now
                        phone.click(*spot.center)
                except Halt:
                    if not taken:
                        raise
                    phone.rest()  # 刚接手，用户就回来了：让给他
                    asked, hand, fresh_at = True, None, phone.clock()
                phone.sleep(2.5 if full else 1.2)
                continue
            if wait is None and (now - alone > (self.ALONE if ours else self.IDLE if more or tried else 3.0) or (not spot and now - fresh_at > self.IDLE)):
                self.say(f"\a{'没能自己重新开始' if lost else '没看到牌'}。请在镜像窗口里{'把弹窗关掉' if halfway and mid else '把弹窗关掉，或者进到关卡里' if halfway else '进到关卡里'}，看到牌我会自动{'接着玩' if halfway else '开始'}；不玩了就到终端里按 Ctrl+C。")
                phone.rest()
                asked = True
            phone.sleep(0.5)
        if wait is None:
            raise Stop(f"等了 {self.WAIT / 60:.0f} 分钟没有人来，已停止。再运行一次，会接着玩。")
        return False

    def held(self, img: np.ndarray, texts: list[Text], tried: Counter, mid: bool | None = None) -> bool:
        """弹窗下面盖着的，是不是正打着的那一局：是的话只能关掉弹窗，往里点会把它丢掉。mid：本来就知道是（True）、不是（False），还是说不准（None）。

        说不准就看弹窗后面的画面。可首页、过关页的背景和牌局差不多，看颜色分不出来，还要看上面写着什么：说了输赢，或者有“加入羊群”“下一关”又没有可以关的，就不是。
        """
        some = lambda words: any(words.fullmatch(t.text) and tried[t.text] < 4 for t in texts)
        if mid is False or (some(NEXT if mid else GO) and not some(SHUT)):
            return False
        return bool(mid) or (not done(texts) and not any(LOSS.search(t.text) for t in texts) and self.behind(img, self.scene))

    def back(self) -> bool:
        """把镜像切回前面，接着玩。切不过来（锁着屏、开着全屏的 App）就返回 False，接着等。

        用户的手还没停也接着等，最多一分钟：这时候就点的话，他再动一下鼠标，又得停下来。
        """
        now = self.phone.clock()
        self.due = self.due or now
        if self.phone.idle() < 2 and now - self.due < 60:
            return False
        self.due = None
        try:
            self.phone.resume()
        except SystemExit:
            return False
        return True

    @staticmethod
    def behind(img: np.ndarray, scene: np.ndarray | None) -> bool:
        """弹窗后面还是 scene（缩略图）那个画面，只是整个压暗了：好大一片都只差同一个倍数，而且不只是一种颜色。不管背景是草地还是雪地。"""
        if scene is None or scene.shape != small(img).shape:
            return False
        a, b = (v.reshape(-1, 3).astype(np.float32) for v in (scene, small(img)))
        lit = a.max(axis=1) > 60
        if lit.mean() < 0.3:
            return False
        a, b = a[lit], b[lit]
        hist, edge = np.histogram(b.sum(axis=1) / a.sum(axis=1), bins=100, range=(0.1, 1.1))
        k = edge[int(np.argmax(hist))] + 0.005
        same = np.abs(b - k * a).max(axis=1) < 14
        if same.mean() <= 0.25 or a[same].std(axis=0).max() <= 20:
            return False
        return bool(np.corrcoef(a[same].ravel(), b[same].ravel())[0, 1] > 0.8)  # 明暗要跟着一起变：一片深灰（微信的深色模式）不算

    def ours(self, img: np.ndarray, texts: list[Text]) -> bool:
        """现在是不是在游戏里。不是的话（微信聊天、桌面）什么都不点、也不存图。"""
        if in_wechat(texts) or sum(t.text in ("微信", "通讯录", "发现", "我") for t in texts) >= 2:  # 选人、确认发送，或者聊天列表
            return False
        if self.behind(img, self.scene):
            return True
        rgb = img[len(img) // 8 :: 8, ::8].astype(np.int16)
        gray = float((np.ptp(rgb, axis=2) < 12).mean()) > 0.75  # 几乎全是黑白灰，多半是聊天页面：里面有个“羊”字也不算，首页上的“羊了个羊”是大字
        if any("羊" in t.text and (not gray or t.h > 0.03 * len(img)) for t in texts):
            return True
        hsv = cv2.cvtColor(np.ascontiguousarray(img[::8, ::8]), cv2.COLOR_RGB2HSV)  # 草地的浅绿色；被弹窗压暗了也还是这个色调
        return float(((hsv[..., 0] > 38) & (hsv[..., 0] < 52) & (hsv[..., 1] > 60)).mean()) > 0.15
