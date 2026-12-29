"""自动用道具：点道具按钮，看弹出来的画面上写着什么，一步步点到道具生效。

屏幕上的字用 macOS 自带的文字识别来读，不用另外装东西。规矩：
  - 只点认得的按钮。需要分享时只发给微信的“文件传输助手”，点“发送”之前再核对一次收件人；
  - 不看广告，不买东西。只剩这些办法，或者画面看不懂，就停手请用户自己来，弄好了会自动接着玩；
  - 用户自己来的时候，记下在游戏的弹窗里点了哪个按钮，下次遇到一样的就会了。
"""

from __future__ import annotations

import json
import re
import threading
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

NAMES = "移出", "撤回", "洗牌"  # 三个按钮，从左到右
FILE = "文件传输助手"  # 只分享给它
SHARE = re.compile("^(?!.*(朋友圈|次数|用完|用光|上限|明[天日]|失败|成功|已|战绩|海报|图片|截图|收藏)).*(分享|转发|(邀请|求助|呼叫)(微信)?好友)")
FINE = re.compile("(立即|免费|确认|确定|马上|直接)?(使用|领取|收下|复活)|免费(获取|获得)|(我)?知道了|好的|继续(游戏)?|开心收下")  # 点了没有坏处的
NEVER = re.compile("广告|视频|购买|充值|支付|付费|开通|会员|订阅|¥|￥|授权|允许|同意|登录|放弃|退出|重新(?!分享)|重玩|离开|下载|安装|截图")  # “转发截图”是微信自己弹的，和道具没关系
AD = re.compile("广告|视频|秒后")
PAY = re.compile("购买|充值|支付|付费|花费|消耗|解锁|开通|会员|订阅|¥|￥|[0-9一二两三五六十百]元|钻石|金币|元宝|点券|余额|兑换|礼包|特惠|抢购")  # 页面上有这些字，“确定”“使用”就可能是花钱
NOPE = "不(用|了|需要)(了|谢谢)?|(以后|下次|稍后)(再说|吧)|残忍拒绝|暂时不(要|用|需要)了?|(点击|点)?(空白|任意)(处|位置|区域|地方)(即可)?关闭|[×✕✖╳⨯xXχ乂]"
SHUT = re.compile("关闭|取消|返回|放弃|" + NOPE)  # 不要这个道具了，关掉弹窗
OTHER = re.compile("重启|更新|升级|新版本|协议|隐私|条款|同意|授权|登录|认证|实名|身份|手机号|跳转|即将打开|关注|公众号")  # 问的不是道具的事：“好的”“领取”“使用”都不能点
CROWD = re.compile("分别发送|群成员|群聊|共?[0-9]+人|[(（][0-9]+[)）]")  # 收件人是一个群，或者不止一个
PICKER = re.compile("最近聊天|最近转发|创建新的聊天|选择一个聊天|选择聊天|从通讯录选择|发送给朋友|更多联系人")


@dataclass
class Text:
    """屏幕上的一行字和它的位置（像素）。"""

    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


class Reader:
    """系统自带的文字识别。装好后第一次用要准备半分钟左右，所以一建好就在后台先读一张小图热身。"""

    _startup = threading.Lock()
    _worker = None

    def __init__(self):
        # PyObjC resolves Quartz symbols lazily. Concurrent initial reads
        # can race while resolving CGImageCreate. Warm once per process.
        cls = type(self)
        with cls._startup:
            if cls._worker is None:
                image = np.full((64,64,3),255,np.uint8)
                worker = threading.Thread(target=self._read, args=(image,), daemon=True)
                worker.start()
                cls._worker = worker
            self._warm = cls._worker

    def __call__(self, img: np.ndarray) -> list[Text]:
        self._warm.join()
        return self._read(img)

    @staticmethod
    @cache
    def _vision():
        import objc

        vision: dict = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            objc.loadBundle("Vision", vision, bundle_path="/System/Library/Frameworks/Vision.framework")
        return vision["VNRecognizeTextRequest"], vision["VNImageRequestHandler"]

    @classmethod
    def _read(cls, img: np.ndarray) -> list[Text]:
        import Quartz

        request, handler = cls._vision()
        h, w = img.shape[:2]
        data = Quartz.CGDataProviderCreateWithCFData(np.dstack([img, np.full((h, w), 255, np.uint8)]).tobytes())
        space = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
        picture = Quartz.CGImageCreate(w, h, 8, 32, 4 * w, space, Quartz.kCGImageAlphaNoneSkipLast, data, None, False, Quartz.kCGRenderingIntentDefault)
        job = request.alloc().init()
        job.setRecognitionLevel_(0)  # 0 = 准确。快速的那种不认识中文
        job.setRecognitionLanguages_(["zh-Hans", "en-US"])
        handler.alloc().initWithCGImage_options_(picture, None).performRequests_error_([job], None)
        out = []
        for line in job.results() or []:
            b, text = line.boundingBox(), str(line.topCandidates_(1)[0].string())
            out.append(Text(re.sub(r"\s", "", text), b.origin.x * w, (1 - b.origin.y - b.size.height) * h, b.size.width * w, b.size.height * h))
        return out


def lit_playfield(img):
    """实机牌面必须有明亮草地。道具说明框里的示例牌也会三消，不能只数图案。"""
    h, w = img.shape[:2]
    sample = img[int(.21*h):int(.78*h):9, int(.04*w):int(.96*w):9]
    if not sample.size:
        return False
    r, g, b = cv2.split(sample)
    green = (g > 200) & (r > 135) & (r < 231) & (b < 178) & (b > 65)
    return bool(green.mean() >= .09)


def buttons(img: np.ndarray) -> dict[str, tuple[float, float, bool]]:
    """三个道具按钮：{名字: (中心 x, 中心 y, 还能不能用)}。用过的整个变暗。找不到就返回空的。

    微信的“转发截图”会盖住“洗牌”的上半截：下边还对得齐就认，中心按露出来的那一截算。
    """
    h, w = img.shape[:2]
    top = int(0.75 * h)
    hsv = cv2.cvtColor(np.ascontiguousarray(img[top:]), cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (96, 151, 61), (111, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    big = sorted((s for s in stats[1:].tolist() if s[2] > 0.1 * w and s[3] > 0.03 * h), key=lambda s: s[0])
    if len(big) != 3 or np.ptp([s[1] + s[3] for s in big]) > 0.01 * h or np.ptp([s[2] for s in big]) > 0.03 * w or abs(big[0][1] - big[1][1]) > 0.01 * h:
        return {}
    bright = [float(np.percentile(hsv[y + ph // 16 : y + ph // 7, x + pw // 7 : x + 5 * pw // 7, 2], 75)) for x, y, pw, ph, _ in big]
    return {n: (x + pw / 2, top + y + ph / 2, v > 190) for n, (x, y, pw, ph, _), v in zip(NAMES, big, bright)}


def spell(texts: list[Text], img: np.ndarray) -> dict[str, tuple[float, float, bool]]:
    """按钮换了样子、靠颜色认不出时，靠上面的字找。返回的和 buttons 一样。"""
    out = {}
    for n in NAMES:
        found = [t for t in texts if t.y > 0.75 * len(img) and re.sub("[^\u4e00-\u9fff]", "", t.text) == n]
        if len(found) != 1:
            return {}
        t, (x, y) = found[0], found[0].center
        word = img[max(0, int(t.y)) : int(t.y + t.h) + 1, max(0, int(t.x)) : int(t.x + t.w) + 1]
        out[n] = x, y, bool(np.percentile(word.max(axis=2), 90) > 190)  # 用过的整个变暗，字也不亮了。字在按钮的下半截，点它也算点按钮
    return out if out["移出"][0] < out["撤回"][0] < out["洗牌"][0] else {}


def floor(img: np.ndarray, spots: dict) -> np.ndarray:
    """按钮之间的底色。弹窗、微信盖住游戏时，这里一定会变。spots 是 buttons 找到的按钮。"""
    (x0, y, _), (x1, _, _), (x2, _, _) = (spots[n] for n in NAMES)
    part = (x1 - x0) / 10
    return np.median(np.concatenate([img[int(y - part) : int(y + part), int(x - part) : int(x + part)].reshape(-1, 3) for x in ((x0 + x1) / 2, (x1 + x2) / 2)]), axis=0)


def bare(img: np.ndarray, spots: dict, tone: np.ndarray) -> bool:
    """牌局露在外面，上面没有盖着弹窗。tone 是没有弹窗的时候 floor 的颜色。"""
    return float(np.abs(floor(img, spots) - tone).max()) < 14


def in_wechat(texts: list[Text]) -> bool:
    """现在是微信选人或者确认发送的界面。"""
    return any(PICKER.search(t.text) or t.text.startswith("发送给") for t in texts) or (any(t.text == "发送" for t in texts) and any(t.text == "取消" for t in texts))


def choose(texts: list[Text], known: dict[str, bool], tried: list[Text] = (), top: float = 0.0) -> tuple[str, Text | None]:
    """看着屏幕上的字决定下一步。返回 (怎么办, 点哪里)；怎么办是“点”“等”“广告”“求助”之一。

    known：用户以前在弹窗里点过的按钮 → 点了会不会放广告。tried：在这个画面上点过、但没有反应的。
    top：比它更靠上的字不管，那里可能是一条消息通知。
    """
    fresh = lambda t: not any(t.text == o.text and abs(t.y - o.y) < o.h for o in tried)
    if in_wechat(texts):
        send = max((t for t in texts if t.text == "发送"), key=lambda t: t.y, default=None)
        head = next((t for t in texts if re.match("发送给(?!朋友)", t.text)), None)
        if send and head:  # 最后一关：“发送给”后面第一行字必须就是文件传输助手
            if (sum(t.text == "发送" for t in texts) != 1 or
                    sum(t.text.startswith("发送给") for t in texts) != 1 or
                    not any(t.text == "取消" and abs(t.y - send.y) < send.h for t in texts)):
                return "求助", None
            left = min([head.x, *(t.x for t in texts if t.text == "取消" and abs(t.y - send.y) < send.h)]) - head.h  # 确认框的左边
            inside = [t for t in texts if t is not head and left < t.x < send.x + send.w and head.y - head.h / 2 < t.y < send.y]
            first = min((t for t in inside if len(re.sub(r"\W", "", t.text)) > 1), key=lambda t: (t.y, t.x), default=None)  # 只有一个字的多半是头像、箭头
            name = re.sub("^发送给[:：]?", "", head.text) or (first.text if first else "")
            row = first if first and first.text == name else head  # 名字那一行。旁边还有别的名字，就不止发给它一个
            near = [t for t in inside if t.y < row.y + 2.2 * row.h and not re.match(r"[\[［【]", t.text)]  # 再往下是小程序的卡片，标题里也会有“N 人通关”
            # 另一个名字可能换行，或只有一个字。只放过同一行、名字左边的单字头像及纯符号。
            extra = [t for t in near if t is not row and re.search(r"\w", t.text)
                     and not (len(t.text) == 1 and t.x < row.x and abs(t.y - row.y) < row.h / 2)]
            crowd = bool(extra) or any(CROWD.search(t.text) for t in (head, *near))
            return ("点", send) if name == FILE and not crowd and fresh(send) else ("求助", None)
        recent = next((t for t in texts if "最近聊天" in t.text), None)
        here = [t for t in texts if t.text == FILE]
        rows = [t for t in here if recent and t.y > recent.y] or here  # 上面“最近转发”里可能也有一个
        if send:
            return "等", None  # 弹窗还没画完
        return ("点", rows[0]) if len(rows) == 1 and fresh(rows[0]) else ("求助", None)
    texts = [t for t in texts if t.y >= top]
    label = [t for t in texts if len(t.text) <= 10 and not NEVER.search(t.text) and fresh(t)]
    big = lambda found: max(found, key=lambda t: (round(t.h / 6), t.y))  # 按钮上的字比说明文字大，也更靠下
    if any(PAY.search(t.text) for t in texts):
        return "求助", None
    if any(OTHER.search(t.text.replace("更新次数", "")) for t in texts):
        return "求助", None
    if found := [t for t in label if SHARE.search(t.text)]:  # 分享和视频是并列选项时，只考虑分享
        return "点", big(found)
    if any(OTHER.search(t.text) for t in texts):
        return "求助", None
    if any(known.get(t.text) for t in texts) or any(AD.search(t.text) for t in texts):
        return "广告", None
    risky = any(re.search("放弃|退出|重新|重玩|离开", t.text) for t in texts)  # “确定要放弃吗”下面的“确定”不能点
    # 复活常和“重新挑战”并列。此时仍允许明确的领取动作，不能照搬别处学过的“确定”。
    def allowed(t: Text) -> bool:
        return not risky or bool(re.fullmatch("(立即|免费|马上|直接|开心|确认|确定)?(使用|领取|收下|复活|收入囊中|领走)", t.text))

    if found := [t for t in label if known.get(t.text) is False and t.text not in ("发送", FILE) and allowed(t)]:
        return "点", big(found)
    if found := [t for t in label if FINE.fullmatch(t.text) and allowed(t)]:
        return "点", big(found)
    if back := [t for t in label if re.match("返回.*(羊了个羊|小程序|小游戏|游戏)", t.text)]:
        return "点", back[0]
    return "求助", None


def blur(img: np.ndarray, texts: list[Text]) -> np.ndarray:
    """微信的界面上有别人的名字：存下来之前整张糊掉，只留认得的那几个词。"""
    h, w = img.shape[:2]
    out = cv2.resize(cv2.resize(img, (12, 24), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
    for t in texts:
        if t.text in (FILE, "发送", "取消", "发送给", "发送给：", "发送给:") or PICKER.fullmatch(t.text):
            box = np.s_[max(0, int(t.y)) : int(t.y + t.h) + 1, max(0, int(t.x)) : int(t.x + t.w) + 1]
            out[box] = img[box]
    return out


class Helper:
    """走不下去时由 Player 调用：自己把道具用上；做不到就请用户来，并等到用完。"""

    STAY = 4.0  # 在微信里至少待几秒再发送：游戏靠离开的时间判断有没有真的分享
    WAIT = 180.0  # 请用户来以后等多久。没等到就换别的道具，或者重新开始这一局
    LONG = 900.0  # 弹窗关不掉的时候，等这么久

    def __init__(self, phone, read=None, say=print, log: Path | None = None, home: Path | None = None):
        self.phone, self.read, self.say, self.log = phone, read or Reader(), say, log
        self.file = home / "items.json" if home else None
        self.known: dict[str, bool] = {}
        if self.file and self.file.exists():
            try:
                self.known = {str(k): bool(v) for k, v in json.loads(self.file.read_text()).items()}
            except (ValueError, AttributeError):  # 坏了就当没有
                pass
        self.shots = 0
        self.alone = False  # 请过用户，没有等到：人不在，后面就不多等了

    # ---------------------------------------------------------------- 看

    def keep(self, img: np.ndarray, texts: list[Text], what: str) -> None:
        """每一步存一张截图，出问题时可以回看。"""
        if self.log:
            self.log.mkdir(parents=True, exist_ok=True)
            self.shots += 1
            # 文字漏认时也可能在选人或确认框。不能因为没认出页面就保存清晰联系人。
            shot = blur(img, texts) if in_wechat(texts) or what in ("看不懂", "你点了", FILE, "发送") else img
            cv2.imwrite(str(self.log / f"道具{self.shots:02d}-{what}.jpg"), shot[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])

    def clear(self, img: np.ndarray) -> bool:
        """牌局露在外面，上面没有盖着弹窗。"""
        return img.shape == self.shape and bare(img, self.spots, self.tone)

    @staticmethod
    def middle(img: np.ndarray) -> np.ndarray:
        """去掉最上面的时间和最下面的按钮，那里没人碰也会一直在动。"""
        return img[int(0.06 * len(img)) : int(0.85 * len(img))]

    def steady(self, limit: float = 1.5) -> np.ndarray:
        """等画面停下来。弹窗里可能有东西一直在动，所以不能一直等。"""
        last, begin = self.phone.capture(), self.phone.clock()
        while self.phone.clock() - begin < limit:
            self.phone.sleep(0.15)
            img = self.phone.capture()
            if self.player.still(self.middle(last), self.middle(img)):
                return img
            last = img
        return last

    def dark(self, img: np.ndarray, name: str) -> bool:
        """这个道具的按钮原来亮着，现在暗了：用掉了。洗牌的时候露在外面的牌要是很少，光看牌可能看不出变化。"""
        after = buttons(img) if name in self.spots and self.spots[name][2] else {}
        return bool(after) and not after[name][2]

    def used(self, img: np.ndarray, name: str) -> bool:
        """回到了牌局，道具已经生效：它的按钮变暗了，或者牌变了。除了洗牌，槽里的牌都会变少；复活之前自己点满的那一下不算。"""
        if not self.clear(img):
            return False
        self.player.film(img, self.phone.clock())
        if self.dark(img, name):
            return True
        now = self.player.eye.look(img, learn=False)
        fewer = len(now.bar) <= 4 if name == "复活" else len(now.bar) < len(self.player.world.bar)  # 复活是从满的 7 张里移走 3 张
        return bool(now.faces or now.loose) and self.player.changed(now) and (fewer or name == "洗牌")

    # ---------------------------------------------------------------- 做

    def __call__(self, player, advice: str) -> str | bool | None:
        """把 advice 这个道具用上。返回用上的是哪个；空的 = 用户自己弄的，不知道用了什么；False = 拿不到，换一个；None = 没有办法了。"""
        self.player = player
        img, begin = self.steady(), self.phone.clock()
        while not (spots := buttons(img)) and self.phone.clock() - begin < 8:  # 微信的“转发截图”可能正盖着按钮，过几秒会自己消失
            self.phone.sleep(0.5)
            img = self.phone.capture()
        self.spots = spots or spell(self.read(img), img)
        if not self.spots:
            return self.ask(advice or "道具", "没找到道具按钮")
        if not advice:
            self.say("  没有用得上的道具了，这一局走不下去了。")
            return None
        self.shape, self.tone = img.shape, floor(img, self.spots)
        x, y, ready = self.spots[advice]
        name = advice if ready and advice not in player.denied else "复活" if advice == "移出" else ""
        if not name:
            return self.ask("道具", f"“{advice}”已经用过了")
        self.say(f"  走不下去了，自动用“{name}”。")
        if name == "复活":  # 要先点满输掉，才会出现复活
            player.overfill()
        else:
            self.phone.click(x, y)
        why = self.follow(name)
        if not why:
            return name
        if (done := self.ask(name, why)) is not None or name == "复活":  # 已经点满输掉了，复活不了就只能重来
            return done
        if not self.close():  # 多半只有一个 × 图标，文字识别读不出来。弹窗盖着什么也做不了，不如多等等用户，别把这一局当成输了
            done = self.ask(name, "这个弹窗我关不掉", shut=True)
            if done is not None or not self.clear(self.steady()):
                return done
        self.say(f"  “{name}”拿不到，先不用它。")
        player.deny(name)
        return False

    def revive(self, player) -> bool:
        """没料到槽满了，“复活”的弹窗已经摆在面前：能复活就复活，这一局还有救。"""
        self.player, img = player, player.canvas
        if player.revived or "复活" in player.denied or player.moves < 1 or img is None or not (spots := buttons(img)):
            return False
        self.spots, self.shape, self.tone = spots, img.shape, floor(img, spots)
        self.say("  槽满了，试试复活。")
        return not self.follow("复活")

    def close(self) -> bool:
        """关掉弹窗，回到牌局。"""
        last, tapped = None, 0.0  # 上次点的时候画面是什么样，是什么时候点的
        for _ in range(4):
            img = self.steady()
            while last is not None and self.phone.clock() - tapped < 3 and self.player.still(self.middle(last), self.middle(img)):  # 一点没变，也许只是镜像卡住了：再点就点到弹窗底下的牌了
                self.phone.sleep(0.3)
                img = self.phone.capture()
            if self.clear(img):
                return True
            texts = self.read(img)
            found = [t for t in texts if SHUT.fullmatch(t.text) and t.y > 0.06 * len(img)]
            if not found or in_wechat(texts):
                return False
            last, tapped = img, self.phone.clock()
            self.phone.click(*found[0].center)
            self.phone.sleep(0.8)
        return self.clear(self.steady())

    def follow(self, name: str) -> str:
        """照着弹窗一步步点，直到道具生效。返回空的 = 成了，否则是停手的原因。"""
        begin, left, clicks, again, tried, last = self.phone.clock(), None, 0, 0, [], None
        lost = begin  # 从什么时候起不知道该做什么
        while (now := self.phone.clock()) - begin < 60 and clicks < 12:
            img = self.steady()
            if self.used(img, name):
                return ""
            if last is None or not self.player.still(self.middle(last), self.middle(img)):
                tried, last = [], img
            if self.clear(img):  # 回到了牌局，但道具还没生效：可能是送了一个，要再点一次按钮才用
                if now - lost > 2.5 and name != "复活":
                    if again == 2:
                        return "点了按钮没有反应"
                    again, clicks, lost = again + 1, clicks + 1, now
                    self.phone.click(*self.spots[name][:2])
                self.phone.sleep(0.3)
                continue
            texts = self.read(img)
            what, spot = choose(texts, self.known, tried, 0.14 * len(img))
            if what == "广告":
                self.keep(img, texts, "广告")
                return "只能看广告"
            if what != "点":  # 可能还没画完，多看两眼
                if self.phone.clock() - lost > 4:
                    self.keep(img, texts, "看不懂")
                    return f"微信里没找到“{FILE}”，或者认不准是不是它" if in_wechat(texts) else "这个画面我不认识"
                self.phone.sleep(0.3)
                continue
            if SHARE.search(spot.text):  # 每次都重新算：上一次可能没点开
                left = self.phone.clock()
            if spot.text == "发送" and left is not None:
                stay, left = self.STAY - (self.phone.clock() - left), None
                if stay > 0:  # 等够了再重新看一遍、核对收件人，马上点
                    self.phone.sleep(stay)
                    lost = self.phone.clock()
                    continue
            self.keep(img, texts, spot.text if spot.text in (FILE, "发送") else f"点{len(tried) + 1}")
            self.say(f"    点“{spot.text}”。")
            self.phone.click(*spot.center)
            tried.append(spot)
            clicks, lost = clicks + 1, self.phone.clock()
            self.phone.sleep(0.4)
        return "试了一分钟还没用上"

    # ---------------------------------------------------------------- 请用户来

    def ask(self, name: str, why: str, shut: bool = False) -> str | None:
        """请用户自己用道具，一直看着画面，用完了自动接着玩。顺便记下用户点了哪个按钮。等不到就返回 None。

        shut：是有个弹窗关不掉。多等一会儿；用户只是把它关掉了，也返回 None。
        """
        player, phone = self.player, self.phone
        wait = self.LONG if shut else 10.0 if self.alone else self.WAIT
        self.say(f"\a  {why}，请你在镜像窗口里{'把它关掉，或者' if shut else ''}自己用一次“{name}”。{'弄' if shut else '用'}完等几秒，我会自动接着玩；{wait:.0f} 秒没有动静，我就想别的办法。")
        phone.rest()
        begin = quiet = seen_at = active = phone.clock()  # active：上次看到有人动鼠标是什么时候
        img, held, where, seen, ad, last = phone.capture(), False, None, [], False, None
        watch = bool(getattr(self, "spots", None))
        while (now := phone.clock()) - begin < 900:
            if now - active >= wait:  # 没有人来，自己接着玩
                if self.back():
                    break
                active = phone.clock()
                continue
            down, at = phone.finger()
            if down and not held and watch and not self.clear(img):  # 刚按下去：按之前的画面上，这里写着什么
                texts = self.read(img)
                ad = ad or any(AD.search(t.text) for t in texts)
                if not in_wechat(texts):
                    seen += [t.text for t in texts if abs(at[0] - t.center[0]) < 0.75 * t.w + t.h and abs(at[1] - t.center[1]) < 1.6 * t.h]
                self.keep(img, texts, "你点了")
            if down or at != where:
                quiet = active = now
            held, where = down, at
            if not down and now - seen_at > 0.2:
                seen_at, img = now, phone.capture()
                player.film(img, now)
                board = player.eye.look(img, learn=False) if not watch or self.clear(img) else None
                if board is None or last is None or not player.same(board, last):
                    quiet = now
                last = board
                # 停下来一会儿了，而且牌局变了，或者哪个按钮暗了
                if now - quiet > 2.5 and (board.faces or board.loose) and (player.changed(board) or (watch and any(self.dark(img, n) for n in self.spots))):
                    self.learn(seen, ad)
                    if self.back():
                        self.alone = False
                        return ""
                    quiet = phone.clock()
                elif shut and watch and now - quiet > 2.5:  # 弹窗没了，什么也没变
                    if self.back():
                        self.alone = False
                        return None
                    quiet = phone.clock()
            phone.sleep(0.03)
        else:
            self.back()
        self.alone = True
        return None

    def back(self) -> bool:
        """把镜像切回前面，接着玩。切不过来（锁着屏、开着全屏的 App）就返回 False，过一会儿再试。"""
        try:
            self.phone.resume()
        except SystemExit:
            return False
        return True

    def learn(self, seen: list[str], ad: bool) -> None:
        """这些按钮点下去道具就有了：下次自己点。放过广告的也记下来，下次直接请用户来。"""
        new = {t: ad for t in seen if len(t) <= 10 and re.search("[\u4e00-\u9fff]", t) and not NEVER.search(t) and not SHARE.search(t)}
        self.known |= new
        if new and self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(self.known, ensure_ascii=False))
