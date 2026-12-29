"""盲打的自动救场。普通搜索始终没有道具，使用前另行核实。"""
from __future__ import annotations

from dataclasses import replace
import re

import cv2
import numpy as np

import solver
from items import (AD, FILE, NAMES, OTHER, PAY, PICKER, SHARE, Helper, buttons,
                   choose, floor, in_wechat, lit_playfield)
from player import ExpiredClick, Lost, Stop, among, names
from vision import Frame
from world import overlap

CLOSE = re.compile(r"关闭|取消|暂时不用|暂不使用|不用了|不[，,]?谢谢|下次再说|[×✕✖╳⨯xX]")
GAME = re.compile(r"羊了个羊|羊了個羊")
CARD = re.compile(r"(?:\[小程序\]|［小程序］|【小程序】)羊了[个個]羊")
RISK = re.compile(r"朋友圈|群发|发送到群|发给群|发到群|截图|保存图片|推广|开启通知|手机号码|下载|安装")
RECEIVE = re.compile(r"(立即|直接|免费|马上|确认|确定|开心)?(领取|获得|使用|收下|获取|复活)|继续游戏|我知道了|返回游戏")


def definite(bar, visible):
    return (len(bar) == 6 and all(k >= 0 and bar.count(k) <= 2 for k in bar)
            and bool(visible) and all(k >= 0 and bar.count(k) < 2 for k in visible))


def revive_face(player):
    """第七张必须来自主牌面。暂存牌在复活后会被新移出的三张盖住。"""
    faces = player.frame.faces
    bar = player.world.bar
    if not definite(bar, names(faces) + names(player.frame.loose)):
        return None
    pick = player.last_straw
    if pick is None or not pick.sure:
        return None
    if any(pick is f for f in faces):
        return pick
    if not any(pick is f for f in player.frame.loose):
        return None

    # 求解器可建议点回暂存牌。复活叠牌时不点暂存区，改为比较
    # 第七张入槽、前三张移出之后，还能在眼前凑成几组。
    def support(f):
        changed = solver.push(bar, f.kind)
        visible = changed[:3] + [o.kind for o in faces if o is not f]
        kept = changed[3:]
        paired = {k for k in kept if kept.count(k) == 2}
        return (len(paired & set(visible)), len(paired), len(set(kept) & set(visible)), f.fit)

    return max((f for f in faces if f.sure), key=support, default=None)


def icon_offer(texts, img, name):
    """识别实际的「三圆点相连 + 获得(1/1)」。次数或文字本身绝不能授权点击。"""
    if name not in NAMES or in_wechat(texts) or not any(t.text == name+"道具" for t in texts):
        return texts
    def quota(t):
        return re.fullmatch(r"[＜<く〈•]?(?:获得|获取)[(（][1-9]/[1-9][)）]", t.text)
    hits = [t for t in texts if quota(t)]
    if len(hits) != 1:
        return texts
    hit = hits[0]
    h, w = img.shape[:2]
    x,y = hit.center
    if not (.43*w < x < .64*w and .41*h < y < .75*h):
        return texts
    # 用几何图形匹配图标，不依赖特定手机分辨率，也不保存原始弹窗。
    region = cv2.cvtColor(img[max(0,round(y-.055*w)):round(y+.055*w),round(.30*w):round(.46*w)],cv2.COLOR_RGB2GRAY)
    mask = cv2.resize((region<115).astype(np.uint8),(124,85),interpolation=cv2.INTER_NEAREST)
    icon = np.zeros((53,53),np.uint8)
    for dy in (12,40):
        cv2.line(icon,(16,27),(39,dy),1,8)
        cv2.circle(icon,(39,dy),7,1,-1)
    cv2.circle(icon,(16,27),10,1,-1)
    if cv2.matchTemplate(mask, icon, cv2.TM_CCOEFF_NORMED).max() < .79:
        return texts
    return [replace(t, text="分享获取") if t is hit else t for t in texts]


def search_box(texts, height):
    """只有在微信的单选页且列表中没有目标时才允许点搜索。"""
    if (not any(t.text in ("选择聊天","选择一个聊天") and t.y < .21*height for t in texts)
            or not any(t.text in ("最近转发","最近聊天") or (t.text=="关闭" and t.y<.17*height) for t in texts)
            or any(t.text in (FILE,"发送") or t.text.startswith("发送给") for t in texts)):
        return None
    hits = [t for t in texts if "搜索" in t.text and len(t.text)<=3 and .095*height<t.y<.22*height]
    return hits[0] if len(hits)==1 else None


def search_active(texts, w, h):
    fields = [t for t in texts if .07*h < t.y < .23*h and "搜索" in t.text
              and len(t.text) <= 3 and t.x < .37*w]
    header = (any(t.text in ("选择聊天","选择一个聊天") and t.y<.2*h for t in texts)
              and any(t.text in ("最近聊天","最近转发") or (t.text=="关闭" and t.y<.17*h)
                      for t in texts))
    return (len(fields)==1 and (header or any(t.text=="取消" and t.x>.72*w and t.y<.24*h for t in texts))
            and not any(t.text in ("发送",FILE) or t.text.startswith("发送给") for t in texts))


def ime_target(texts, w, h):
    if not any(t.text in ("选择聊天","选择一个聊天") and t.y<.20*h for t in texts):
        return None
    if any(t.text=="发送" or t.text.startswith("发送给") for t in texts):
        return None
    query = [t for t in texts if .10*h<t.y<.23*h and t.x<.22*w and
             re.fullmatch("wen[ij]ianchuanshuzhushou",re.sub("[^a-z]","",t.text.lower()))]
    if len(query)!=1:
        return None
    words = [t for t in texts if t.text in ("1"+FILE,FILE) and t.x<.25*w
             and .75*query[0].h<t.y-query[0].y<3*query[0].h]
    return words[0] if len(words)==1 else None


def exact_result(texts, w, h):
    """不选搜索框内的关键词，也不选群、聊天记录或模糊命中。"""
    query = [t for t in texts if .07*h < t.y < .23*h and
             t.text in (FILE, "Q"+FILE, "🔍"+FILE) and t.center[0]<.7*w]
    if len(query)!=1 or not any(t.text in ("选择聊天","选择一个聊天") and t.y<.2*h
                                or t.text=="取消" and t.x>.72*w and t.y<.24*h for t in texts):
        return None
    if any(t.text=="发送" or t.text.startswith("发送给") for t in texts):
        return None
    results = [t for t in texts if t.text==FILE and t.y>query[0].y+1.6*query[0].h]
    if len(results)!=1 or any(t.text in ("群聊","聊天记录","群成员","搜索聊天记录","更多联系人")
                              and query[0].y<t.y<results[0].y for t in texts):
        return None
    return results[0]


def planet_card(texts, img, read):
    """只支持已核对的微信大卡片布局。游戏图标和标题分开读，收件人另行核验。"""
    if img is None or read is None:
        return False
    h, w = img.shape[:2]
    scale = w / 762
    if abs(h - 1672 * scale) > 12 * scale:
        return False

    def at(pattern, x, y):
        return sum(bool(re.fullmatch(pattern, "".join(t.text.split())))
                   and abs(t.center[0] / scale - x) < 32 and abs(t.center[1] / scale - y) < 16
                   for t in texts) == 1

    if not (at("发送给",103,713) and at(FILE,267,804) and at("发消息",125,1299)
            and at("取消",252,1429) and at("发送",506,1429)
            and at(r".{0,2}羊了个羊[：:]星球",305,892) and at(r".?小程序",271,1215)):
        return False
    # 排除额外收件人、留言及其它卡片。搜索结果位于确认框上方，不计入。
    sheet = [t for t in texts if 658 < t.center[1] / scale < 1470]
    if any(t.text != FILE and re.search(r"\w", t.text) for t in sheet
           if 742 < t.center[1] / scale < 858):
        return False
    if any(t.text != "发消息" for t in sheet if 1262 < t.center[1] / scale < 1334
           and t.center[0] / scale < 540):
        return False
    if sum("小程序" in t.text or bool(GAME.search(t.text)) for t in sheet) != 2:
        return False
    title = img[round(867*scale):round(910*scale), round(263*scale):round(389*scale)]
    words = read(cv2.resize(title, None, fx=3, fy=3))
    return len(words) == 1 and "".join(words[0].text.split()) in ("羊了个羊：星球","羊了个羊:星球")


def permitted(texts, height, *, share=False, stage="game", name="", img=None, read=None):
    """只从道具页进入选人页。一次领取只准点一次发送，必须是本游戏卡片。"""
    if in_wechat(texts) or any(t.text in (FILE, "发送") for t in texts):
        if not share or stage not in ("picker", "confirm"):
            return None
        act, hit = choose(texts, {})
        if act != "点" or not hit:
            return None
        if stage == "picker" and hit.text == FILE and any(PICKER.search(t.text) for t in texts):
            if any(t.text.startswith("发送给") or t.text == "发送" for t in texts):
                return None
            return hit
        if stage != "confirm" or hit.text != "发送":
            return None
        heads = [t for t in texts if t.text.startswith("发送给")]
        if len(heads) != 1:
            return None
        head = heads[0]
        # 确认卡片必须在单一收件人与发送按钮之间。不采信背景聊天中的游戏名。
        box = [t for t in texts if head.x-head.h <= t.center[0] <= hit.x+hit.w+head.h
               and head.y <= t.center[1] < hit.y]
        cards = ["".join(t.text.split()) for t in box if "小程序" in t.text or GAME.search(t.text)]
        if len(cards) == 1 and CARD.fullmatch(cards[0]):
            # 小卡片确认框也要检查整行和换行收件人，不能只看标题后的第一个名字。
            card = next(t for t in box if CARD.fullmatch(t.text))
            inline = re.sub("^发送给[:：]?", "", head.text) == FILE
            sheet = [t for t in texts if t is not head and t is not card
                     and head.y <= t.center[1] < hit.y and re.search(r"\w", t.text)]
            before = [t.text for t in sheet if t.center[1] <= card.center[1]]
            if before != ([] if inline else [FILE]):
                return None
            if any(t.text not in ("给朋友留言", "发消息") for t in sheet if t.center[1] > card.center[1]):
                return None
        elif not planet_card(texts, img, read):
            return None
        if any(re.search("图片|截图|视频|群聊|合并转发|分别发送|文件夹", t.text) for t in box):
            return None
        return hit
    if stage not in ("game", "sent"):
        return None
    region = [t for t in texts if .14*height < t.center[1] < .87*height]
    if any(PAY.search(t.text) or OTHER.search(t.text.replace("更新次数", "")) for t in texts):
        return None
    titles = {n for n in NAMES if any(t.text == n+"道具" for t in region)}
    if titles and titles != {name}:
        return None
    if not any(name in t.text or "道具" in t.text or "槽位已满" in t.text or GAME.search(t.text) for t in region):
        return None
    act, hit = choose(region, {})
    if act != "点" or not hit or RISK.search(hit.text):
        return None
    if SHARE.search(hit.text):
        return hit if share and stage == "game" and not AD.search(hit.text) else None
    if name=="复活" and stage=="game" and hit.text not in ("免费复活","免费领取","免费使用"):
        return None
    return hit if RECEIVE.fullmatch(hit.text) and not any(AD.search(t.text) for t in region) else None


class Moving(Stop):
    """点击前校验未通过，尚未发出任何动作。"""


class BoardChanging(Stop):
    """只表示预期的旧棋盘尚未完整恢复，不吞掉用户停止、权限或窗口异常。"""


class AutoRescue(Helper):
    """不等待接管。复活另行显式开启，每局最多触发一次。"""

    def __init__(self, phone, read, say=print, *, share=False, allow_revive=False, allow_ad=False):
        super().__init__(phone, read, say)
        self.share = share
        self.allow_revive = allow_revive
        self.allow_ad = allow_ad
        self.ad_started = False
        self.final_attempt = False
        self.revive_bar = None
        self.revive_out = []
        self.tried = set()
        self.sent_items = set()
        self.reason = ""
        self.just_undone = self.early_move = False

    early_event = "after_undo"
    early_text = "撤回后五种单张仍无法凑三，保留两格洗牌。"

    def early_shuffle(self, player, sit):
        from lifeline import after_undo
        if "洗牌" in self.tried or not after_undo(sit, player.used):
            return False
        panel=buttons(player.canvas)
        return bool(panel and panel["洗牌"][2])

    def event(self, action, **data):
        if self.player.trace:
            self.player.trace.event("rescue", action=action, **data)

    def evaluate(self, player, sit, img):
        self.player = player
        self.just_undone = self.early_move = False
        self.final_attempt = False
        if (sit is not None and player.settled and not player.clearing and not player.pending
                and sit.bar == player.world.bar and self.early_shuffle(player,sit)):
            self.just_undone = True
            self.event(self.early_event, bar=sit.bar, held=sit.held)
            return solver.Answer([],shuffle=0.)
        if (sit is None or player.pending or player.clearing or not player.settled
                or sit.bar != player.world.bar or any((sit.moves, sit.shuffles, sit.undos))
                or not definite(sit.bar, names(player.frame.faces) + names(player.frame.loose))):
            raise Stop("尚不能确认无路可走，未使用道具。")
        spots = buttons(img)
        if not spots or not self.safe_panel(img, spots):
            # 浮条滑过道具栏时，不能把暂时缺失的按钮当成已用完。
            _, spots = self.ready_board()
        usable = {n for n in NAMES if spots[n][2]} - self.tried - set(player.used) - player.denied
        if sit.last < 0 or player.world.undone() is None:
            usable.discard("撤回")
        if (not usable and self.allow_revive and not player.revived and "复活" not in self.tried
                and "复活" not in player.used):
            self.final_attempt = True
            usable.add("复活")
        if not usable:
            raise Lost(self.reason or "槽位已无解，可用道具已耗尽。")
        trial = replace(sit, moves=int(bool({"移出","复活"}&usable)), shuffles=int("洗牌" in usable), undos=int("撤回" in usable))
        # 单独的询问不计入常规零道具的决策编号，也不改变正常推演缓存。
        answer = self.score_items(player, sit, trial, usable)
        if answer.options:
            raise Stop("道具复核发现可行走法，未使用道具。")
        self.event("evaluate", available=sorted(usable), bar=sit.bar, move=answer.move_out, undo=answer.undo,
                   shuffle=answer.shuffle, step_seed=player.steps+1)
        return answer

    def score_items(self, player, sit, trial, usable):
        return solver.decide(trial, min(.06, max(.025, player.seconds)), player.rollouts, player.threads,
                             seed=player.steps+1, session=getattr(player.trace, "session", player.session))

    def check_board(self, img):
        p = self.player
        f = p.eye.look(img, learn=False)
        lit = lambda a: sorted((*p.eye.cell(o), o.kind) for o in a)
        if (not all(o.sure and o.kind >= 0 for o in (*f.bar, *f.faces, *f.loose))
                or names(f.bar) != p.world.bar or lit(f.faces) != lit(p.frame.faces)
                or lit(f.loose) != lit(p.frame.loose)
                or not (self.just_undone or (self.early_move and len(f.bar) == len(set(names(f.bar))) == 5)
                        or definite(names(f.bar), names(f.faces)+names(f.loose)))):
            raise BoardChanging("救场前牌面发生变化，未点击。")
        return f

    def tap(self, img, x, y, *, animated=False, check=None):
        # OCR 或系统通知期间画面可能已经切换，不沿用旧坐标。
        fresh = self.phone.capture()
        # 道具示意动画只在卡片中间播放，复核标题、操作区及按钮本身。
        same = (self.player.still(fresh,img,np.s_[int(.25*len(img)):int(.338*len(img)),:],part=.004)
                and self.player.still(fresh,img,np.s_[int(.50*len(img)):int(.77*len(img)),:],part=.004)
                if animated else self.player.still(self.middle(fresh), self.middle(img)))
        if animated and check is not None and fresh.shape == img.shape:
            from reward import unpaid
            if check is unpaid:
                # 复活示意动画会进入通用标题区域。单独核对静态标题和整个操作区，
                # 下方仍对最新帧核验未选付费框和实际点击处。
                h,w = img.shape[:2]
                unit = w / 774.
                def panel(lo,hi):
                    return np.s_[round(h/2+lo*unit):round(h/2+hi*unit),round(.23*w):round(.77*w)]
                same = (self.player.still(fresh,img,panel(-402,-346))
                        and self.player.still(fresh,img,panel(-51,362)))
        if (fresh.shape != img.shape or not same or (check and not check(fresh))
                or not self.player.still(fresh, img, np.s_[max(0, int(y)-35):int(y)+35, max(0, int(x)-72):int(x)+72])):
            raise Moving("道具界面正在变化，未重复点击。")
        if hasattr(self.phone, "guarded_click"):
            try:
                self.phone.guarded_click(x, y)
            except ExpiredClick as exc:
                raise Moving("尚未发出点击，重新识别画面。") from exc
        else:
            self.phone.click(x, y)

    @staticmethod
    def obscured(panel, height):
        # “转发截图”盖住洗牌上半截时，连通区域中心明显下移，不能用它判断明暗。
        return bool(panel) and abs(panel["洗牌"][1] - panel["撤回"][1]) > .006 * height

    @classmethod
    def safe_panel(cls, img, panel):
        if not panel:
            return False
        if not cls.obscured(panel, len(img)):
            return True
        # 连续取帧可能使“转发截图”一直不消失。仅允许实机上已确认的白色浮条，
        # 下半按钮必须仍然有足够的蓝色边缘，点击中心在浮条下方至少 20 像素。
        h, w = img.shape[:2]
        x, y, _ = panel["洗牌"]
        if not (.009*h < y-panel["撤回"][1] < .016*h and .77*w < x < .82*w):
            return False
        def region(x1, x2, y1, y2):
            return img[round(y+y1*w):round(y+y2*w), round(x+x1*w):round(x+x2*w)]
        cap = region(-.14, .09, -.104, -.05)
        # 白条含黑色文字，JPEG 和字体会改变白色像素比例。额外检查实际落点上方
        # 的蓝色横带，浮条仍在滑动或盖住落点时，不能仅凭两侧露蓝就点击。
        gap = region(-.066, .066, -.034, -.022)
        if (not cap.size or (cap.min(axis=2) > 235).mean() < .55
                or not gap.size or (gap.min(axis=2) > 225).mean() > .15):
            return False
        for l, r in ((-.082, -.058), (.058, .082)):
            edge = region(l, r, -.024, .018)
            if not edge.size:
                return False
            red, green, blue = cv2.split(edge.astype(np.int16))
            if ((blue > green+15) & (green > red+18)).mean() < .80:
                return False
        return True

    def clear(self, img):
        if not getattr(self.player, "require_board", False):
            return super().clear(img)
        # 浮条让道具栏底色整体变暗。核验未受遮挡的左侧草地、主牌面及三按钮。
        if img.shape != self.shape or not lit_playfield(img):
            return False
        panel = buttons(img)
        # 这里只确认可以读盘。右侧浮条是否挡住落点，由 tap_item 另行复核。
        if not panel:
            return False
        x, y, _ = panel["移出"]
        x = int((x + panel["撤回"][0])/2)
        y = int(y)
        r, g, b = np.median(img[y-8:y+8, x-8:x+8], axis=(0, 1))
        return bool(g > 200 and g > r+33 and r > b+25 and b > 65)

    @classmethod
    def target_visible(cls, img, panel, name):
        return bool(panel) and (name in ("移出", "撤回") or cls.safe_panel(img, panel))

    def ready_board(self, name=None):
        """等到三按钮和实际落点可见才校准，避开提示进出动画。"""
        start = self.phone.clock()
        while self.phone.clock() - start < 12:
            img = self.steady()
            panel = buttons(img)
            if (self.target_visible(img, panel, name)
                    and (not getattr(self.player, "require_board", False) or lit_playfield(img))):
                try:
                    self.check_board(img)
                except BoardChanging:
                    self.phone.sleep(.22)
                    continue
                return img, panel
            self.phone.sleep(.22)
        raise Stop("道具栏未能确认，未点击。")

    def tap_item(self, img, name):
        # 微信会在右下角临时出现“转发截图”。每次重新找按钮和核对牌面。
        for _ in range(10):
            panel=buttons(img)
            if self.target_visible(img, panel, name) and self.clear(img) and panel[name][2]:
                def same_item(fresh):
                    latest = buttons(fresh)
                    if not self.target_visible(fresh, latest, name) or not latest[name][2] or not self.clear(fresh):
                        return False
                    if max(abs(x-y) for x,y in zip(panel[name][:2], latest[name][:2])) > 5:
                        return False
                    self.check_board(fresh)
                    return True
                try:
                    self.check_board(img)
                    self.tap(img, *panel[name][:2], check=same_item)
                    self.event("item_tap", item=name)
                    return
                except (Moving, BoardChanging):
                    pass
            self.phone.sleep(.32)
            img=self.steady()
        raise Stop("道具按钮持续被遮挡，已停止。")

    def __call__(self, player, advice):
        if (self.early_move and advice != "移出") or (self.just_undone and advice != "洗牌"):
            raise Stop("提前使用的道具与计划不同，未点击。")
        if self.final_attempt:
            return self.final_chance(player)
        if not advice or advice in self.tried or advice not in NAMES:
            raise Lost(self.reason or "没有可以改善这一局的道具。")
        self.player = player
        img, self.spots = self.ready_board(advice)
        if not self.spots[advice][2]:
            raise Stop("道具按钮状态发生变化，未点击。")
        self.check_board(img)
        self.shape, self.tone = img.shape, floor(img, self.spots)
        self.event("try", item=advice)
        if self.early_move:
            self.say("再拿一张会留下六种单牌，先移出三张，回盘后重新核对消除路线。")
        else:
            self.say(self.early_text if self.just_undone else f"槽位已无解，自动使用{advice}。")
        self.tap_item(img,advice)
        self.tried.add(advice)
        if self.follow(advice, stage="sent" if advice in self.sent_items else "game") == "":
            return advice
        player.deny(advice)
        self.event("unavailable", item=advice, reason=self.reason)
        return False

    def find_assistant(self, img, spot):
        if not self.share or not hasattr(self.phone, "search_file_assistant"):
            raise Stop("未找到可确认的文件传输助手，未发送。")
        h,w = img.shape[:2]
        words = self.read(img)
        if not ime_target(words,w,h):
            # 选择聊天页的搜索占位字也可能左对齐，先点入，再核对输入框。
            if search_box(words,h) or not search_active(words,w,h):
                try:
                    self.tap(img, *spot.center)
                except Moving:
                    return None  # 搜索框尚未点下，回到选人页重新定位
            self.phone.sleep(.45)
            form = self.steady()
            if not search_active(self.read(form),w,h):
                return None
            if not self.player.still(form,self.phone.capture(),np.s_[:int(.25*h),:],part=.008):
                return None
            self.event("assistant_query")
            self.phone.search_file_assistant()
        # 只输入一次。拼音候选和联系人列表异步出现，不能因候选晚到重新输入。
        start = self.phone.clock()
        while self.phone.clock() - start < 5:
            self.phone.sleep(.20)
            img = self.steady()
            words = self.read(img)
            if exact_result(words, w, h):
                return img
            if word := ime_target(words,w,h):
                try:
                    self.tap(img,*word.center)
                except Moving:
                    continue
                return self.steady()
        return img

    def shuffle_state(self, img, seen):
        """只认槽序不变、亮牌位置完整的回盘。分享提示暂时遮住牌不算洗牌。"""
        p = self.player
        if (not self.clear(img) or names(seen.bar) != p.world.bar
                or not (seen.faces or seen.loose)
                or not all(f.sure for f in (*seen.bar, *seen.faces, *seen.loose))):
            return None
        def signature(frame):
            return tuple(tuple(sorted((*p.eye.cell(f), f.kind) for f in group))
                         for group in (frame.faces, frame.loose))
        before, after = signature(p.frame), signature(seen)
        if any([x[:2] for x in a] != [x[:2] for x in b] for a, b in zip(before, after)):
            return None
        changed = any(y[2] >= 0 and y[2] != x[2]
                      for a, b in zip(before, after) for x, y in zip(a, b))
        return after, changed, self.dark(img, "洗牌")

    def follow(self, name, *, stage="game"):
        start = changed = self.phone.clock()
        sent = stage == "sent" or name in self.sent_items
        if sent:
            stage = "sent"
        left, last, retry, clicks = start, None, sent, 0
        previous = None
        while self.phone.clock()-start < 50 and clicks < 8:
            self.phone.sleep(.24)
            img = self.steady()
            elapsed = self.phone.clock()-changed
            panel = buttons(img)
            if panel and not self.clear(img):
                panel = {}
            if panel and name == "洗牌" and not self.safe_panel(img, panel):
                previous = None
                continue
            if not panel:
                previous = None
            elif name == "洗牌":
                self.player.film(img, self.phone.clock())
                seen = self.player.eye.look(img, learn=False)
                state = self.shuffle_state(img, seen)
                stable = state is not None and previous == state
                previous = state
                if not stable:
                    continue
                _, different, dark = state
                if different and dark:
                    self.event("shuffle_verified", item=name, changed=True)
                    return ""
                if dark or different:
                    # 领取过渡帧会变暗。亮牌很少时图案可能不变，仅在持续禁用后放行。
                    if dark and elapsed >= 5 and len(seen.faces) <= 2:
                        self.event("shuffle_verified", item=name, changed=False)
                        return ""
                    continue
            else:
                seen = self.player.eye.look(img, learn=False)
                expected = (self.player.world.bar[3:] if name == "移出" else
                            self.player.world.undone() if name == "撤回" else self.revive_bar)
                current = names(seen.bar)
                if (not (seen.faces or seen.loose)
                        or not all(f.sure and f.kind >= 0 for f in seen.bar)):
                    previous = None
                    continue
                if current == expected and (name == "复活" or not panel[name][2]):
                    state = ("applied", tuple(current))
                    if state == previous:
                        self.player.film(img, self.phone.clock())
                        return ""
                    previous = state
                    continue
                if name != "复活":
                    try:
                        self.check_board(img)
                    except BoardChanging:
                        if previous != "waiting":
                            self.event("return_wait", item=name, slots=len(current), lit=len(seen.faces))
                        previous = "waiting"
                        continue
                    state = ("original", tuple(current), panel[name][2])
                    stable = state == previous
                    previous = state
                    if not stable or not panel[name][2]:
                        continue
            if panel:
                if elapsed < 2.5:
                    continue
                if name=="复活":
                    raise Stop("已尝试复活一次，没有确认生效，未再点牌。")
                # 返回慢时也允许使用刚领取的库存。只补一次道具按钮，不再走分享。
                if not retry and (sent or elapsed < 5) and panel[name][2]:
                    self.check_board(img)
                    self.event("claim_recheck", item=name, sent=sent)
                    self.tap_item(img,name)
                    changed, retry, last, previous = self.phone.clock(), True, None, None
                    continue
                self.check_board(img)
                self.reason = f"{name}没有生效。"
                return self.reason
            if last is not None and not sent and self.player.still(self.middle(last), self.middle(img)):
                if elapsed > 8:
                    raise Stop(f"{name}界面未响应，未重复点击。")
                continue
            texts = self.read(img)
            if name=="复活" and self.allow_ad and stage=="game" and not sent:
                from reward import revival_ad, watch
                target=revival_ad(img,texts)
                if target:
                    try:
                        watch(self,img,target)
                    except Moving:
                        # 仅在尚未发出点击时重新识别。开始播放后绝不再次进入广告。
                        if self.ad_started:
                            raise
                        continue
                    return ""
            if stage == "game":
                texts = icon_offer(texts, img, name)
            def action(words):
                if self.share and stage=="results":
                    return exact_result(words,img.shape[1],len(img))
                return permitted(words, len(img), share=self.share, stage=stage, name=name, img=img, read=self.read)
            hit = action(texts)
            if not hit and self.share and stage=="picker" and (box:=search_box(texts,len(img))):
                self.event("assistant_search", item=name)
                img = self.find_assistant(img,box)
                if img is None:
                    continue
                changed, stage = self.phone.clock(), "results"
                continue
            if not hit:
                # 复活动画会短暂遮住广告入口。允许静态文字完全出现后再读，禁止重复进入。
                if name == "复活" and self.allow_ad and stage == "game" and not self.ad_started and elapsed < 10:
                    continue
                if sent:
                    # 即使微信仍停留在原确认页，也只等回盘。不再选择联系人或点击发送。
                    if elapsed < 15:
                        continue
                    self.event("return_timeout", item=name)
                    raise Stop("分享已完成，未确认道具领取结果，不再发送。")
                if elapsed < (9.0 if stage in ("picker", "results", "confirm") else 4.0):
                    continue
                if stage in ("picker", "results", "confirm") or in_wechat(texts):
                    self.event("share_blocked", item=name, stage=stage)
                    raise Stop("未能确认唯一收件人和本游戏卡片，未发送。")
                close = [t for t in texts if CLOSE.fullmatch(t.text) and .15*len(img)<t.y<.85*len(img)]
                if name!="复活" and len(close) == 1 and any(name in t.text or "道具" in t.text for t in texts):
                    try:
                        self.tap(img, *close[0].center, animated=True)
                    except Moving:
                        continue
                    self.phone.sleep(.65)
                    check = self.steady()
                    if self.clear(check) and buttons(check):
                        self.check_board(check)
                        self.reason = f"{name}无法直接领取。"
                        return self.reason
                raise Stop(f"{name}弹窗没有可确认的安全操作，未点击。")
            if hit.text in (FILE, "发送"):
                if hit.text == "发送":
                    self.phone.sleep(max(0, self.STAY-(self.phone.clock()-left)))
                # 必须是两张不同时间捕获的画面，且识别出的动作、位置完全一致。
                img = self.steady()
                verified = self.read(img)
                again = action(verified)
                if not again or again.text != hit.text or max(abs(a-b) for a,b in zip(hit.center, again.center)) > 6:
                    # 微信卡片展开动画中标题可能只读到一半。丢弃旧目标，重做两次核验。
                    self.event("share_recheck", item=name, stage=stage)
                    if self.phone.clock()-changed < 10:
                        continue
                    raise Stop("收件人复核不一致，未发送。")
                hit = again
            if hit.text == "发送" and (sent or stage != "confirm" or not self.share):
                raise Stop("未满足分享条件，未发送。")
            sharing = bool(SHARE.search(hit.text))
            if sharing and (sent or name in self.sent_items or stage != "game"):
                raise Stop("该道具已经分享，未重复发送。")
            check = None
            if hit.text == "发送":
                # 接收人一行很小，单字变化在整屏比较中容易被忽略。
                head = next(t for t in verified if t.text.startswith("发送给"))
                sheet = np.s_[max(0, int(head.y)):int(hit.y), :]
                def check(fresh):
                    return self.player.still(fresh, img, sheet, part=.00025)
            try:
                self.tap(img, *hit.center, animated=sharing, check=check)
            except Moving:
                # tap 只在点击前的画面检查失败时抛出 Moving。重新读图，不沿用旧坐标。
                continue
            if sharing:
                stage, left = "picker", self.phone.clock()
                self.event("picker_open", item=name)
            elif hit.text == FILE:
                stage = "confirm"
                self.event("recipient_selected", item=name)
            elif hit.text == "发送":
                sent, stage = True, "sent"
                self.sent_items.add(name)
                self.event("sent_self", item=name)
                self.say("已向自己的文件传输助手发送本局游戏卡片。")
            changed, last, clicks = self.phone.clock(), img, clicks+1
        raise Stop(f"{name}没有确认生效，停止以免重复领取。")

    def effect_matches(self, name, now, img):
        p=self.player
        got, bar=names(now.bar), p.world.bar
        if not (now.faces or now.loose) or not all(f.sure and f.kind>=0 for f in now.bar):
            return False
        if name=="洗牌":
            state=self.shuffle_state(img,now)
            return bool(state and state[2] and (state[1] or len(now.faces)<=2))
        if name=="移出":
            return got==bar[3:] and sorted(names(now.loose))==sorted(bar[:3])
        if name=="复活":
            return got==self.revive_bar and sorted(names(now.loose))==sorted(self.revive_out)
        if name=="撤回" and got==p.world.undone():
            last=getattr(p.world,"last",None)
            if last and last.spot:
                return any(f.sure and f.kind==last.kind and p.eye.cell(f)==(last.spot.x,last.spot.y)
                           for f in now.faces)
            return True
        return False

    def stable_return(self, name, img):
        """Observation only. Never retries an item, share, ad or game action."""
        p = self.player
        if (name not in ("移出", "撤回", "洗牌") or not self.clear(img)
                or not p.eye.rail or p.pending or p.clearing):
            return None
        p.check_identity(img)
        now = p.timed("vision", p.eye.look, img, learn=False)
        if (not p.changed(now) or not now.faces or len(now.bar)>6
                or not p.aligned(now.bar,img.shape[1])
                or not all(o.sure and o.kind>=0 for o in (*now.faces,*now.loose,*now.bar))
                or not self.effect_matches(name,now,img)):
            return None
        # The reserve and every unrelated board position must survive
        # undo. A new loose card up on the board is not a reserve return.
        if name == "撤回":
            last = p.world.last
            if (not last or not last.spot or not p.same(Frame([],[],p.frame.loose),Frame([],[],now.loose))
                    or any(not among(f,now.faces) and not overlap(p.eye.cell(f),(last.spot.x,last.spot.y))
                           for f in p.frame.faces)):
                return None
        if name == "移出" and (p.frame.loose or not p.same(Frame(p.frame.faces,[]),Frame(now.faces,[]))):
            return None
        return now

    def returned_image(self, name, img):
        """道具只执行一次。动画或浮层再次出现时，只取新帧，不重新进入领取流程。"""
        deadline=self.phone.clock()+6
        waiting=False
        while True:
            if self.clear(img):
                now=self.player.eye.look(img,learn=False)
                if self.effect_matches(name,now,img):
                    return img
            if not waiting:
                self.event("effect_wait",item=name)
                waiting=True
            if self.phone.clock()>=deadline:
                raise Stop(f"未确认{name}后的牌面，未重复使用道具。")
            self.phone.sleep(.18)
            img=self.steady()

    def validate(self, name, now, img):
        if not self.effect_matches(name,now,img):
            self.event("effect_unconfirmed",item=name,slots=len(now.bar),visible=len(now.faces))
            raise Stop(f"{name}后的槽位或牌面未核对通过，未重复操作。")

    def final_chance(self, player):
        if (not self.allow_revive or player.revived or self.ad_started
                or "复活" in self.tried or "复活" in player.used):
            raise Lost("本局没有可再用的复活机会。")
        f = revive_face(player)
        if f is None:
            raise Stop("未确认最后一张牌，未点满。")

        def confirm(img):
            panel = buttons(img)
            if (not self.safe_panel(img, panel)
                    or (getattr(player, "require_board", False) and not lit_playfield(img))):
                raise Moving("道具栏未停稳，未点满。")
            if any(panel[n][2] and n not in self.tried | set(player.used) | player.denied
                   for n in NAMES):
                raise Stop("可能还有常规道具，未点满。")
            now = self.check_board(img)
            matches = [o for o in now.faces if o.sure and o.kind == f.kind
                       and player.eye.cell(o) == player.eye.cell(f)]
            if len(matches) != 1 or max(abs(x-y) for x,y in zip(matches[0].center, f.center)) > 5:
                raise Stop("第七张的位置或图案变化，未点满。")
            return panel

        self.say("常规道具已用尽，尝试一次复活。")
        self.event("try", item="复活", face=f, bar=player.world.bar)
        player.last_straw = f
        filled = solver.push(player.world.bar, f.kind)
        self.revive_bar, self.revive_out = filled[3:], filled[:3]
        # Moving 仅在点击前抛出。点击一旦发出，弹窗、广告或回盘失败都不能再点第七张。
        for attempt in range(1, 7):
            img = self.steady()
            try:
                self.spots = confirm(img)
                self.shape, self.tone = img.shape, floor(img, self.spots)
                self.tap(img, *f.center, check=confirm)
            except Moving as exc:
                self.event("revive_wait", item="复活", attempt=attempt, reason=str(exc))
                if attempt == 6:
                    raise Stop("复活前画面持续变化，第七张尚未点击。") from exc
                self.phone.sleep(.22)
                continue
            self.tried.add("复活")
            break
        self.event("seventh",item="复活",face=f)
        self.phone.sleep(.95)
        if self.follow("复活"):
            raise Lost("没有可确认的免费复活。")
        return "复活"

    def revive(self, player):
        # 与普通识别遮挡区分，不因意外弹窗而授权点满。
        return False
