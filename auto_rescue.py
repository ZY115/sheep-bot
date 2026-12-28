"""盲打的自动救场。普通搜索始终没有道具，使用前另行核实。"""
from __future__ import annotations

from dataclasses import replace
import re

import cv2
import numpy as np

import solver
from items import (AD, FILE, NAMES, OTHER, PAY, PICKER, SHARE, Helper, buttons,
                   choose, floor, in_wechat)
from player import Lost, Stop, names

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
            or not any(t.text in ("最近转发","最近聊天") for t in texts)
            or any(t.text in (FILE,"发送") or t.text.startswith("发送给") for t in texts)):
        return None
    hits = [t for t in texts if "搜索" in t.text and len(t.text)<=3 and .095*height<t.y<.22*height]
    return hits[0] if len(hits)==1 else None


def search_active(texts, w, h):
    fields = [t for t in texts if t.y < .23*h and "搜索" in t.text and t.x < .37*w]
    header = (any(t.text in ("选择聊天","选择一个聊天") and t.y<.2*h for t in texts)
              and any(t.text in ("最近聊天","最近转发") for t in texts))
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
    query = [t for t in texts if t.y < .23*h and FILE in t.text and t.center[0]<.7*w]
    if len(query)!=1 or not any(t.text in ("选择聊天","选择一个聊天") and t.y<.2*h
                                or t.text=="取消" and t.x>.72*w and t.y<.24*h for t in texts):
        return None
    if any(t.text=="发送" or t.text.startswith("发送给") for t in texts):
        return None
    results = [t for t in texts if t.text==FILE and t.y>query[0].y+1.6*query[0].h]
    if len(results)!=1 or any(t.text in ("群聊","聊天记录","群成员") and query[0].y<t.y<results[0].y for t in texts):
        return None
    return results[0]


def permitted(texts, height, *, share=False, stage="game", name=""):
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
        if len(cards) != 1 or not CARD.fullmatch(cards[0]):
            return None
        if any(re.search("图片|截图|视频|群聊|合并转发|分别发送|文件夹", t.text) for t in box):
            return None
        return hit
    if stage not in ("game", "sent"):
        return None
    region = [t for t in texts if .14*height < t.center[1] < .87*height]
    if any(PAY.search(t.text) or OTHER.search(t.text.replace("更新次数", "")) for t in texts):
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
        self.tried = set()
        self.reason = ""
        self.just_undone = False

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
        self.just_undone = False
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
        if not spots:
            raise Stop("没有核对到三个道具按钮，未点击。")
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
        if (names(f.bar) != p.world.bar or lit(f.faces) != lit(p.frame.faces)
                or lit(f.loose) != lit(p.frame.loose)
                or not (self.just_undone or definite(names(f.bar), names(f.faces)+names(f.loose)))):
            raise Stop("救场前牌面发生变化，未点击。")

    def tap(self, img, x, y, *, animated=False, check=None):
        # OCR 或系统通知期间画面可能已经切换，不沿用旧坐标。
        fresh = self.phone.capture()
        # 道具示意动画只在卡片中间播放，复核标题、操作区及按钮本身。
        same = (self.player.still(fresh,img,np.s_[int(.25*len(img)):int(.338*len(img)),:],part=.004)
                and self.player.still(fresh,img,np.s_[int(.50*len(img)):int(.77*len(img)),:],part=.004)
                if animated else self.player.still(self.middle(fresh), self.middle(img)))
        if (fresh.shape != img.shape or not same or (check and not check(fresh))
                or not self.player.still(fresh, img, np.s_[max(0, int(y)-35):int(y)+35, max(0, int(x)-72):int(x)+72])):
            raise Moving("道具界面正在变化，未重复点击。")
        if hasattr(self.phone, "guarded_click"):
            self.phone.guarded_click(x, y)
        else:
            self.phone.click(x, y)

    def tap_item(self, img, name):
        # 微信会在右下角临时出现“转发截图”。每次重新找按钮和核对牌面。
        for _ in range(10):
            panel=buttons(img)
            if panel and self.clear(img) and panel[name][2]:
                self.check_board(img)
                try:
                    self.tap(img,*panel[name][:2])
                    return
                except Moving:
                    pass
            self.phone.sleep(.32)
            img=self.steady()
        raise Stop("道具按钮持续被遮挡，已停止。")

    def __call__(self, player, advice):
        if self.final_attempt:
            return self.final_chance(player)
        if not advice or advice in self.tried or advice not in NAMES:
            raise Lost(self.reason or "没有可以改善这一局的道具。")
        self.player = player
        img = self.steady()
        self.spots = buttons(img)
        if not self.spots or not self.spots[advice][2]:
            raise Stop("道具按钮状态发生变化，未点击。")
        self.check_board(img)
        self.shape, self.tone = img.shape, floor(img, self.spots)
        self.tried.add(advice)
        self.event("try", item=advice)
        self.say(self.early_text if self.just_undone else f"槽位已无解，自动使用{advice}。")
        self.tap_item(img,advice)
        if self.follow(advice) == "":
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
            if not search_active(words,w,h):
                self.tap(img, *spot.center)
            self.phone.sleep(.45)
            form = self.steady()
            if not search_active(self.read(form),w,h):
                raise Stop("未确认微信专用搜索框，未输入或发送。")
            if not self.player.still(form,self.phone.capture(),np.s_[:int(.25*h),:],part=.008):
                raise Stop("搜索界面变化，未输入或发送。")
            self.phone.search_file_assistant()
            self.phone.sleep(.55)
            img = self.steady()
            words = self.read(img)
        if word:=ime_target(words,w,h):
            self.tap(img,*word.center)
            self.phone.sleep(.55)
        return self.steady()

    def follow(self, name, *, stage="game"):
        start = changed = self.phone.clock()
        left, last, sent, retry, clicks = start, None, False, False, 0
        while self.phone.clock()-start < 35 and clicks < 8:
            self.phone.sleep(.24)
            img = self.steady()
            if self.clear(img) and buttons(img) and self.used(img, name):
                return ""
            elapsed = self.phone.clock()-changed
            if self.clear(img) and buttons(img):
                if elapsed < 2.5:
                    continue
                if name=="复活":
                    raise Stop("已尝试复活一次，没有确认生效，未再点牌。")
                if not retry and elapsed < 5:
                    self.check_board(img)
                    self.tap_item(img,name)
                    changed, retry, last = self.phone.clock(), True, None
                    continue
                self.check_board(img)
                self.reason = f"{name}没有生效。"
                return self.reason
            if last is not None and self.player.still(self.middle(last), self.middle(img)):
                if elapsed > 6:
                    raise Stop(f"{name}界面未响应，未重复点击。")
                continue
            texts = self.read(img)
            if name=="复活" and self.allow_ad and stage=="game" and not sent:
                from reward import revival_ad, watch
                target=revival_ad(img,texts)
                if target:
                    watch(self,img,target)
                    return ""
            if stage == "game":
                texts = icon_offer(texts, img, name)
            def action(words):
                if self.share and stage=="results":
                    return exact_result(words,img.shape[1],len(img))
                return permitted(words, len(img), share=self.share, stage=stage, name=name)
            hit = action(texts)
            if not hit and self.share and stage=="picker" and (box:=search_box(texts,len(img))):
                img = self.find_assistant(img,box)
                changed, stage = self.phone.clock(), "results"
                continue
            if not hit:
                if elapsed < 2.2:
                    continue
                if stage in ("picker", "results", "confirm") or in_wechat(texts):
                    raise Stop("未能确认唯一收件人和本游戏卡片，未发送。")
                if sent:
                    raise Stop("分享已完成，未确认道具领取结果，不再发送。")
                close = [t for t in texts if CLOSE.fullmatch(t.text) and .15*len(img)<t.y<.85*len(img)]
                if name!="复活" and len(close) == 1 and any(name in t.text or "道具" in t.text for t in texts):
                    self.tap(img, *close[0].center, animated=True)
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
                again = action(self.read(img))
                if not again or again.text != hit.text or max(abs(a-b) for a,b in zip(hit.center, again.center)) > 6:
                    raise Stop("收件人复核不一致，未发送。")
                hit = again
            if SHARE.search(hit.text):
                stage, left = "picker", self.phone.clock()
            elif hit.text == FILE:
                stage = "confirm"
            elif hit.text == "发送":
                if sent or stage != "confirm" or not self.share:
                    raise Stop("未满足分享条件，未发送。")
                sent, stage = True, "sent"
            self.tap(img, *hit.center, animated=stage=="picker")
            if hit.text == "发送":
                self.event("sent_self", item=name)
                self.say("已向自己的文件传输助手发送本局游戏卡片。")
            changed, last, clicks = self.phone.clock(), img, clicks+1
        raise Stop(f"{name}没有确认生效，停止以免重复领取。")

    def validate(self, name, now, img):
        p = self.player
        got, bar = names(now.bar), p.world.bar
        ok = {"移出": got == bar[3:], "撤回": got == p.world.undone(), "复活": got == self.revive_bar,
              "洗牌": got == bar and (p.changed(now) or self.dark(img, name))}
        if not ok.get(name, False):
            raise Stop(f"{name}前后槽位未核对通过，停止以免误点。")

    def final_chance(self, player):
        if not self.allow_revive or player.revived or "复活" in self.tried:
            raise Lost("本局没有可再用的复活机会。")
        f=revive_face(player)
        if f is None:
            raise Stop("未确认最后一张牌，未点满。")
        img=self.steady()
        self.spots=buttons(img)
        if not self.spots or any(self.spots[n][2] and n not in self.tried | set(player.used) | player.denied for n in NAMES):
            raise Stop("可能还有常规道具，未点满。")
        self.shape,self.tone=img.shape,floor(img,self.spots)
        self.check_board(img)
        player.last_straw=f
        self.tried.add("复活")
        self.revive_bar=solver.push(player.world.bar,f.kind)[3:]
        self.event("try",item="复活",face=f,bar=player.world.bar)
        self.say("常规道具已用尽，尝试一次复活。")
        self.tap(img,*f.center)
        self.event("seventh",item="复活",face=f)
        self.phone.sleep(.95)
        if self.follow("复活"):
            raise Lost("没有可确认的免费复活。")
        return "复活"

    def revive(self, player):
        # 与普通识别遮挡区分，不因意外弹窗而授权点满。
        return False
