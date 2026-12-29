"""仅识别已见过的游戏复活弹窗与微信激励广告的系统控制条。"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from items import buttons, in_wechat
from player import ExpiredClick, Stop, names

DANGER = re.compile(r"购买|充值|确认支付|支付|扣费|开通|付费|订阅|兑换|授权|下载|安装|分享|转发|金币|¥|￥")


def plain(text):
    return "".join(unicodedata.normalize("NFKC",text).split())


def unpaid(img):
    """同时核验灰色未选框、白边、黑色外底。宁可停下，不取消或切换付费选项。"""
    h,w=img.shape[:2]
    unit=w/774.
    if not (1.86<h/w<2.4 and .55<=unit<=3):
        return False
    x,y=w/2-91.5*unit,h/2+228.5*unit
    def patch(left,top,right,bottom):
        return img[round(y+top*unit):round(y+bottom*unit),round(x+left*unit):round(x+right*unit)]
    box=patch(-11,-11,11,11)
    edge=patch(-18,-15,-13,15)
    black=patch(-25,-11,-19,11)
    return bool(box.size and black.size and edge.size and 48<=float(box.mean())<=109
                and int(box.min())>=36 and int(box.max())<=132 and float(box.std())<10
                and int(edge.max())>165 and float(black.mean())<35)


def revival_ad(img, texts):
    h,w=img.shape[:2]
    # 微信取帧提示在复活卡片外的右下角。只排除这一条固定提示，不点击它。
    def screenshot_hint(t):
        x, y = t.center
        return (plain(t.text) == "转发截图" and .68*w < x < .86*w
                and .90*h < y < .95*h and t.y > .88*h)
    if (not unpaid(img) or in_wechat(texts)
            or any(DANGER.search(plain(t.text)) and not screenshot_hint(t) for t in texts)):
        return None
    unit=w/774.
    controls=[
        (r"复活吗[?]?",-379,32), (r"复活并使用移出道具",-16,30),
        (r"\(?观看视频广告获得道具\)?",75,26),
        (r"[国甲口回囗◉▶]{0,2}获得\(1/1\)",153,24), (r"3?[•·◆♦💎●]{0,2}免广告",229,20),
        (r"不[,、]?谢谢",321,28),
    ]
    for pattern,dy,tol in controls:
        hits=[t for t in texts if re.fullmatch(pattern,plain(t.text))]
        if len(hits)!=1:
            return None
        x,y=hits[0].center
        if abs(x-w/2)>90*unit or abs(y-h/2-dy*unit)>tol*unit:
            return None
    return w/2+34*unit,h/2+153*unit


def earned_close(texts, shape):
    """顶部必须同时有已到账的广告奖励和唯一关闭。忽略广告正文中的诱导按钮。"""
    h,w=shape[:2]
    top=[t for t in texts if .095*h<t.center[1]<.154*h]
    labels=[plain(t.text) for t in top]
    if (not top or any(re.search(r"秒|倒计时|继续观看|未获得|确认|跳过|下载|安装|广告详情",t) for t in labels)
            or in_wechat(texts)):
        return None
    # OCR 有时会把“已获得”和“奖励”拆成两行记录，必须同一行、从左到右拼回完整原文。
    left=sorted((t for t in top if 0<t.center[0]<.63*w), key=lambda t:t.center[0])
    label="".join(plain(t.text) for t in left)
    if not re.fullmatch(r"[^\u4e00-\u9fff]{0,4}广告[^\u4e00-\u9fff]{0,8}已获得奖励", label):
        return None
    right=sorted((t for t in top if .73*w<t.center[0]<.96*w),key=lambda t:t.center[0])
    if not re.fullmatch(r"[^\u4e00-\u9fff]{0,6}关闭", "".join(plain(t.text) for t in right)):
        return None
    if len(top)!=len(left)+len(right):
        return None
    last=right[-1]
    x,y=last.center
    if any(abs(t.center[1]-y)>.018*h for t in top):
        return None
    # 文字和左侧扬声器合并时，只点击文字区。
    x=max(x,last.x+last.w-.036*w)
    if .843*w<x<.936*w:
        return x,y
    return None


def restored_board(helper, frame):
    """只认原局复活后的槽序、旧亮牌和移出的三张牌，广告正文不算回盘。"""
    if not helper.clear(frame) or not buttons(frame):
        return None
    p=helper.player
    new=p.eye.look(frame,learn=False)
    if names(new.bar)!=helper.revive_bar:
        return None
    if getattr(p, "require_board", False):
        if (len(new.bar)!=4 or len(new.loose)!=3
                or not all(f.sure and f.kind>=0 for f in (*new.bar,*new.loose))):
            return None
        if sorted(names(new.loose))!=sorted(helper.revive_out):
            return None
    left={(p.eye.cell(f),f.kind) for f in p.frame.faces if f is not p.last_straw}
    found={(p.eye.cell(f),f.kind) for f in new.faces if f.sure}
    if left<=found:
        return tuple(sorted(found)),tuple(names(new.bar))
    return None


def close_still_visible(image, fresh, xy):
    """最后一次 OCR 可能耗时很久。只比较关闭文字周围，忽略视频内容。"""
    if image.shape != fresh.shape:
        return False
    h,w=image.shape[:2]
    x,y=xy
    box=np.s_[round(y-.009*h):round(y+.009*h), round(x-.03*w):round(x+.03*w)]
    delta=np.abs(image[box].astype(np.int16)-fresh[box])
    return bool(delta.size and (delta.max(axis=2)>32).mean()<.025)


def watch(helper, img, target):
    """只在已确认专属复活路径里调用，最多点一次广告入口和一次系统关闭。"""
    phone=helper.phone
    if (not helper.allow_ad or not helper.final_attempt or not helper.allow_revive
            or helper.ad_started or "复活" not in helper.tried):
        raise Stop("没有本局广告复活权限或已经尝试过。")
    phone.sleep(.18)
    current=phone.capture()
    if (current.shape!=img.shape or revival_ad(current,helper.read(current))!=target
            or not unpaid(current)):
        from auto_rescue import Moving
        raise Moving("广告入口或免广告选项变化，未点击。")
    helper.tap(current,*target,animated=True,check=unpaid)
    helper.ad_started=True
    helper.event("ad_started",item="复活")
    helper.say("正在观看复活广告，到账后自动关闭。")
    start=phone.clock()
    previous=None
    closed=None
    restored=None
    while phone.clock() < (start+125 if closed is None else closed+20):
        phone.sleep(.14 if previous or closed is not None or restored else .42)
        frame=phone.capture()
        if frame.shape!=img.shape:
            raise Stop("广告期间镜像尺寸变化，停止操作。")
        # 有的广告自行退回。已回到棋盘时绝不再点原关闭坐标。
        now=restored_board(helper,frame)
        if now is not None:
            previous=None
            if restored==now:
                helper.event("ad_restored",item="复活",bar=list(now[1]),automatic=closed is None)
                return
            restored=now
            continue
        restored=None
        if closed is not None:
            continue
        def detect(image):
            return earned_close(helper.read(image[:round(.185*len(image))]),image.shape)
        xy=detect(frame)
        if not xy:
            previous=None
            continue
        if not previous or max(abs(a-b) for a,b in zip(previous,xy))>6:
            previous=xy
            continue
        # 广告主体会动，只核对原生控制条，不用整屏静止作条件。
        check=phone.capture()
        fresh=detect(check) if check.shape==img.shape else None
        if not fresh or max(abs(a-b) for a,b in zip(xy,fresh))>6:
            previous=None
            continue
        if not close_still_visible(check,phone.capture(),fresh):
            previous=None
            continue
        if hasattr(phone,"guarded_click"):
            try:
                phone.guarded_click(*fresh)
            except ExpiredClick:
                previous=None
                continue
        else:
            phone.click(*fresh)
        closed=phone.clock()
        helper.event("ad_closed",item="复活",seconds=round(closed-start,2))
        helper.say("奖励已到账，正在核对复活牌面。")
    if closed is not None:
        raise Stop("奖励已确认，尚未核对到复活后的牌面。")
    raise Stop("未核对到广告奖励和关闭按钮，未点击广告内容。")

