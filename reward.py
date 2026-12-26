"""仅识别已见过的游戏复活弹窗与微信激励广告的系统控制条。"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from items import buttons, in_wechat
from player import Stop, names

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
    if (not unpaid(img) or in_wechat(texts)
            or any(DANGER.search(plain(t.text)) for t in texts)):
        return None
    h,w=img.shape[:2]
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
    # 控制条左侧音量符号的识别结果会变化。要求广告文字和到账提示都在左边。
    left=[t for t in top if 0<t.center[0]<.63*w]
    earned=[t for t in left if re.fullmatch(r"(?:广告[^\u4e00-\u9fff]{0,8})?已获得奖励",plain(t.text))]
    ad=[t for t in left if plain(t.text).startswith("广告")]
    close=[t for t in top if .73*w<t.center[0]<.96*w
           and re.fullmatch(r"[^\u4e00-\u9fff]{0,6}关闭",plain(t.text))]
    if len(earned)!=1 or len(ad)!=1 or len(close)!=1:
        return None
    x,y=close[0].center
    if abs(earned[0].center[1]-y)>.018*h or abs(ad[0].center[1]-y)>.018*h:
        return None
    # 若 OCR 把喇叭图标也并入了“关闭”，点击文字所在的右半边。
    end=close[0].x+close[0].w
    x=max(x,end-.036*w)
    if .843*w<x<.936*w:
        return x,y
    return None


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
        raise Stop("广告入口或免广告选项变化，未点击。")
    helper.ad_started=True
    helper.tap(current,*target,animated=True,check=unpaid)
    helper.event("ad_started",item="复活")
    helper.say("正在观看复活广告，到账后自动关闭。")
    start=phone.clock()
    previous=None
    closed=None
    restored=0
    while phone.clock()-start<125:
        phone.sleep(.14 if previous or closed else .42)
        frame=phone.capture()
        if frame.shape!=img.shape:
            raise Stop("广告期间镜像尺寸变化，停止操作。")
        if closed is not None:
            # “继续游戏”会暂时挡住牌面。等待旧亮牌除第七张外全数回到原位。
            if phone.clock()-closed>14:
                raise Stop("奖励已确认，尚未核对到复活后的牌面。")
            if (phone.clock()-closed>.8 and helper.clear(frame) and buttons(frame)):
                p=helper.player
                new=p.eye.look(frame,learn=False)
                left={(p.eye.cell(f),f.kind) for f in p.frame.faces if f is not p.last_straw}
                found={(p.eye.cell(f),f.kind) for f in new.faces}
                if left<=found and names(new.bar)==helper.revive_bar:
                    restored+=1
                    if restored>=2:
                        helper.event("ad_restored",item="复活",bar=names(new.bar))
                        return
                    continue
            restored=0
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
        if hasattr(phone,"guarded_click"):
            phone.guarded_click(*fresh)
        else:
            phone.click(*fresh)
        closed=phone.clock()
        helper.event("ad_closed",item="复活",seconds=round(closed-start,2))
        helper.say("奖励已到账，正在核对复活牌面。")
    raise Stop("未核对到广告奖励和关闭按钮，未点击广告内容。")

