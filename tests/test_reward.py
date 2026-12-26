"""只用合成几何和文字核实广告复活的操作边界。"""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

import play
import reward
from items import Text
from player import Stop


def line(text,x,y,w=54):
    return Text(text,x-w/2,y-14,w,28)


def offer():
    img=np.zeros((1698,774,3),dtype=np.uint8)
    img[1061:1095,279:312]=245
    img[1063:1093,281:310]=77
    texts=[line(t,387,y) for t,y in zip(("复活吗","复活并使用移出道具","（观看视频广告获得道具）",
           "获得（1/1）","3•免广告","不，谢谢"), (470,834,925,1002,1079,1172))]
    return img,texts


def ad():
    return [line("广告♥｜已获得奖励",196,210,220),line("关闭",688,209)]


def test_ad_panel():
    a,t=offer()
    assert reward.revival_ad(a,t)==(421,1002)
    assert not reward.revival_ad(a,t[1:])
    assert not reward.revival_ad(a,t+[line("支付",400,934)])
    assert not reward.revival_ad(a,t+[t[3]])
    a[1071:1083,293:303]=[252,250,0]
    assert not reward.revival_ad(a,t)


@pytest.mark.parametrize("extra",["剩2秒","跳过","安装","未获得奖励","点此下载","关闭"])
def test_ad_waits_for_evidence(extra):
    a,_=offer()
    assert not reward.earned_close(ad()+[line(extra,688,215)],a.shape)
    assert not reward.earned_close([line("已获得奖励",387,436),ad()[1]],a.shape)
    assert not reward.earned_close([ad()[0],line("关闭",688,400)],a.shape)
    assert reward.earned_close(ad(),a.shape)==(688,209)


class Device:
    def __init__(self):
        self.now=0
        self.controls=[]
        self.img,self.words=offer()
        self.closed=np.full_like(self.img,103)

    def sleep(self,t): self.now+=t
    def clock(self): return self.now
    def capture(self):
        if not self.controls:return self.img
        if len(self.controls)==2:return self.closed
        # 正文一直变化，不能因此延误识别顶部控件。
        return np.full_like(self.img,int(self.now*100)%256)
    def guarded_click(self,x,y): self.controls.append((round(x),round(y)))


def simulate(phone,valid=True):
    p=SimpleNamespace(frame=SimpleNamespace(faces=["a","b"]),last_straw="b")
    p.eye=SimpleNamespace(cell=lambda f:f,look=lambda a,learn:SimpleNamespace(faces=["a"],bar=["x"]))
    p.eye.cell=lambda f:f
    f=SimpleNamespace(kind=1)
    p.frame.faces=[f];p.last_straw=f
    p.eye.look=lambda a,learn:SimpleNamespace(faces=[],bar=[f])
    def read(img):
        if not phone.controls:return phone.words
        if phone.now<4 or not valid:return [line("广告｜1秒后可获得奖励",196,210,220),ad()[1]]
        return ad()
    def tap(img,x,y,*,animated,check):
        assert animated and check(img)
        phone.guarded_click(x,y)
    return SimpleNamespace(phone=phone,read=read,player=p,allow_ad=True,final_attempt=True,allow_revive=True,
            ad_started=False,tried={"复活"},revive_bar=[1],tap=tap,clear=lambda a:a is phone.closed,
            event=lambda *a,**kw:None,say=lambda *a:None)


def test_ad_closes_once_and_recovers(monkeypatch):
    phone=Device()
    h=simulate(phone)
    monkeypatch.setattr(reward,"buttons",lambda a:True)
    reward.watch(h,phone.img,(421,1002))
    assert phone.controls==[(421,1002),(688,209)] and 4<phone.now<7
    with pytest.raises(Stop):reward.watch(h,phone.img,(421,1002))
    assert len(phone.controls)==2


def test_ad_no_reward():
    phone=Device()
    h=simulate(phone,valid=False)
    with pytest.raises(Stop):reward.watch(h,phone.img,(421,1002))
    assert phone.controls==[(421,1002)]


@pytest.mark.parametrize("field",["allow_ad","allow_revive","final_attempt"])
def test_opt_in(field):
    phone=Device()
    h=simulate(phone)
    setattr(h,field,False)
    with pytest.raises(Stop):reward.watch(h,phone.img,(421,1002))
    assert not phone.controls


@pytest.mark.parametrize("flags",[[],["--auto-rescue"],["--auto-revive"]])
def test_cli_no_ad_without_revive(monkeypatch,flags):
    monkeypatch.setattr(sys,"argv",["play.py","go","--revive-ad",*flags])
    monkeypatch.setattr(play,"cmd_go",lambda args:pytest.fail("不能连接手机"))
    with pytest.raises(SystemExit) as e:play.main()
    assert e.value.code==2

