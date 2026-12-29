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
    assert reward.revival_ad(a,t+[line("转发截图",574,1566)]) == (421,1002)
    assert not reward.revival_ad(a,t+[line("转发截图",400,934)])
    assert not reward.revival_ad(a,t+[line("转发给好友",574,1566)])
    assert not reward.revival_ad(a,t+[line("转发截图",574,1566),line("支付",390,1030)])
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



def test_revive_preview_can_move_but_payment_must_not_change():
    from auto_rescue import AutoRescue, Moving
    from player import Player
    from unittest.mock import Mock

    reference, words = offer()
    phone = Mock()
    helper = AutoRescue(phone, read=Mock())
    helper.player = SimpleNamespace(still=Player.still, middle=AutoRescue.middle)
    target = reward.revival_ad(reference, words)
    changed = reference.copy()
    changed[555:607, 234:540] = 255
    phone.capture.return_value = changed
    helper.tap(reference, *target, animated=True, check=reward.unpaid)
    phone.guarded_click.assert_called_once_with(*target)
    changed[1071:1083,293:303] = 255
    with pytest.raises(Moving):
        helper.tap(reference, *target, animated=True, check=reward.unpaid)
    phone.guarded_click.assert_called_once_with(*target)

@pytest.fixture
def seventh(monkeypatch):
    from unittest.mock import Mock
    import auto_rescue as ar
    from player import Player
    from vision import Face, Frame

    img = np.zeros((500, 320, 3), np.uint8)
    moving = img.copy()
    moving[190:225, 120:154] = 255
    phone = Mock()
    h = ar.AutoRescue(phone, Mock(), say=Mock(), allow_revive=True)
    h.steady = Mock(return_value=img)
    h.follow = Mock(return_value="")
    bar = [8, 8, 11, 11, 1, 9]
    target = Face(100, 170, 80, 80, 6)
    frame = Frame([target], [Face(i*40, 380, 34, 34, k) for i,k in enumerate(bar)])
    eye = SimpleNamespace(look=Mock(return_value=frame), cell=lambda f: (f.x, f.y))
    h.player = SimpleNamespace(world=SimpleNamespace(bar=bar), frame=frame, eye=eye,
                               last_straw=target, used=list(ar.NAMES), denied=set(),
                               revived=False, trace=Mock(), still=Player.still)
    panel = {n: (60+i*100, 450, False) for i,n in enumerate(ar.NAMES)}
    monkeypatch.setattr(ar, "buttons", lambda _: panel)
    return h, img, moving


def test_seventh_waits_then_clicks_once(seventh):
    h, img, moving = seventh
    h.phone.capture.side_effect = [moving, img]
    assert h.final_chance(h.player) == "复活"
    assert h.steady.call_count == 2
    h.phone.guarded_click.assert_called_once_with(*h.player.last_straw.center)
    h.follow.assert_called_once_with("复活")
    assert [c.kwargs["action"] for c in h.player.trace.event.call_args_list] == [
        "try", "revive_wait", "seventh"]


def test_seventh_keeps_chance_when_unstable(seventh):
    h, _, moving = seventh
    h.phone.capture.return_value = moving
    with pytest.raises(Stop, match="第七张尚未点击"):
        h.final_chance(h.player)
    assert h.steady.call_count == 6 and "复活" not in h.tried
    h.phone.guarded_click.assert_not_called()
    h.follow.assert_not_called()


def test_seventh_rechecks_tray_after_motion(seventh):
    from dataclasses import replace
    h, img, moving = seventh
    frame = h.player.frame
    changed = replace(frame, bar=frame.bar[:-1])
    h.phone.capture.side_effect = [moving, img]
    h.player.eye.look.side_effect = [frame, changed]
    with pytest.raises(Stop, match="牌面发生变化"):
        h.final_chance(h.player)
    h.phone.guarded_click.assert_not_called()
    h.follow.assert_not_called()


def test_seventh_no_retry_after_dispatch(seventh):
    from auto_rescue import Moving
    from player import Lost
    h, img, _ = seventh
    h.phone.capture.return_value = img
    h.follow.side_effect = Moving("弹窗变化")
    with pytest.raises(Moving):
        h.final_chance(h.player)
    with pytest.raises(Lost):
        h.final_chance(h.player)
    h.phone.guarded_click.assert_called_once_with(*h.player.last_straw.center)
    h.follow.assert_called_once_with("复活")


def test_split_earned_label_is_accepted_only_on_same_row():
    shape=(1698,774,3)
    header=[line("广告",88,210),line("已获得",188,210),line("奖励",258,210),line("关闭",688,210)]
    assert reward.earned_close(header,shape)==(688,210)
    for text in ["未","1秒","领取","关闭","广告详情"]:
        assert not reward.earned_close(header+[line(text,277,210)],shape)
    assert not reward.earned_close(header[:2]+[line("奖励",258,249),header[-1]],shape)


def test_auto_return_suppresses_close_click(monkeypatch):
    phone=Device()
    helper=simulate(phone)
    original=phone.capture
    phone.capture=lambda: phone.closed if phone.now>3 else original()
    monkeypatch.setattr(reward,"buttons",lambda img:True)
    reward.watch(helper,phone.img,(421,1002))
    assert phone.controls==[(421,1002)]


def test_close_disappears_during_recognition(monkeypatch):
    phone=Device()
    helper=simulate(phone)
    reads=[]
    original=helper.read
    def read(img):
        if phone.now>=4:
            reads.append(phone.now)
        return original(img)
    helper.read=read
    get=phone.capture
    phone.capture=lambda: phone.closed if len(reads)>=3 else get()
    monkeypatch.setattr(reward,"buttons",lambda img:True)
    reward.watch(helper,phone.img,(421,1002))
    assert len(reads)==3 and phone.controls==[(421,1002)]


def test_close_near_deadline_still_allows_delayed_return(monkeypatch):
    phone=Device()
    helper=simulate(phone)
    phone.video=np.zeros_like(phone.img)
    phone.capture=lambda: (phone.img if not phone.controls else phone.closed
                           if len(phone.controls)==2 and phone.now>138 else phone.video)
    helper.read=lambda img: phone.words if not phone.controls else (ad() if phone.now>124 else [])
    monkeypatch.setattr(reward,"buttons",lambda img:True)
    reward.watch(helper,phone.img,(421,1002))
    assert phone.controls==[(421,1002),(688,209)] and phone.now>138


def test_revive_bar_alone_does_not_prove_restoration(monkeypatch):
    from vision import Face, Frame
    phone=Device()
    helper=simulate(phone)
    monkeypatch.setattr(reward,"buttons",lambda img:True)
    p=helper.player
    p.require_board=True
    p.eye.cell=lambda f:(f.x,f.y)
    fixed=Face(10,200,60,60,7)
    p.frame=Frame([fixed,p.last_straw],[])
    helper.revive_bar=[3,3,2,4]
    helper.revive_out=[7,6,12]
    def row(kinds):
        return [Face(i*60,600,60,60,k) for i,k in enumerate(kinds)]
    new=Frame([fixed],row(helper.revive_bar),row([7,6,13]))
    p.eye.look=lambda img,learn:new
    assert reward.restored_board(helper,phone.closed) is None
    new.loose=row([7,6,12])
    assert reward.restored_board(helper,phone.closed)
    new.faces=[]
    assert reward.restored_board(helper,phone.closed) is None


def test_notification_before_close_rechecks_reward(monkeypatch):
    from player import ExpiredClick
    phone=Device()
    helper=simulate(phone)
    click=phone.guarded_click
    interrupted=[]
    def tap(x,y):
        if phone.controls and not interrupted:
            interrupted.append(phone.now)
            raise ExpiredClick("未发出")
        click(x,y)
    phone.guarded_click=tap
    monkeypatch.setattr(reward,"buttons",lambda img:True)
    reward.watch(helper,phone.img,(421,1002))
    assert len(interrupted)==1 and phone.controls==[(421,1002),(688,209)]


def test_paid_option_changes_before_ad_click():
    from auto_rescue import Moving
    phone=Device()
    helper=simulate(phone)
    changed=phone.img.copy()
    changed[1071:1083,293:303]=[252,250,0]
    phone.capture=lambda:changed
    with pytest.raises(Moving):
        reward.watch(helper,phone.img,(421,1002))
    assert not phone.controls and not helper.ad_started


def test_full_revival_with_forward_hint_and_late_ocr():
    """从第七张到旧棋盘复原，全程只允许三次模拟点击。"""
    from auto_rescue import AutoRescue
    from player import Player
    from vision import Frame, Face
    from unittest.mock import Mock

    phone=Device()
    panel,words=offer()
    words.append(line("转发截图",574,1566))
    board=np.full_like(panel,(195,254,138))
    for x in (160,387,614):
        board[1550:1660,x-72:x+72]=(14,72,112)
    video=np.full_like(panel,20)
    restored=board.copy()
    phone.capture=lambda:[board,panel,video,restored][len(phone.controls)]
    def read(img):
        if img is panel:
            return words if phone.now>5 else words[:2]
        assert len(phone.controls)==2
        return ad() if phone.now>13 else [line("广告｜倒计时",196,210),ad()[1]]
    def row(kinds,y):
        return [Face(40+90*i,y,80,80,k) for i,k in enumerate(kinds)]
    earlier=[7,6,12,3,3,2]
    old=Frame(row([13,7,12,4,10],600),row(earlier,1370),row([6],1200))
    new=Frame(row([13,7,12,9,10],600),row([3,3,2,4],1370),row([7,6,12],1200))
    eye=SimpleNamespace(look=lambda img,learn:new if img is restored else old,cell=lambda f:(f.x,f.y))
    p=SimpleNamespace(world=SimpleNamespace(bar=earlier,undone=lambda:None),eye=eye,frame=old,
                      require_board=True,trace=Mock(),still=Player.still,revived=False,
                      last_straw=old.faces[3],denied=set(),used=["移出","撤回","洗牌"])
    h=AutoRescue(phone,read,Mock(),allow_revive=True,allow_ad=True)
    h.player=p
    h.final_attempt=True
    assert h.final_chance(p)=="复活"
    h.validate("复活",new,restored)
    assert phone.controls==[(350,640),(421,1002),(688,209)]
    with pytest.raises(Stop):
        h.final_chance(p)
    assert len(phone.controls)==3
