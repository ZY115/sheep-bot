"""只使用模拟手机。检查第一次卡住前后都以无道具预算进行常规搜索。"""
import sys

import pytest
import play
import solver
from auto_rescue import AutoRescue, definite, permitted
from fakegame import FILE, FakePhone, Look, Shop
from items import Text
from player import Player, Stop
from test_items import words, finish, SAY, HARD
from test_player import LOOK, STUCK


def setup(shop=None, share=False, tiles=None):
    order = [0, 1, 2, 3, 4, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0]
    game = FakePhone(tiles or [(x,y,z,k) for (x,y,z,_),k in zip(STUCK,order)], Look(**LOOK), shop=shop or Shop())
    if shop is None:
        game.ready = "移出"
    help = AutoRescue(game, words(game), SAY, share=share)
    p = Player(game, seconds=.02, rollouts=300, threads=1, moves=0, shuffles=0, undos=0, say=SAY, on_stuck=help)
    return game, p


@pytest.mark.parametrize("shop,share", [
    (None,False), (Shop(offer=("免费领取",)),False), (Shop(),True),
    (Shop(twice=True,stay=3.9),True), (Shop(offer=("分享获取","看视频获取")),True)])
def test_dead_then_wins(shop,share,monkeypatch):
    phone,p=setup(shop,share)
    original=solver.decide
    seen=[]
    def audit(sit,*a,**kw):
        slots=(sit.moves,sit.undos,sit.shuffles)
        if any(slots):
            assert len(sit.bar)==6 and not p.pending and not p.clearing
            assert seen and seen[-1][0] == (0,0,0) and seen[-1][1]
        out=original(sit,*a,**kw)
        seen.append((slots,not out.options))
        return out
    monkeypatch.setattr(solver,"decide",audit)
    assert finish(p)=="won"
    assert phone.status=="won" and p.used==["移出"]
    assert phone.sent==([FILE] if share else [])
    assert p.moves==p.undos==p.shuffles==0
    assert sum(any(t) for t,_ in seen)==1 and seen[-1][0]==(0,0,0)


@pytest.mark.parametrize("shop,share", [
    (Shop(),False), (Shop(offer=("看视频获取",)),True), (Shop(offer=("付费领取",)),True),
    (Shop(chats=("其他人","文件传输助手1")),True), (Shop(opens="其他人"),True),
    (Shop(chats=(FILE,FILE)),True), (Shop(offer=("转发截图",)),True)])
def test_stop_without_external_action(shop,share):
    game,p=setup(shop,share)
    assert finish(p)!="won"
    assert p.used == [] and game.sent==[] and len(game.bar)==6 and game.page!="广告"
    assert game.now<75


def test_sixth_slot_not_always_dead():
    assert definite([0,1,2,2,3,4],[0,1,3,4])
    assert not definite([0,1,2,2,3,4],[0,2])
    assert not definite([0,1,2,2,3,4],[-1])
    assert not definite([0,1,2,2,3],[0,3])
    assert not definite([0,1,2,2,3,4],[])


@pytest.mark.parametrize("bad",["wrong","other","crowd","card","screenshot","stage","disabled","forward","message","duplicate","extra","link","plain"])
def test_reject_wrong_message(bad):
    def box(t,x,y):return Text(t,x,y,80,30)
    msg=[box("发送给：",130,500),box(FILE,230,563),box("[小程序]羊了个羊",175,750),
         box("取消",135,890),box("发送",480,890)]
    assert permitted(msg,1600,share=True,stage="confirm").text=="发送"
    if bad=="wrong":msg[1].text=FILE+"1"
    if bad=="extra":msg.append(box("[小程序]另一个游戏",200,810))
    if bad=="link":msg[2].text="[小程序]羊了个羊福利"
    if bad=="plain":msg[2].text="羊了个羊"
    if bad=="other":msg[1].text="李四"
    if bad=="crowd":msg.append(box("朋友",302,605))
    if bad=="card":msg[2].text="[小程序]其他游戏"
    if bad=="screenshot":msg[2].text="羊了个羊截图"
    if bad=="forward":msg.append(box("分别发送",250,770))
    if bad=="duplicate":msg.append(box("发送",481,890))
    if bad=="message":msg[2].text="图片"
    assert not permitted(msg,1600,share=bad!="disabled",stage="game" if bad=="stage" else "confirm")


@pytest.mark.parametrize("argv", [
    ["--auto-rescue","--no-items"], ["--share-self"], ["--auto-rescue","--total","240"],
    ["--resume-stuck","old"], ["--auto-rescue","--tries","2"], ["--auto-rescue","--undo","1"]])
def test_conflict_before_click(monkeypatch,argv):
    monkeypatch.setattr(sys,"argv",["play.py","go",*argv])
    monkeypatch.setattr(play,"cmd_go",lambda *_:pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit) as e:play.main()
    assert e.value.code==2
