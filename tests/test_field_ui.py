"""可离线执行的界面测试。无求解、镜像、输入设备、网络或真实收件人。"""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from auto_rescue import AutoRescue, exact_result, permitted
from items import FILE, Text
from player import Player, Stop
from vision import Face, Frame


def word(label, x, y):
    return Text(label, x-30, y-10, 60, 20)


def cards(kinds, y):
    return [Face(i*40, y, 34, 36, k) for i,k in enumerate(kinds)]


class Display:
    """用不同颜色标识页面。点击仅断言落点并切换模拟页，走真实转发状态机。"""
    def __init__(self, item, *, search=True, lag=7, glitch=False, wrong=False):
        self.item, self.search, self.lag = item, search, lag
        self.glitch, self.wrong = glitch, wrong
        self.calls, self.now, self.sent_at = [], 0., None
        self.page = "board"
        self.checks = 0
        self.x = {"移出":78,"撤回":190,"洗牌":302}[item]
        self.screens = {name: np.full((836,380,3),value,np.uint8)
                        for name,value in zip(("offer","picker","focus","typing","ime","results","confirm"),
                                              (15,55,95,135,175,215,255))}
        for name in ("board","stock","done"):
            img = np.full((836,380,3), (195,254,138), np.uint8)
            for x in (78,190,302):
                img[764:820,x-35:x+35] = (14,72,112) if x==self.x and name=="done" else (36,146,220)
            self.screens[name] = img
        self.old = Frame(cards([6,7,8,9],250), cards([0,1,2,3,4,5],680))
        self.new = {"移出": Frame(self.old.faces, self.old.bar[3:], cards([0,1,2],600)),
                    "撤回": Frame(self.old.faces+cards([5],340), self.old.bar[:-1]),
                    "洗牌": Frame(cards([8,6,9,7],250), self.old.bar)}[item]
        self.helper = AutoRescue(self,self.read,Mock(),share=True)
        self.player = SimpleNamespace(
            frame=self.old, require_board=True, trace=Mock(), film=Mock(), still=Player.still,
            eye=SimpleNamespace(cell=lambda f:(f.x,f.y),look=lambda img,learn:self.new
                                if img is self.screens["done"] else self.old),
            world=SimpleNamespace(bar=list(range(6)),undone=lambda:list(range(5))))

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.now += delay
        if self.page=="typing" and self.now-self.typed_at>1.4:
            self.page="ime"
        if self.page=="confirm" and self.sent_at is not None and self.now-self.sent_at>=self.lag:
            self.page="stock"

    def capture(self):
        return self.screens[self.page]

    def search_file_assistant(self):
        assert self.page=="focus"
        self.calls.append("query")
        self.page="typing"
        self.typed_at=self.now

    def read(self, img):
        assert img is self.screens[self.page]
        header = [word("选择聊天",190,64),word("关闭",40,66)]
        if self.page=="offer":
            return [word(self.item+"道具",190,290),word("分享获取",190,496)]
        if self.page=="picker":
            return header + [word("搜索",190,128)] + ([] if self.search else [word(FILE,125,305)])
        if self.page=="focus":
            return header + [word("搜索",64,128)]
        if self.page=="typing":
            return header
        if self.page=="ime":
            return header+[word("wenjianchuanshuzhushou",75,128),word("1"+FILE,74,166)]
        if self.page=="results":
            return header+[word(FILE,75,128),word(FILE,125,305)]
        if self.page=="confirm":
            self.checks+=1
            if self.glitch and self.checks==2:
                return []
            return [word("发送给",72,312),word("其他联系人" if self.wrong else FILE,142,370),
                    word("[小程序]羊了个羊",155,434),word("取消",120,565),word("发送",264,565)]
        raise AssertionError(self.page)

    def guarded_click(self,x,y):
        expected = {"board":(self.x,792,"offer"),"offer":(190,496,"picker"),
                    "picker":(190,128,"focus") if self.search else (125,305,"confirm"),
                    "ime":(74,166,"results"),"results":(125,305,"confirm"),
                    "confirm":(264,565,"confirm"),"stock":(self.x,792,"done")}
        a,b,page=expected[self.page]
        assert abs(x-a)<2 and abs(y-b)<2
        if self.page=="confirm":
            assert self.sent_at is None and not self.wrong
            self.sent_at=self.now
        self.calls.append(self.page)
        self.page=page


@pytest.mark.parametrize("item", ["洗牌","撤回","移出"])
@pytest.mark.parametrize("search", [True, False])
def test_transfer_to_inventory_then_apply(item,search):
    display=Display(item,search=search,glitch=True)
    h=display.helper
    assert h(display.player,item)==item
    h.validate(item,display.new,display.capture())
    assert display.calls==["board","offer","picker"]+(["query","ime","results"] if search else [])+["confirm","stock"]
    assert h.sent_items=={item}


def test_wrong_contact_cannot_send():
    display=Display("洗牌",wrong=True)
    with pytest.raises(Stop,match="未发送"):
        display.helper(display.player,display.item)
    assert display.sent_at is None


def test_stuck_after_send_never_resends_or_presses_other_buttons():
    display=Display("移出",lag=90)
    with pytest.raises(Stop,match="分享已完成"):
        display.helper(display.player,display.item)
    assert display.calls.count("confirm")==1 and display.calls[-1]=="confirm"


@pytest.mark.parametrize("extra", [word("甲",315,366),word("其他联系人",140,409),
                                  word("附加留言",140,483),word("群聊",350,396)])
def test_plain_card_must_have_only_one_recipient_and_no_message(extra):
    display=Display("洗牌")
    display.page="confirm"
    assert not permitted(display.read(display.capture())+[extra],836,share=True,stage="confirm")


def test_result_does_not_match_similar_query_or_group():
    header=[word("选择聊天",190,65),word(FILE,125,305)]
    assert not exact_result(header+[word(FILE+"群",75,128)],380,836)
    assert not exact_result(header+[word(FILE,75,128),word("群聊",80,200)],380,836)


def test_wrong_item_popup_does_not_share():
    offer=[word("移出道具",190,290),word("分享获取",190,496)]
    assert not permitted(offer,836,name="撤回",share=True)
    assert permitted(offer,836,name="移出",share=True)
    assert not permitted(offer,836,name="移出",share=False)


def test_notice_expires_before_send_then_new_contact_must_not_receive():
    from player import ExpiredClick
    display=Display("撤回",search=False)
    click=display.guarded_click
    def expire(x,y):
        if display.page=="confirm":
            display.wrong=True
            raise ExpiredClick("未发送")
        click(x,y)
    display.guarded_click=expire
    with pytest.raises(Stop,match="未发送"):
        display.helper(display.player,display.item)
    assert display.sent_at is None
    assert display.calls==["board","offer","picker"]


def test_single_name_change_after_final_ocr_prevents_send():
    display=Display("洗牌",search=False)
    capture=display.capture
    def changed():
        img=capture()
        if display.page=="confirm" and display.checks==2 and not display.wrong:
            display.wrong=True
            img=img.copy()
            img[365:375,164:176]=0
            display.screens["confirm"]=img
        return img
    display.capture=changed
    with pytest.raises(Stop,match="未发送"):
        display.helper(display.player,display.item)
    assert display.sent_at is None


@pytest.mark.parametrize("changed", [True, False])
def test_notice_expires_before_tile(changed):
    from player import ExpiredClick, Halt
    display=Display("移出")
    img=display.capture()
    other=img.copy()
    if changed:
        other[250:290,40:80]=0
    display.capture=Mock(side_effect=[img,other])
    display.guarded_click=Mock(side_effect=[ExpiredClick("未点击"),None])
    p=Player(display)
    p.require_board=True
    p.world=SimpleNamespace(bar=[])
    p.frame=display.old
    p.keep(img)
    p.scars=Mock(return_value=[])
    def send():
        p.press([(display.old.faces[1],False)],img)
    if changed:
        with pytest.raises(Halt):
            send()
        assert display.guarded_click.call_count==1
    else:
        send()
        assert display.guarded_click.call_count==2


@pytest.mark.parametrize("item",["洗牌","撤回","移出"])
def test_delayed_after_effect_only_rereads(item):
    display=Display(item)
    helper=display.helper
    helper.player=display.player
    helper.shape=display.capture().shape
    from items import buttons
    helper.spots=buttons(display.capture())
    helper.steady=Mock(side_effect=[display.screens["offer"],display.screens["done"]])
    assert helper.returned_image(item,display.capture()) is display.screens["done"]
    assert display.calls==[]


def test_incorrect_reserve_is_not_applied():
    display=Display("移出")
    display.page="done"
    display.new.loose=cards([0,1,9],600)
    helper=display.helper
    helper.player=display.player
    helper.shape=display.capture().shape
    with pytest.raises(Stop,match="未重复使用道具"):
        helper.returned_image("移出",display.capture())
    assert display.calls==[]


def test_undo_must_restore_last_face_not_only_tray():
    display=Display("撤回")
    display.player.world.last=SimpleNamespace(kind=5,spot=SimpleNamespace(x=0,y=340))
    h=display.helper
    h.player=display.player
    assert h.effect_matches("撤回",display.new,display.screens["done"])
    display.new.faces[-1].y=344
    assert not h.effect_matches("撤回",display.new,display.screens["done"])
