"""记录器和槽位保护只用本地替身，测试不操作镜像。"""
import json
from types import SimpleNamespace
import numpy as np
import pytest

import play
from player import Halt
from matchlog import MatchLog
from vision import Eye


def test_tray_distinguishes_empty_and_occupied():
    # 合成木边和两张偏暗的小方块，槽宽独立于牌堆。
    img = np.full((1712,780,3), (193,252,134),np.uint8)
    img[1375:1513,35:746] = (155,90,30)
    eye=Eye()
    eye.size=(83,85)
    eye.rail=eye.tray(img)
    assert eye.rail and not eye.tray_faces(img)
    for x in (58,154):
        img[1390:1481,x:x+89]=(217,222,168)
        img[1424:1445,x+22:x+66]=(28,139,12)
    assert len(eye.tray_faces(img))==2
    img[:]=(193,252,134)
    assert eye.tray(img) is None


def test_thumbnail_cannot_be_used_for_clicks(monkeypatch):
    phone=object.__new__(play.Phone)
    normal=np.zeros((1712,780,3),np.uint8)
    small=np.zeros((292,92,3),np.uint8)
    phone.fast=True
    phone.win=object()
    phone.frame_shape=normal.shape
    phone.size=normal.shape[:2]
    phone.m=SimpleNamespace(grab=lambda w:small,survey=lambda w:(True,[]))
    monkeypatch.setattr(phone,"_slow",lambda:normal)
    assert phone.capture().shape==normal.shape
    monkeypatch.setattr(phone,"_slow",lambda:small)
    with pytest.raises(Halt):phone.capture()
    assert phone.size==normal.shape[:2]
    phone.m.survey=lambda w:(False,[])
    monkeypatch.setattr(phone,"_slow",lambda:pytest.fail("后台不能继续尝试截图"))
    with pytest.raises(Halt):phone.capture()


def test_logged_request_preserves_original_and_flushes(tmp_path):
    p=SimpleNamespace(log=tmp_path,steps=0,seconds=.02,rollouts=100,phone=SimpleNamespace(clock=lambda:1),
                      world=None,eye=SimpleNamespace(album=SimpleNamespace(kinds=[])),used=[],won=False,first=0,
                      tape=None,pending=[])
    calls=[]
    def request(s,t):
        calls.append((s,t))
        return "left 15\n"
    m=MatchLog(p,SimpleNamespace(request=request),[1,2],"offline")
    x="abc\nxyz"
    assert m.request(x,4)=="left 15\n" and calls==[(x,4)]
    capture=tmp_path/"对局.jsonl"
    assert list(map(json.loads,capture.read_text().splitlines()))[1]["text"]==x
    m.finish("paused",None,None)
    events=list(map(json.loads,capture.read_text().splitlines()))
    assert [r["event"] for r in events]==["start","request","answer","end"]
    assert events[-1]["log_errors"]==0
