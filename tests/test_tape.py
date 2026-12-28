"""录像、关卡进度、带路时认按钮。"""

import contextlib
from collections import Counter

import cv2
import numpy as np
import pytest

import play
import tape
from fakegame import FakePhone, Look, Shop, daily_shape, deal
from guide import Guide, pick, stage
from items import Text
from player import Stop
from test_player import LOOK, player, small

DATA = play.HERE / "tests" / "data"


def load(name):
    return play.Still(DATA / name).capture()


@pytest.mark.parametrize("responses,expected", [
    ([True], "avc1"), ([False, True], "mp4v"), ([cv2.error("unavailable"), True], "mp4v"),
    ([False, False], None)])
def test_local_video_codec_order(tmp_path, responses, expected):
    from unittest.mock import patch
    with patch.object(tape.cv2, "VideoWriter") as make:
        writer = make.return_value
        writer.open.side_effect = responses
        writer.isOpened.return_value = expected is not None
        result, codec = tape.video_writer(tmp_path / "local.mp4", (200, 320))
    assert result is writer and codec == expected
    assert writer.open.call_count == len(responses)
    for call, fmt in zip(writer.open.call_args_list, ["avc1", "mp4v"]):
        assert call.args == (str(tmp_path / "local.mp4"), cv2.VideoWriter_fourcc(*fmt), 15, (200, 320))


def test_whole_game_is_on_tape(tmp_path):
    """每一眼、每一下点击都录下来，还能照着点击把前后的画面找出来。"""
    phone = FakePhone(small(1), Look(**LOOK), shop=Shop())
    p = player(phone, log=tmp_path)
    assert p.play() == "won"
    info, frames, clicks = tape.read(tmp_path)
    assert len(clicks) == phone.clicks and p.tape.lost == 0
    assert len(frames) >= 2 * len(clicks) and all(a[0] <= b[0] for a, b in zip(frames, frames[1:]))
    h, w = info["size"]
    assert abs(frames[0][1].shape[0] - (1 - tape.TOP) * h * tape.SCALE) <= 2 and abs(frames[0][1].shape[1] - w * tape.SCALE) <= 2
    t, x, y = clicks[3]  # 点下去的那张牌，后来真的不在那里了
    at = lambda img: img[int((y - tape.TOP * h) * tape.SCALE) - 8 :, int(x * tape.SCALE) - 8 :][:16, :16].astype(int)
    before = [f for s, f in frames if s < t][-1]
    after = next(f for s, f in frames if s > t + 1)
    assert np.abs(at(before) - at(after)).mean() > 15
    assert tape.sheet(tmp_path, 4).shape[1] == 8 * frames[0][1].shape[1]


@pytest.mark.parametrize("swift", [False, True], ids=["消失之前还占格子", "一落定就不占"])
def test_measures_the_animation(tmp_path, swift):
    """真机的动画多快、凑齐的三张在消失之前还占不占格子，以后都从录像里量。"""
    phone = FakePhone(deal(daily_shape(), seed=1, neat=True), Look(**LOOK), shop=Shop(), fly=0.5, vanish=0.6, lag=0.06)
    phone.swift = swift
    shoot, phone.capture = phone.capture, lambda: phone.sleep(0.03) or shoot()
    with contextlib.suppress(Stop):
        player(phone, log=tmp_path, rollouts=200).play(60)
    got = tape.motion(tmp_path)
    assert 0.05 < got["反应"] < 0.15 and 0.5 < got["飞"] < 0.7 and 0.5 < got["消失"] < 0.75
    right, wrong = (got["不占"], got["占"]) if swift else (got["占"], got["不占"])
    assert right >= 3 and wrong == 0


def test_nothing_private_is_taped(tmp_path):
    """弹窗和微信的界面不录；最上面会出现通知的地方切掉、涂黑。"""
    phone = FakePhone(small(1), Look(**LOOK, banner=True), shop=Shop())
    t = tape.Tape(tmp_path)
    for page in ("", "弹窗", "选人", "确认", "首页", "输了", ""):
        phone.page, phone.under, phone.to = page, "移出", "小明"
        t.add(phone.now, phone.capture())
    t.photo("图.jpg", phone.capture())
    t.close()
    assert t.frames == 2 and len(tape.read(tmp_path)[1]) == 2
    photo = cv2.imdecode(np.frombuffer((tmp_path / "图.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert photo[: int(tape.TOP * len(photo)) - 8].max() < 12 < photo[len(photo) // 2 :].max()


def test_level_dots_on_real_screens():
    assert stage(load("level1.png")) == (1, 2) and stage(load("level2.png")) == (2, 2)
    assert stage(load("1225-开局.jpg")) is None  # 顶上涂黑了，看不见


def test_new_board_on_real_screens():
    guide = Guide(None, lambda img: [])
    assert guide.board(load("level1.png"), new=True) and guide.board(load("level2.png"), new=True)
    assert not guide.board(np.full((1724, 786, 3), 245, np.uint8))


def text(*lines) -> list[Text]:
    return [Text(t, x - 17 * len(t), y - 17, 34 * len(t), 34) for t, x, y in lines]


@pytest.mark.parametrize("lines, state, target", [
    ([("羊了个羊", 390, 400), ("开始游戏", 390, 1200), ("排行榜", 100, 1500)], "开局", "开始游戏"),
    ([("羊了个羊", 390, 400), ("加入羊群", 390, 1200)], "开局", "加入羊群"),
    ([("看视频复活", 390, 900), ("放弃", 390, 1000)], "输了", "放弃"),
    ([("看视频复活", 390, 900), ("放弃", 390, 1000)], "开局", None),  # 没输的时候绝不放弃
    ([("继续游戏", 390, 900), ("返回首页", 390, 1000)], "输了", "返回首页"),  # 输了以后的“继续”多半要看广告
    ([("继续挑战", 390, 900)], "开局", "继续挑战"),
    ([("挑战失败", 390, 600), ("分享好友", 390, 900), ("重新挑战", 390, 1000)], "输了", "重新挑战"),
    ([("确定要重新开始吗？", 390, 600), ("取消", 200, 900), ("确定", 500, 900)], "输了", "确定"),
    ([("确定要重新开始吗？", 390, 600), ("取消", 200, 900), ("确定", 500, 900)], "中途", "取消"),
    ([("重新开始", 390, 900), ("返回首页", 390, 1000), ("继续游戏", 390, 1100)], "中途", "继续游戏"),
    ([("重新开始", 390, 900), ("返回首页", 390, 1000)], "中途", None),  # 正打着的一局不能扔掉
    ([("同意并授权登录", 390, 900), ("拒绝", 390, 1000)], "开局", None),
    ([("0.99元开始游戏", 390, 900)], "开局", None),
    ([("确定要退出小程序吗", 390, 600), ("取消", 200, 900), ("确定", 500, 900)], "开局", "取消"),
    ([("新春活动", 390, 600), ("看视频领取", 390, 900), ("以后再说", 390, 1000)], "开局", "以后再说"),
])  # fmt: skip
def test_which_button_leads_to_a_game(lines, state, target):
    got = pick(text(*lines), state, Counter())
    assert (got.text if got else None) == target


def test_a_button_that_does_nothing_is_not_clicked_forever():
    tried = Counter({"开始游戏": 2})
    assert pick(text(("开始游戏", 390, 1200)), "开局", tried) is None
