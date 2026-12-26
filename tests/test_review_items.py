"""只给文字和合成像素，不操作真机。"""
import numpy as np
import pytest

from items import FILE, Helper, Text, choose, blur


def word(name, x, y):
    return Text(name, x, y, len(name) * 30, 34)


@pytest.mark.parametrize("warning,button", [
    ("花费10金币", "使用"),
    ("确认花费1元", "确定"),
    ("看视频获取", "使用"),
    ("确定要放弃吗", "确定"),
    ("消耗10金币", "分享获取"),
    ("同意用户协议", "分享获取"),
])
def test_a_learned_button_cannot_override_a_warning(warning, button):
    page = [word(warning, 160, 600), word(button, 170, 860)]
    assert choose(page, {button: False})[1] is None


@pytest.mark.parametrize("extra", [("小明", 370, 760), ("李", 420, 705), ("发送", 520, 850)])
def test_reject_ambiguous_recipients_and_duplicate_send_buttons(extra):
    page = [word("发送给：", 150, 620), word(FILE, 180, 700),
            word("取消", 150, 900), word("发送", 510, 900)]
    assert choose(page, {})[0] == "点"
    assert choose(page + [word(*extra)], {})[1] is None


def test_header_with_a_private_name_is_not_restored_in_logs():
    image = np.random.default_rng(85).integers(0, 256, (900, 700, 3), dtype=np.uint8)
    header = word("发送给：小明", 150, 620)
    part = np.s_[620:654, 150:330]
    assert blur(image, [header])[part].std() < 10 < image[part].std()


@pytest.mark.parametrize("what", ["看不懂", "你点了"])
def test_missing_ocr_does_not_leave_a_clear_picture_in_item_logs(what, tmp_path, monkeypatch):
    image = np.random.default_rng(86).integers(0, 256, (900, 700, 3), dtype=np.uint8)
    photos = []
    monkeypatch.setattr("items.cv2.imwrite", lambda name, data, *args: photos.append(data))
    Helper(None, read=lambda _: [], log=tmp_path).keep(image, [], what)
    assert len(photos) == 1 and photos[0].std() < 10 < image.std()
