"""Windows checks for the Mac field integration. No device access."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

import field_start
import play
from guide import Guide
from items import Text
from player import Player
from vision import Face


def test_desktop_configuration_without_device():
    with patch.object(play, "connect") as phone:
        a = field_start.config()
    assert a.tries == 1 and not a.no_items
    assert a.plan48_items and a.auto_rescue and a.stack_first and a.capture_round
    assert a.auto_revive and a.revive_ad and a.share_self
    phone.assert_not_called()


@pytest.mark.parametrize("missing", ["--plan48-items", "--stack-first", "--auto-rescue",
                                     "--auto-revive", "--capture-round", "--field-rescue"])
def test_reject_incomplete_launch(missing):
    with pytest.raises(SystemExit):
        play.parse_args([x for x in field_start.ARGS if x != missing])


def test_stack_reveal_needs_real_nearby_face():
    old = Face(603, 483, 81, 83, 6)
    assert not Player.revealed([old], [old, Face(78, 483, 81, 83, 9)])
    assert not Player.revealed([old], [Face(603, 472, 81, 83, 9, sure=False)])
    assert Player.revealed([old], [Face(603, 472, 81, 83, 6)])
    assert Player.revealed([old], [Face(603, 472, 81, 83, 9)])


@pytest.mark.parametrize("label,n", [("下一关", 1), ("重新挑战", 0), ("开始游戏", 0), ("再来一局", 0)])
def test_next_level_cannot_restart(label, n):
    clock = SimpleNamespace(t=0.)
    phone = Mock()
    phone.clock.side_effect = lambda: clock.t
    phone.sleep.side_effect = lambda delay: setattr(clock, "t", clock.t+delay)
    phone.capture.return_value = np.zeros((500, 300, 3), np.uint8)
    guide = Guide(phone, lambda img: [Text(label, 120, 310, 70, 30)])
    guide.board = Mock(return_value=False)
    guide.ours = Mock(return_value=True)
    assert not guide.next_level(timeout=2.)
    assert phone.guarded_click.call_count == n
    phone.click.assert_not_called()


def test_real_board_and_picker_with_close():
    from auto_rescue import search_box
    from items import lit_playfield, FILE
    field = np.full((500, 300, 3), (195, 254, 138), np.uint8)
    assert lit_playfield(field)
    assert not lit_playfield(field // 2)
    words = [Text("关闭", 26, 88, 55, 29), Text("选择聊天", 304, 94, 120, 29),
             Text("Q搜索", 65, 184, 82, 29)]
    assert search_box(words, 1660) is words[-1]
    assert search_box(words + [Text(FILE, 94, 366, 200, 30)], 1660) is None
    assert search_box(words + [words[-1]], 1660) is None


def test_wechat_banner_requires_exposed_button():
    from auto_rescue import AutoRescue
    img = np.zeros((1660,756,3), np.uint8)
    panel = {"移出": (156,1576,False), "撤回": (378,1576,True), "洗牌": (600,1597,True)}
    img[1518:1624,530:670] = [36,146,220]
    assert not AutoRescue.safe_panel(img, panel)
    img[1496:1566,465:694] = 255
    assert AutoRescue.safe_panel(img, panel)
    img[1566:1606,465:694] = 255
    assert not AutoRescue.safe_panel(img, panel)


def test_shuffle_claim_transient_and_application(monkeypatch):
    import auto_rescue as ar
    from vision import Frame
    phone = Mock()
    t = SimpleNamespace(now=0.)
    phone.clock.side_effect = lambda: t.now
    phone.sleep.side_effect = lambda delay: setattr(t, "now", t.now+delay)
    helper = ar.AutoRescue(phone, Mock(), share=True)
    def frame(kinds):
        return Frame([Face(90*i, 500, 80, 83, k) for i, k in enumerate(kinds)],
                     [Face(90*i, 1340, 80, 83, k) for i, k in enumerate([0,2,5,5])])
    before = frame([1,2,3,4])
    after = frame([3,4,2,1])
    helper.player = SimpleNamespace(frame=before, film=Mock(), trace=None,
                  world=SimpleNamespace(bar=[0,2,5,5]),
                  eye=SimpleNamespace(cell=lambda f: (f.x, f.y),
                                      look=lambda img, learn: after if img==3 else before))
    helper.clear = lambda img: True
    helper.dark = lambda img, name: img in (1,3)
    helper.check_board = Mock()
    helper.tap_item = Mock()
    monkeypatch.setattr(ar, "buttons", lambda img: {"洗牌":(600,1576,img==2),"撤回":(378,1576,True)})
    # 1 = transient dark, 2 = credited but still bright, 3 = reordered and disabled.
    scenes = iter([1,1]+[2]*9+[3,3])
    class Scene(int):
        def __len__(self):
            return 1660
    helper.steady = lambda: Scene(next(scenes))
    helper.sent_items.add("洗牌")
    # Resumed claim already tapped once. Never share or tap again on an unchanged board.
    assert helper.follow("洗牌", stage="sent")
    helper.tap_item.assert_not_called()
    helper.read.assert_not_called()
    helper.sent_items.clear()
    scenes = iter([1,1]+[2]*9+[3,3])
    assert helper.follow("洗牌") == ""
    helper.tap_item.assert_called_once_with(2, "洗牌")
    assert helper.shuffle_state(Scene(3), frame([1,2])) is None
    assert helper.shuffle_state(Scene(3), after)[1:] == (True, True)


def test_undo_waits_for_board_after_share(monkeypatch):
    import auto_rescue as ar
    from vision import Frame
    phone = Mock()
    t = SimpleNamespace(now=0.)
    phone.clock.side_effect = lambda: t.now
    phone.sleep.side_effect = lambda delay: setattr(t, "now", t.now+delay)
    helper = ar.AutoRescue(phone, Mock(), share=True)
    original = [7, 7, 6, 12, 3, 2]
    expected = [7, 6, 12, 3, 2]
    def frame(kinds):
        return Frame([Face(10, 20, 30, 30, 13)],
                     [Face(i*30, 380, 30, 30, k) for i,k in enumerate(kinds)])
    old, new = frame(original), frame(expected)
    helper.player = SimpleNamespace(frame=old, film=Mock(), trace=None,
        world=SimpleNamespace(bar=original, undone=lambda: expected),
        eye=SimpleNamespace(cell=lambda f:(f.x,f.y), look=lambda img,learn: new if img is done else old))
    helper.clear = lambda img: True
    helper.tap_item = Mock()
    same = np.zeros((100,60,3), np.uint8)
    done = same.copy()
    scenes = iter([same]*14+[done,done])
    helper.steady = lambda: next(scenes)
    helper.check_board = Mock(side_effect=[ar.BoardChanging("转场")]*12+[old,old,old])
    monkeypatch.setattr(ar, "buttons", lambda img: {"洗牌":(50,90,False),"撤回":(30,90,img is same)})
    assert helper.follow("撤回") == ""
    helper.tap_item.assert_called_once()
    helper.read.assert_not_called()
