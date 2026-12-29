"""Mac single-game launcher. Configuration checks never connect to the mirror."""
from pathlib import Path
import os
import re
import sys

import play
from player import Stop

ARGS = ("go", "--plan48-items", "--stack-first", "--slot-guard", "--capture-round", "--field-rescue",
        "--auto-rescue", "--share-self", "--auto-revive", "--revive-ad", "--tries", "1")


def config():
    args = play.parse_args(ARGS)
    if (not all((args.blind, args.plan48, args.plan48_items, args.stack_first, args.capture_round,
                 args.slot_guard, args.field_rescue, args.auto_rescue, args.share_self, args.auto_revive, args.revive_ad))
            or args.no_items or args.tries != 1 or args.resume_stuck or args.steps is not None):
        raise Stop("启动参数不完整，未连接手机。")
    return args


def practice_config(number):
    """One preselected player board. No navigation, daily play or item grants."""
    if not re.fullmatch(r"[0-9]{3,10}",number):
        raise Stop("请指定正确的自制关编号。")
    args = config()
    args.practice_id = number
    args.share_self = args.auto_revive = args.revive_ad = args.auto_rescue = False
    args.no_items = True
    args.move_out = args.shuffle = args.undo = 0
    return args


def prepare():
    import edges
    from plan48 import capture, field, rescue
    from reward import watch
    import mirror
    import Quartz
    if edges.load() is None:
        edges.build()
        if edges.load() is None:
            raise Stop("未加载本机识别组件。")
    import window_stream
    window_stream.prepare()
    print("窗口流组件已加载，未启动采集。")
    play.prepare_plan48(config())
    print(f"{play.LIVE_POLICY} 已核对单局配置、识别组件、道具规划和采集模块。未连接手机。")


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--check"]:
        prepare()
        return
    if len(sys.argv)==3 and sys.argv[1]=="--practice-only":
        play.cmd_go(practice_config(sys.argv[2]))
        return
    if sys.argv[1:] or not sys.stdin.isatty():
        raise Stop("请从桌面打开启动器。")
    config()
    print(f"""
  羊了个羊   /   自动通关   ·   {play.LIVE_POLICY}
  ─────────────────────────────────────────────
  Plan48 + SlotGuard   ·   自适应连点   ·   盲堆判断
  视频流逐张复核   ·   立体透视   ·   自动救场   ·   本机记录

  请在 iPhone 镜像中进入新局，发牌结束后回到这里。
  回车开始当前局。程序根据牌面自动调整推演与点击速度。
  自制关仅点牌，不使用道具、不分享、不看广告。
  官方关允许移出、撤回、洗牌，领道具只发给自己的微信文件传输助手。
  官方关必要时允许点满一次争取复活，最多一次复活广告。
  若没有复活机会，本局可能结束。

  不付费、不用钻石、不重开、不自动上传。
  游戏开始后移动鼠标即可停止。
""")
    if input("  回车开始本局    ·    Ctrl+C 取消    "):
        return
    play.main(ARGS)


if __name__ == "__main__":
    try:
        main()
    except Stop as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        sys.exit("已取消。")
