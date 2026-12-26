#!/bin/bash
set -eu
cd "$(dirname "$0")"
printf '%s\n' '盲打 + 自动救场 · 仅当前这一局' \
    '先无道具盲打。六格确认无解后才尝试道具，必要时会点满第七格争取复活。没有复活机会时会结束本局。' \
    '按回车即同意本局领取道具时只向自己的微信文件传输助手发游戏卡片，复活广告最多看一次。' \
    '不付费，不用钻石。无法确认收件人、广告奖励或牌面时会停止。' \
    '请让 iPhone 镜像停在本局牌面，移开遮挡窗口。本机保留牌局截图、录像和每步记录。' \
    '按回车开始，按 Ctrl+C 退出。运行中移动鼠标可以停止。'
IFS= read -r ready
[ -z "$ready" ] || exit 0
exec ./run-adaptive go --tries 1 --auto-rescue --share-self --auto-revive --revive-ad

