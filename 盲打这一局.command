#!/bin/bash
set -eu
cd "$(dirname "$0")"
printf '%s\n' '无道具盲打 · 只尝试一次' '请让 iPhone 镜像停在牌局画面，移开遮挡窗口。' '本机保存截图、牌局录像和每步记录。移动鼠标可以停止。' '按回车开始自动点牌，按 Ctrl+C 退出。'
IFS= read -r ready
[ -z "$ready" ] || exit 0
exec ./run-adaptive go --tries 1 --no-items

