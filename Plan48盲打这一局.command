#!/bin/bash
set -eu
cd "$(dirname "$0")"
printf '%s\n' 'Plan48 研究版 · 单局盲打' '仅当你同意本局自动点牌时按回车。不会使用道具、分享、复活或重开。' '请先将 iPhone 镜像停在牌面并移开遮挡窗口。' '截图、录像和决策记录只留在 Mac 本机。移动鼠标可以停止。' '按回车继续，按 Ctrl+C 退出。'
IFS= read -r ready
[ -z "$ready" ] || exit 0
exec ./run-adaptive go --plan48 --tries 1 --no-items
