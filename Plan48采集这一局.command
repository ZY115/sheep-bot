#!/bin/bash
set -eu
cd "$(dirname "$0")"
printf '%s\n' 'Plan48 · 只采集这一局' \
  '请先打开 iPhone 镜像，停在新开局的牌面，保持窗口无遮挡。' \
  '选数字再按回车即同意本局自动点牌。移动鼠标或按 Ctrl+C 停止。' \
  '不分享、不复活、不看广告、不重开。日志和画面只留本机，待检查文件也不会自动上传。' \
  '1  原版 Plan48，不用道具（对照）' \
  '2  盲堆试验，不用道具' \
  '3  道具规划，允许本局使用移出、撤回、洗牌' \
  '4  盲堆试验加道具规划，允许本局使用移出、撤回、洗牌' \
  '输入 1 到 4，直接回车或输入其他内容退出。'
IFS= read -r mode
case "$mode" in
  1) set -- --plan48 --no-items ;;
  2) set -- --plan48 --no-items --stack-first ;;
  3) set -- --plan48-items --auto-rescue ;;
  4) set -- --plan48-items --auto-rescue --stack-first ;;
  *) exit 0 ;;
esac
exec ./run-adaptive go --capture-round --tries 1 "$@"
