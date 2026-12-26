#!/bin/bash
# 在临时文件编译，避免把编译耗时计入测试。无需安装手机端依赖。
set -eu
cd "$(dirname "$0")"
python3 -B benchmark/stamp.py --check >/dev/null
mkdir -p out/benchmarks
bin="out/benchmarks/bench-native"
tmp="$bin.$$"
echo "Building CPU benchmark..."
clang++ -std=c++20 -O3 -ffast-math -march=native -DSTATION -Isolver verification/blind/race.cpp -o "$tmp"
mv "$tmp" "$bin"
exec "$bin" "$@"
