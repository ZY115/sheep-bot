#!/bin/bash
# 只用模拟输入。第一组检查条件概率，第二组跑六种发牌方式的多线程完整局。
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d)
printf '%s\n' "$out"
if [ -x .venv/bin/python ]; then
  python=.venv/bin/python
elif [ -x ../sheep-bot-fast/.venv/bin/python ]; then
  python=../sheep-bot-fast/.venv/bin/python
else
  python=python3
fi
flags=(-std=c++20 -march=native -O2 -Wall -Wextra -Werror -Isolver
       -fsanitize=undefined -fno-sanitize-recover=undefined
       -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG)
clang++ "${flags[@]}" tests/adaptive_check.cpp -o "$out/check"
"$out/check"
clang++ "${flags[@]}" verification/tools/arena.cpp -o "$out/arena"
clang++ -std=c++20 -O3 -march=native -Isolver verification/tools/levels.cpp -o "$out/levels"
"$python" -B - "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path("verification").resolve()))
from tools.make import make_set
from reproduce import NORMAL
target=Path(sys.argv[1])
make_set(target/'sample',Path.cwd(),17510240,1,NORMAL,target/'levels')
(target/"ids").write_text("0\n1\n2\n3\n4\n5\n")
PY
NT=2 GUESSES=8 HARD=1 MOST=4 MILLIS=0 JOBS=1 ADAPT=7 \
  "$out/arena" solver/net.bin "$out/sample" 32 "$out/ids" "$out/check.csv"
"$python" -B - "$out/check.csv" <<'PY'
import csv,sys
with open(sys.argv[1]) as f:
    rows=list(csv.DictReader(f))
assert len(rows)==6
assert all(r["invalid"]==r["blocked"]=="0" and float(r["blind"])==0 for r in rows)
print("6 clean simulations")
PY
