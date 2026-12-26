"""对照相同输入的两次 CPU 跑分。只读取 summary.csv，使用 Python 3 标准库。"""
import argparse
import csv
from pathlib import Path
from math import isclose, isfinite
from statistics import median

BASE = Path(__file__).resolve().parent/'reference'/'m1-pro'


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load(path):
    file = path/'summary.csv' if path.is_dir() else path
    with file.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require([r['repeat'] for r in rows] == ['1', '2', '3', 'median'], '需要完整的三轮默认跑分')
    last = rows[-1]
    keys = ('version', 'jobs', 'cases', 'steps', 'decisions', 'reviews', 'visits', 'wins', 'invalid', 'path')
    for key in keys:
        require(all(r[key] == last[key] for r in rows), f'同机轮次的 {key} 不一致')
    require(int(last['cases']) == 80 and int(last['invalid']) == 0, '不是标准 80 局或出现非法动作')
    for r in rows:
        sec = float(r['seconds'])
        require(isfinite(sec) and sec > 0 and int(r['visits']) > 0, '耗时或访问数异常')
        for key, n in [('games_min', 80*60), ('visits_s', int(r['visits'])), ('steps_s', int(r['steps']))]:
            require(isclose(n/sec, float(r[key]), rel_tol=1e-5), f'{key} 计算不一致')
    mid = median(float(r['seconds']) for r in rows[:3])
    require(mid == float(last['seconds']), '中位数不吻合')
    return last


def compare(first, second):
    a, b = load(first), load(second)
    require(a['version'] == b['version'], '求解版本不同，请先切换到同一提交')
    if a['jobs'] != b['jobs']:
        print(f"注意，并发为 {a['jobs']} 对 {b['jobs']}，可比较整机吞吐，不宜推断单核差异。")
    if any(a[k] != b[k] for k in ('visits', 'steps', 'path', 'wins')):
        print('走法或搜索工作量不同，请同时核对局数和搜索吞吐。')
    for title,key in [('用时（秒）','seconds'),('局/分钟','games_min'),('访问/秒','visits_s'),('步/秒','steps_s')]:
        x,y = float(a[key]),float(b[key])
        print(f"{title}  {x:,.2f} → {y:,.2f}")
    speed = float(b['games_min'])/float(a['games_min'])
    search = float(b['visits_s'])/float(a['visits_s'])
    print(f"局数吞吐为基准的 {speed:.3f} 倍，搜索吞吐为基准的 {search:.3f} 倍，等量对局耗时变化 {(1/speed-1)*100:+.1f}%。")


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path, help='待比较的 summary.csv 或其目录')
    p.add_argument('--base', type=Path, default=BASE, help='对照机的 summary.csv 或其目录')
    args=p.parse_args()
    try:
        compare(args.base, args.result)
    except (KeyError, ValueError, OSError) as e:
        p.error(str(e))
