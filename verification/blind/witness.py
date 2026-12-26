"""在复盘时寻找离实战最近的一处改走。在线求解器不读取本文件或牌序。"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import sys


def replay(cards, moves):
    """独立逐张验算。每张牌须未用过、未被挡、入槽后仍安全。"""
    left = {c[0]: c for c in cards}
    assert len(cards) == len(left) == len(moves)
    bar, peak, bars = [], 0, []
    for step in moves:
        _, x, y, k, depth = left.pop(step)
        for _, a, b, _, z in left.values():
            if abs(a - x) < 8 and abs(b - y) < 8:
                assert z > depth, (step, depth, z)
        bar.append(k)
        if bar.count(k) == 3:
            bar = [u for u in bar if u != k]
        assert len(bar) < 7, (step, bar)
        peak = max(peak, len(bar))
        bars.append(bar.copy())
    assert not bar and not left
    return peak, bars


def search(cards, start, budget=200000, force=()):
    """固定前 start 张，按下一组消除枚举全部必要的取牌集合。先做完该组不会挤掉任何可行路线。"""
    cnt = Counter(c[3] for c in cards[:start])
    bar = [cnt[k] % 3 for k in range(1 + max(c[3] for c in cards))]
    rem = cards[start:]
    n = len(rem)
    ids = [r[0] for r in rem]
    deps = []
    for i, (_, x, y, _, z) in enumerate(rem):
        mask = 1 << i
        for j, (_, u, v, _, d) in enumerate(rem[:i]):
            if abs(x - u) < 8 and abs(y - v) < 8:
                assert z > d
                mask |= deps[j]
        deps.append(mask)
    tried = set()

    def visit(left, counts):
        if not left:
            assert sum(counts) == 0
            return []
        if left in tried:
            return
        if len(tried) >= budget:
            raise TimeoutError("搜索超限，无法判断")
        tried.add(left)
        room = 7 - sum(counts)
        groups = [[] for _ in counts]
        for i, (_, _, _, k, _) in enumerate(rem):
            if (left >> i) & 1 and (left & deps[i]).bit_count() <= room:
                groups[k].append(left & deps[i])
        choices = set()
        for k, options in enumerate(groups):
            for picks in combinations(options, 3 - counts[k]):
                take = 0
                for p in picks:
                    take |= p
                if take.bit_count() <= room:
                    choices.add(take)
        for take in sorted(choices, key=lambda t: (t.bit_count(),t)):
            b = counts.copy()
            order = []
            for i in range(take.bit_length()):
                if (take >> i) & 1:
                    k = rem[i][3]
                    b[k] = (b[k] + 1) % 3
                    order.append(ids[i])
            tail = visit(left ^ take, b)
            if tail is not None:
                return order + tail

    bits = (1 << n) - 1
    for t in force:
        i = ids.index(t)
        assert bits & deps[i] == 1 << i
        bits ^= 1 << i
        k = rem[i][3]
        bar[k] = (bar[k] + 1) % 3
        if sum(bar) > 6:
            return 0, None
    tail = visit(bits, bar)
    if tail is None:
        return len(tried), None
    moves = [c[0] for c in cards[:start]] + list(force) + tail
    replay(cards, moves)
    return len(tried), moves


def latest(cards):
    for step in range(174, -1, -1):
        states, path = search(cards, step)
        print(step, states, 'solved' if path else 'exhausted', flush=True)
        if path:
            return path
    raise ValueError('整副牌没有找到解')


if __name__ == '__main__':
    data = json.loads(Path(sys.argv[1]).read_text())
    cards = data['cards']
    moves = latest(cards)
    peak, _ = replay(cards, moves)
    print('peak', peak, 'moves', len(moves))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(dict(**data, order=moves)) + '\n')
    elif 'order' in data:
        assert data['order'] == moves

