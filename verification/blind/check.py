"""独立的单步枚举验证。只依据牌的中心和实际点击先后建立遮挡，忽略重建的层号。"""
from collections import Counter
from pathlib import Path
import json
import sys


def verify(data, limit=1500000):
    cards, order = data['cards'], data['order']
    assert sorted(order) == [c[0] for c in cards]
    path_ids = {r[0]: i for i, r in enumerate(cards)}
    actual = [path_ids[m] for m in order]
    n = len(cards)
    blockers = [0]*n
    group = Counter()
    for i, (_, x, y, k, _) in enumerate(cards):
        for j, (_, u, v, _, _) in enumerate(cards[:i]):
            if max(abs(x-u), abs(y-v)) < 8:
                blockers[i] |= 1 << j
        group[k] |= 1 << i
    shapes = [group[c[3]] for c in cards]
    done, size, peak = 0, 0, 0
    for i in actual:
        bit = 1 << i
        assert not done & bit and not blockers[i] & ~done
        done |= bit
        size += 1 if (done & shapes[i]).bit_count() % 3 else -2
        assert 0 <= size <= 6
        peak = max(size, peak)
    assert done == (1 << n) - 1 and size == 0
    split = next((i for i, j in enumerate(actual) if i != j), n)
    print(f'{n} 张全部验过，最大占槽 {peak}。实战共同前缀 {split} 步。')
    if split == n:
        return
    used = (1 << split) - 1
    initial = sum((used & mask).bit_count() % 3 for mask in group.values())
    cache = {}

    def max_taps(mask, fill):
        if mask in cache:
            return cache[mask]
        if len(cache) > limit:
            raise TimeoutError('超过状态上限，未判定')
        best = 0
        rem = (1 << n) - 1 - mask
        while rem:
            bit = rem & -rem
            rem -= bit
            i = bit.bit_length() - 1
            if blockers[i] & ~mask:
                continue
            new = fill + (1 if (mask & shapes[i]).bit_count() % 3 != 2 else -2)
            if new < 7:
                best = max(best, 1 + max_taps(mask | bit, new))
                if best == n - mask.bit_count():
                    break
        cache[mask] = best
        return best

    def branch(i):
        assert blockers[i] & ~used == 0
        slots = initial + (1 if (used & shapes[i]).bit_count() % 3 != 2 else -2)
        return 0 if slots == 7 else 1 + max_taps(used | (1 << i), slots)

    count = branch(split)
    print(f'沿用实战下一手，遍历 {len(cache)} 个状态，最多再走 {count} 步（含这手），还需 {n-split} 步。')
    assert count < n - split
    return split, count, len(cache)


if __name__ == '__main__':
    verify(json.loads(Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('round234.json')).read_text()))

