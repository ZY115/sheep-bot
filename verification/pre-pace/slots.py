"""槽里的动画：一张牌点下去多久落进槽里；凑齐的三张在消失之前，还占不占格子。

占的话，得等它们消失才能接着点，这是整局里等得最久的地方；不占的话，等第三张落定就行。游戏到底怎么算，只能看出来：
凑齐之后马上点的下一张，如果落在那三张的后面，就是还占着；如果后面一直空着，就是已经让出来了。
“空着”也可能是动画太花、没看清，所以还要看三张左边紧挨着的那张：它一直看得清，“空着”才算数。
边打边看，记在 layouts/motion.json 里。看够了次数、又没有一次相反的，才按“不占”来打（hold）。看错了会输，所以宁可多等。
"""

from __future__ import annotations

import json
from pathlib import Path


def middle(v) -> float | None:
    v = sorted(v)
    return v[len(v) // 2] if v else None


class Slots:
    ENOUGH = 5  # 至少看到这么多次

    def __init__(self, file: Path | None = None):
        self.file = file
        self.fly: list[float] = []  # 点下去多久落进槽里
        self.fade: list[float] = []  # 三张都落定以后多久看不见
        self.kept = self.freed = 0  # 消失之前还占着格子、已经让出来了，各看到几次
        self.clear = self.dim = 0  # 三张正在消失的时候，左边紧挨着的那张看得清、看不清，各几次
        self.gaps: list[int] = []  # 槽里相邻两张隔多少像素
        self.left = 1e9  # 第一格的 x
        self.rows: list[tuple[float, list]] = []  # 每一眼：(时间, 槽里的牌 [x, 图案])
        self.hits: list[tuple[float, int, list[int]]] = []  # 每一下：(时间, 图案, 点之前槽里有什么)
        if file and file.exists():
            try:
                old = json.loads(file.read_text())
                self.fly, self.fade = [float(v) for v in old["fly"]], [float(v) for v in old["fade"]]
                self.kept, self.freed, self.clear, self.dim = (int(old[k]) for k in ("kept", "freed", "clear", "dim"))
            except (ValueError, KeyError, TypeError):  # 坏了就当没有
                pass

    def save(self) -> None:
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            counts = {"kept": self.kept, "freed": self.freed, "clear": self.clear, "dim": self.dim}
            self.file.write_text(json.dumps({**counts, "fly": [round(v, 3) for v in self.fly[-60:]], "fade": [round(v, 3) for v in self.fade[-60:]]}))

    @property
    def hold(self) -> float | None:
        """凑齐的三张，从点下去算起占多久。None = 一直占到看见它们消失。"""
        if self.kept or self.freed < self.ENOUGH or self.clear < self.ENOUGH or 10 * self.dim > self.clear or len(self.fly) < 8:
            return None
        return sorted(self.fly)[int(0.9 * len(self.fly))] + 0.1

    def distrust(self) -> None:
        """槽满了、输了，程序却没料到。要是正按“不占”来打，多半是看错了，以后都等它们消失。"""
        if self.hold:
            self.kept += 1
            self.save()

    def look(self, now: float, row: list) -> None:
        self.rows.append((now, row))
        self.gaps = (self.gaps + [round(b[0] - a[0]) for a, b in zip(row, row[1:])])[-400:]
        self.left = min([self.left, *(x for x, _ in row)])

    def again(self, now: float) -> None:
        """这一眼和上一眼一模一样。"""
        if self.rows:
            self.rows.append((now, self.rows[-1][1]))

    def click(self, now: float, kind: int, had: list[int]) -> None:
        self.hits.append((now, kind, list(had)))

    def judge(self) -> None:
        """槽里全停稳了：把上次停稳以后的这一段看完，累计进来。"""
        rows, hits, self.rows, self.hits = self.rows, self.hits, [], []
        pitch = middle(self.gaps)
        if not pitch or pitch <= 0:
            return
        slots = [(t, {round((x - self.left) / pitch): k for x, k in row}) for t, row in rows]
        land: list[int | None] = []  # 每一下是在第几眼落定的：槽里这种图案多了一张。None = 没点上
        for t0, kind, had in hits:
            want = had.count(kind) + 1
            land.append(next((n for n, (t, s) in enumerate(slots) if t0 < t < t0 + 2 and sum(k == kind for k in s.values()) >= want), None))
        full = {i: slots[n][0] for i, (n, (_, kind, had)) in enumerate(zip(land, hits)) if n is not None and had.count(kind) == 2}  # 凑齐三张的那几下：什么时候落定的
        gone = {i: next((t for t, s in slots if at < t < at + 3 and hits[i][1] not in s.values()), None) for i, at in full.items()}  # 又是什么时候消失的
        self.fade = [*self.fade, *(gone[i] - at for i, at in full.items() if gone[i])][-200:]
        clean = lambda i: not any(hits[j][0] < hits[i][0] < (gone[j] or full[j] + 3) for j in full)  # 点的时候，前面没有凑齐了还没消失的
        for i, n in enumerate(land):  # 被那三张盖着的话，看见得晚；隔了好一会儿才看一眼的，量不准。都不算
            if n and clean(i) and slots[n][0] - slots[n - 1][0] < 0.12:
                self.fly = [*self.fly, slots[n][0] - hits[i][0]][-200:]
        if not self.fly:
            return
        slow = sorted(self.fly)[int(0.9 * len(self.fly))] + 0.1  # 过了这么久，肯定落定了
        for i in full:
            if not gone[i] or not clean(i):
                continue
            kind, had = hits[i][1:]
            left = had[: had.index(kind)]
            if left and not any(t < gone[i] and k in left for t, k, _ in hits[i + 1 :]):  # 正有牌插到左边来的话，本来就会空着一格
                near = [s.get(min(x for x, k in s.items() if k == kind) - 1, -1) >= 0 for t, s in slots if full[i] < t < gone[i]]
                if near:
                    ok = sum(near) >= 0.8 * len(near)
                    self.clear, self.dim = self.clear + ok, self.dim + (not ok)
            for j in range(i + 1, len(hits)):
                t1, new, row = hits[j]
                if t1 > gone[i] - slow:  # 太晚了，落下来的时候三张已经不见了
                    break
                if new == kind or new in had or new in row or land[j] is None:  # 槽里本来就有一样的，分不清是哪张；或者这一下没点上
                    continue
                miss = land[i + 1 : j].count(None)  # row 是照“每一下都点上了”算的
                later = [(t, k, n is not None) for (t, k, _), n in zip(hits[j + 1 :], land[j + 1 :])]
                seen = [self.where(s, kind, new, row, later, t, slow, miss) for t, s in slots if t1 + slow < t < gone[i]]
                if True in seen and False not in seen:
                    self.kept += 1
                elif seen.count(False) >= 2 and True not in seen:
                    self.freed += 1
                break

    @staticmethod
    def where(s: dict, kind: int, new: int, row: list, later: list, t: float, slow: float, miss: int) -> bool | None:
        """kind 那三张还看得见的时候，刚点的 new 落在哪里：True = 三张还占着格子，False = 让出来了，None = 看不出来。

        让出来了的话，它前面只有 row 这几张；还占着就多三张。再后来点的牌会插到它前面，把它往后挤。
        """
        at = [x for x, k in s.items() if k == new]
        if not at:
            return None if any(x > max(x for x, k in s.items() if k == kind) for x in s) else False
        push = [(t2, ok) for t2, k, ok in later if t2 < t and k in (new, *row)]
        free, full = len(row) + len(push), len(row) + 3 + sum(ok and t2 + slow < t for t2, ok in push) - miss
        if free >= full:
            return None
        return True if min(at) >= full else False if max(at) <= free else None
