"""把一帧帧识别结果拼成完整局面，并记住关卡布局。

屏幕上只看得到最上面一两层。每点掉一张、露出新的牌，就把它的位置记下来；
如果同一关重开后布局不变，下一局一开始就知道下面还藏着哪些位置。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from solver import Situation, Tile
from vision import TILE, Dim, Eye, Face, Frame, near

MAX_KINDS = 40  # 和求解器的上限一致


def overlap(a, b) -> bool:
    return abs(a[0] - b[0]) < TILE and abs(a[1] - b[1]) < TILE


@dataclass(eq=False)
class Spot:
    """布局里的一张牌。level 越大埋得越深。"""

    x: int
    y: int
    level: int = 1
    gone: bool = False
    kind: int = -1  # 这一局里露出来过的图案。撤回会把它重新压住，之后就靠这里记着


@dataclass
class Pick:
    """刚点进槽里、还没消掉的一张。撤回就是把它放回原处。"""

    kind: int
    spot: Spot | None = None  # 在牌堆里的位置；None = 是点回来的移出牌
    cover: tuple[Face, int] | None = None  # 点回移出牌时，它原来盖着的那张


@dataclass
class Layout:
    """一关的布局。opening 是开局时所有亮牌的位置，用来认出是不是同一关。"""

    opening: list[tuple[int, int]]
    spots: list[Spot] = field(default_factory=list)
    complete: bool = False  # 打通过一次，牌数就完全确定了

    def reset(self) -> None:
        for s in self.spots:
            s.gone, s.kind = False, -1

    def find(self, x: int, y: int) -> Spot | None:
        """这个位置最上面、还没拿走的一张。"""
        here = [s for s in self.spots if (s.x, s.y) == (x, y) and not s.gone]
        return min(here, key=lambda s: s.level, default=None)

    def add_bright(self, x: int, y: int) -> Spot:
        """新露出来的亮牌：之前拿走的、和它重叠的牌都压在它上面。"""
        above = [s.level for s in self.spots if s.gone and overlap((s.x, s.y), (x, y))]
        me = Spot(x, y, 1 + max(above, default=0))
        self.spots.append(me)
        self._sink(me)
        return me

    def _sink(self, top: Spot, was: int = 0, above: tuple[Spot, ...] = ()) -> None:
        """top 压着的、还在场上的牌必须比它深。was：top 原来有多深，比那更深的才在它下面；above：一路压下来的牌。"""
        for s in self.spots:
            if not s.gone and was < s.level <= top.level and s is not top and s not in above and overlap((s.x, s.y), (top.x, top.y)):
                old, s.level = s.level, top.level + 1
                self._sink(s, old, (*above, top))

    def add_dim(self, x: int, y: int) -> None:
        """看得见但还被压着的牌，在一局结束时也记下来。"""
        if self.find(x, y) is None:
            above = [s.level for s in self.spots if not s.gone and overlap((s.x, s.y), (x, y))]
            self.spots.append(Spot(x, y, 1 + max(above, default=0)))

    def same_level(self, opening: list[tuple[int, int]]) -> bool:
        a, b = set(self.opening), set(opening)
        return len(a & b) >= 0.92 * max(len(a | b), 1)


class Shelf:
    """保存过的布局，一关一个 JSON 文件。"""

    def __init__(self, folder: Path):
        self.folder = folder

    def match(self, opening: list[tuple[int, int]]) -> tuple[Layout, Path] | None:
        for p in sorted(self.folder.glob("*.json"), reverse=True):
            try:
                d = json.loads(p.read_text())
                lay = Layout([tuple(o) for o in d["opening"]], [Spot(*s) for s in d["spots"]], d.get("complete", False))
            except (ValueError, KeyError, TypeError):
                continue  # 损坏的文件跳过，不影响游玩
            if lay.same_level(opening):
                return lay, p
        return None

    def save(self, lay: Layout, path: Path) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        d = {"opening": lay.opening, "spots": [[s.x, s.y, s.level] for s in lay.spots], "complete": lay.complete}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(path)


class World:
    """一局游戏的当前状态。"""

    last: Pick | None = None
    held: Spot | None = None  # 刚撤回的那张：下一步先不选它，不然等于白用
    mind: tuple[str, ...] = ()  # 上一步推断出的下面的结构，交给求解器接着想
    mixed = False  # 这一局洗过牌

    def __init__(self, layout: Layout, total: int | None = None):
        self.layout = layout
        self.total = total  # 已知总牌数；None = 不知道，由求解器推算
        self.bar: list[int] = []
        self.cleared: dict[int, int] = {}
        self.taken = 0  # 从牌堆拿走的张数
        self.conflicts = 0  # 布局记录和画面对不上的次数
        self.buried: list[tuple[Face, int]] = []  # 移出后又被新移出的牌盖住的：(盖住它的位置, 图案)

    # ---- 每帧更新 ----
    def see(self, eye: Eye, frame: Frame) -> None:
        """把新露出来的亮牌补进布局。"""
        for f in frame.faces:
            x, y = eye.cell(f)
            s = self.layout.find(x, y)
            if s is None:
                s = self.layout.add_bright(x, y)
            else:
                # 记录说上面还压着牌，但它其实已经能点：以画面为准
                wrong = [o for o in self.layout.spots if not o.gone and o is not s and o.level < s.level and overlap((o.x, o.y), (x, y))]
                for o in wrong:
                    o.gone = True
                self.conflicts += bool(wrong)
            s.kind = f.kind
        # 记录里没有东西压着、画面上却看不到的牌：记录有误，删掉
        bright = {eye.cell(f) for f in frame.faces}
        live = [s for s in self.layout.spots if not s.gone]
        ghosts = [s for s in live if (s.x, s.y) not in bright and not any(o.level < s.level and overlap((o.x, o.y), (s.x, s.y)) for o in live)]
        if ghosts:
            self.layout.spots = [s for s in self.layout.spots if s not in ghosts]
            self.layout.complete = False
            self.conflicts += 1
        if self.conflicts > 3:
            # 开局一样、下面却不一样：这份记录不能用了，只留看得见的重新记
            self.layout.spots = [s for s in self.layout.spots if s.gone or (s.x, s.y) in bright]
            self.layout.complete, self.conflicts = False, 0

    def take(self, x: int, y: int, kind: int) -> None:
        s = self.layout.find(x, y) or self.layout.add_bright(x, y)  # 连着点的时候，刚露出来就拿走的还没记过
        s.gone, s.kind = True, kind
        self.taken += 1
        self.enter(Pick(kind, s), kind)

    def take_back(self, f: Face) -> None:
        """点回一张移出的牌；它盖着的那张会重新露出来。"""
        cover = None
        for k in range(len(self.buried) - 1, -1, -1):
            if near(self.buried[k][0], f):
                cover = self.buried.pop(k)
                break
        self.enter(Pick(f.kind, cover=cover), f.kind)

    def enter(self, pick: Pick | None, kind: int) -> None:
        self.last, self.held = pick, None
        if self.bar.count(kind) == 2:
            self.cleared[kind] = self.cleared.get(kind, 0) + 3
            self.last = None  # 消掉了，撤不回来

    # ---- 用户用了道具 ----
    def undone(self) -> list[int] | None:
        """现在撤回的话，槽里会剩下什么。None = 没有能撤回的牌。"""
        if not self.last or self.last.kind not in self.bar:
            return None
        at = len(self.bar) - 1 - self.bar[::-1].index(self.last.kind)
        return self.bar[:at] + self.bar[at + 1 :]

    def undo(self) -> None:
        """撤回：刚点的那张放回原处。它底下露出来过的牌又被压住，但图案还记得。"""
        if self.last.spot:
            self.last.spot.gone = False
            self.taken -= 1
            self.held = self.last.spot
        elif self.last.cover:
            self.buried.append(self.last.cover)
        self.last = None

    def moved_out(self) -> None:
        """移出：槽里最左边三张放到一旁，刚点的那张可能就在里面，不能再撤回。"""
        self.last = self.held = None

    def shuffled(self) -> None:
        """洗牌：位置不变，图案全变了，以前记得的都不算数。"""
        self.held, self.mixed = None, True
        for s in self.layout.spots:
            if not s.gone:
                s.kind = -1

    # ---- 交给求解器 ----
    def situation(self, eye: Eye, frame: Frame, dims: list[Dim], piles: dict[tuple[int, int], int], moves: int, shuffles: int, undos: int = 0) -> tuple[Situation, list]:
        """返回 (局面, 能点的牌)。局面里的前几张就是这些能点的牌，顺序一致。

        移出的牌只记图案和张数；要是它盖着另一张移出的牌，就当成远处的一小摞，才能表达压盖关系。
        拿走的牌、认不出的暗牌也一起交给求解器：不知道布局时，要靠它们推算下面的结构。
        """
        tiles, faces, seen = [], [], set()
        for f in frame.faces:
            x, y = eye.cell(f)
            tiles.append(Tile(x, y, 1000, f.kind, piles.get((x, y), 0)))
            faces.append(f)
            seen.add((x, y))
        out, stacks = [0] * MAX_KINDS, []
        for f in frame.loose:
            under = [k for top, k in self.buried if near(top, f)]
            if under:
                stacks.append((1000 + 16 * len(stacks), under))
                tiles.append(Tile(stacks[-1][0], 0, 2000, f.kind, -1))
                faces.append(f)
            else:
                out[f.kind] += 1
        for x, under in stacks:
            tiles += [Tile(x, 0, 2000 - d, k, -1, lit=False) for d, k in enumerate(reversed(under), 1)]
        shown = {(x, y) for x, y in seen}
        for d in dims:
            spot = self.layout.find(d.col, d.row) if d.kind < 0 else None
            tiles.append(Tile(d.col, d.row, 900 - d.depth, spot.kind if spot else d.kind, lit=False))
            shown.add((d.col, d.row))
        # 记录里有、现在看不见的牌：排在所有看得见的牌下面
        used = set(shown)
        for s in sorted(self.layout.spots, key=lambda s: s.level):
            if s.gone:
                continue
            if (s.x, s.y) in used:
                used.discard((s.x, s.y))  # 就是眼前这张
                continue
            tiles.append(Tile(s.x, s.y, -s.level, s.kind, lit=False))
        # 盲堆里的牌如果已经记录在布局里，就不用再按边数补；还差的几张都在记录过的最深一张下面
        known = {(s.x, s.y) for s in self.layout.spots if not s.gone}
        for t in tiles[: len(faces)]:
            if t.pile > 0:
                off = lambda o: abs(o.x - t.x) + abs(o.y - t.y)
                under = [o for o in tiles[len(faces) :] if (o.x, o.y) in known and (o.x == t.x or o.y == t.y) and 0 < off(o) <= t.pile]
                if under:
                    max(under, key=off).pile, t.pile = max(0, t.pile - len(under)), 0
        kinds = max(len(eye.album.kinds), 1)
        hidden, full = self._hidden(tiles, out, bool(eye.fog))
        if full:
            kinds = max(kinds, 15)
        out = out[:kinds]
        cleared = [self.cleared.get(k, 0) for k in range(kinds)]
        gone = [s for s in self.layout.spots if s.gone]
        past = [(s.x, s.y, 3000 - s.level, s.kind if s.kind < kinds else -1) for s in gone]
        # 能撤回的只有从牌堆里刚拿的那张；移出的牌点回来再撤回会放到哪里，没见过实机，不建议
        last = next((i for i, s in enumerate(gone) if self.last and s is self.last.spot), -1) if self.undone() is not None else -1
        held = next((i for i, t in enumerate(tiles[: len(faces)]) if self.held and (t.x, t.y) == (self.held.x, self.held.y)), -1)
        items = dict(moves=moves, shuffles=shuffles, undos=undos, last=last, last_kind=self.last.kind if last >= 0 else -1, held=held)
        return Situation(tiles, list(self.bar), kinds, cleared, out, hidden, past=past, fog=list(eye.fog), mind=list(self.mind), mixed=self.mixed, **items), faces

    def _hidden(self, tiles: list[Tile], out: list[int], fog: bool) -> tuple[int, bool]:
        """还有多少张完全看不见的牌，-1 = 不知道。返回 (张数, 是不是几百张的大关)。"""
        piles = sum(max(0, t.pile) for t in tiles)
        blank = sum(t.kind < 0 for t in tiles) + piles
        present = sum(t.x < 1000 for t in tiles) + piles  # 移出的牌已经算在 taken 里
        big = max(present + self.taken, self.total or 0) >= 40
        if self.total is not None and self.total > present + self.taken:
            # 表面刚好都是整组，底下仍可能另有整组。已知总数优先于这条启发式和旧布局。
            return self.total - present - self.taken, big
        if self.layout.complete:
            return 0, big
        # 每种图案的总数都是 3 的倍数。没有其他线索时，用缺口估计还藏着几张。
        count: dict[int, int] = {}
        for k in [*(t.kind for t in tiles if t.kind >= 0), *self.bar, *(k for k, n in enumerate(out) for _ in range(n))]:
            count[k] = count.get(k, 0) + 1
        need = sum(-n % 3 for n in count.values())
        if need == 0 and blank == 0 and not fog:
            return 0, big
        if big and not self.total:
            return -1, big
        return max(need - blank, (self.total or 0) - present - self.taken, 0), big
