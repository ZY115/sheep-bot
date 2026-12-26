"""识别：不同缩放、亮度、压缩噪声下，亮牌必须全对，暗牌不能认错。"""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import mirror
from fakegame import REAL, Art, FakePhone, Look, daily_shape, deal, modern_shape
from vision import Eye, Face, Frame, near

SEEN = 0.4  # 露出这么多才要求认出图案


def phone(seed: int, **kw) -> FakePhone:
    r = random.Random(seed)
    look = dict(jpeg=r.choice([75, 85, 95]), dim=r.uniform(0.45, 0.7), unit=r.uniform(8.6, 10.2), left=70 + r.uniform(0, 20))
    return FakePhone(deal(modern_shape(random.Random(seed)), seed=seed), Look(**look | kw), seed=seed)


def offset(ph, eye):
    """识别器的网格原点和仿真关卡原点差多少个单位。"""
    g = eye.grid
    return round((g.x0 - g.margin - ph.look.left) / g.unit), round((g.y0 - g.margin - ph.look.top) / g.unit)


def truth(ph):
    """每张没拿走的牌：(位置, 图案, 是否亮, 露出比例)。"""
    for i, t in enumerate(ph.tiles):
        if t["where"] != "board":
            continue
        m = np.ones((8, 8), bool)
        for o in ph.tiles:
            if o["where"] == "board" and o["z"] > t["z"]:
                x, y = o["x"] - t["x"], o["y"] - t["y"]
                if abs(x) < 8 and abs(y) < 8:
                    m[max(0, y) : 8 + min(0, y), max(0, x) : 8 + min(0, x)] = False
        yield (t["x"], t["y"]), t["t"], not ph.covered(i), m.mean()


def check_board(ph, ghosts=0):
    img, eye = ph.capture(), Eye()
    frame = eye.look(img)
    ox, oy = offset(ph, eye)
    assert abs(eye.grid.unit - ph.look.unit) < 0.01 * ph.look.unit

    real = list(truth(ph))
    free = {p: k for p, k, bright, _ in real if bright}
    got = {(c + ox, r + oy): f.kind for f in frame.faces for c, r in [eye.cell(f)]}
    assert got.keys() == free.keys()
    # 编号是程序自己起的，只要求和真实图案一一对应
    pairs = {(got[p], free[p]) for p in free}
    assert len({a for a, _ in pairs}) == len({b for _, b in pairs}) == len(pairs)
    name = {b: a for a, b in pairs}

    dims, _ = eye.below(img, frame)
    top = {}
    for p, k, bright, seen in real:
        if not bright:
            top.setdefault(p, []).append((k, seen))
    right = wrong = phantom = 0
    for d in dims:
        here = top.get((d.col + ox, d.row + oy))
        if not here:
            phantom += 1
        elif d.kind >= 0:
            ok = any(name.get(k) == d.kind for k, _ in here)
            right, wrong = right + ok, wrong + (not ok)
    need = sum(1 for v in top.values() if any(seen >= SEEN and k in name for k, seen in v))
    assert wrong == 0
    assert phantom <= ghosts
    assert right >= 0.8 * need


@pytest.mark.parametrize("seed", range(8))
def test_opening(seed):
    check_board(phone(seed))


@pytest.mark.parametrize("taken", [0, 40, 100])
def test_reports_dark_tiles_it_cannot_read(taken):
    """露出太少、认不出位置的暗牌，也要知道那里有牌：四分之一张为单位，漏报和误报都不能多。"""
    shape = daily_shape(random.Random(taken))
    ph, rng = FakePhone(deal(shape, seed=taken), Look(unit=9.3, left=78.0, jpeg=85), seed=taken), random.Random(taken)
    eye = Eye()
    eye.look(ph.capture())
    ox, oy = offset(ph, eye)
    for _ in range(taken):
        free = [i for i, t in enumerate(ph.tiles) if t["where"] == "board" and not ph.covered(i)]
        ph.tiles[rng.choice(free)]["where"] = "gone"
    img = ph.capture()
    dims, _ = eye.below(img, eye.look(img))
    read = {(d.col + ox, d.row + oy) for d in dims}
    top = {}  # 每个小格最上面是哪张牌
    for i, t in enumerate(ph.tiles):
        if t["where"] == "board":
            for c in ((t["x"] + a, t["y"] + b) for a in range(8) for b in range(8)):
                if c not in top or ph.tiles[top[c]]["z"] < t["z"]:
                    top[c] = i

    def dark(q):  # 这一格是不是整块露着一张没认出来的暗牌
        owner = {top.get((q[0] + a, q[1] + b)) for a in range(4) for b in range(4)}
        i = owner.pop()
        return not owner and i is not None and ph.covered(i) and (ph.tiles[i]["x"], ph.tiles[i]["y"]) not in read

    board = [t for t in ph.tiles if t["where"] == "board" and t["y"] < 49]  # 盲堆另外按边数
    want = {q for t in board for a in (0, 4) for b in (0, 4) if dark(q := (t["x"] + a, t["y"] + b))}
    got = {(c + ox, r + oy) for c, r in eye.fog}
    assert len(want - got) <= 1 + 0.1 * len(want)
    assert sum(not dark(q) for q in got) <= 1 + 0.1 * len(want)


@pytest.mark.parametrize("seed", range(6))
def test_artwork_may_differ(seed):
    """牌的画法只在网上的截图里量过，手机上可能有出入，所以每一项都随机改动。"""
    r = random.Random(seed)

    def near_(colour, d):
        return tuple(int(min(255, max(0, v + r.uniform(-d, d)))) for v in colour)

    line, ink, veil = r.uniform(0.02, 0.045), r.uniform(0, 45), r.uniform(0, 70)
    art = Art(
        line=line, face=1.005 - 2 * line, lip=r.uniform(0.05, 0.12), radius=r.uniform(0.05, 0.18), icon=r.uniform(0.66, 0.86),
        cream=near_((248, 252, 222), 7), edge=near_((25 + ink, 32 + ink, 6 + ink), 8), lips=(near_((110, 138, 48), 25), near_((130, 168, 75), 25)),
        fade=r.uniform(0, 0.1), tint=tuple(r.uniform(0.92, 1.07) for _ in range(3)), veil=near_((veil, veil, veil), 15),
    )  # fmt: skip
    ph = phone(seed, art=art, dim=r.uniform(0.42, 0.74), jpeg=r.randint(60, 95), background=near_((200, 248, 150), 14))
    check_board(ph)


def test_blind_pile_is_counted():
    counts = []
    for seed in range(6):
        ph = phone(seed)
        img, eye = ph.capture(), Eye()
        frame = eye.look(img)
        ox, oy = offset(ph, eye)
        for x in (24, 32):
            column = sorted(t["y"] for t in ph.tiles if t["x"] == x and t["y"] >= 53)
            face = next(f for f in frame.faces if eye.cell(f) == (x - ox, column[-1] - oy))
            counts.append((eye.pile(img, face)[0], len(column) - 1))
    assert sum(a == b for a, b in counts) >= len(counts) - 1, counts


def test_unknown_face_is_not_learned_during_animation():
    ph = phone(3)
    eye = Eye()
    eye.look(ph.capture())
    before = len(eye.album.kinds)
    other = phone(3, icons=tuple(reversed(Look().icons)))
    eye.album.kinds = eye.album.kinds[:2]
    eye.album.count = eye.album.count[:2]
    frame = eye.look(other.capture(), learn=False)
    assert len(eye.album.kinds) == 2 < before
    assert any(f.kind == -1 for f in frame.faces)


def test_blank_screen():
    eye = Eye()
    frame = eye.look(np.full((1738, 792, 3), 40, np.uint8))
    assert isinstance(frame, Frame) and not frame.faces and eye.grid is None
    assert eye.below(np.zeros((1738, 792, 3), np.uint8), frame) == ([], {})


@pytest.mark.parametrize("unit", [8.6, 8.83, 9.1, 9.5, 10.1])
def test_white_buttons_are_not_mistaken_for_tiles(unit):
    for x in (60, 200, 320, 470, 610):
        ph = phone(1, unit=unit, left=80, buttons=((x, 1540), (x + 0.4, 1625.5)))
        img, eye = ph.capture(), Eye()
        frame = eye.sort_out(img, eye.look(img))
        assert not frame.loose and all(f.y < 1500 for f in frame.faces)
        assert len(frame.faces) == sum(bright for _, _, bright, _ in truth(ph))
        assert all(any(near(f, Face(x, y, 60, 60)) for f in eye.fixed) for x, y in ph.look.buttons)


def test_first_level_on_a_real_phone():
    """真机第一关的截图：牌都不挨着，第三排下面的牌只露出一条边。"""
    img, eye = mirror.load(Path(__file__).parent / "data" / "level1.png"), Eye()
    frame = eye.sort_out(img, eye.look(img))
    grass, corn, carrot = range(3)
    want = {(0, 0): grass, (12, 0): grass, (24, 0): grass, (0, 16): corn, (12, 16): corn, (24, 16): corn, (0, 29): grass, (12, 29): grass, (24, 29): carrot}
    got = {eye.cell(f): f.kind for f in frame.faces}
    name = {got[p]: k for p, k in want.items() if p in got}
    assert {p: name[k] for p, k in got.items()} == want and len(name) == 3 and not frame.loose and not frame.bar
    assert abs(eye.grid.unit - 11.33) < 0.05
    dims, piles = eye.below(img, frame)
    assert {(d.col, d.row): name[d.kind] for d in dims} == {(0, -4): carrot, (12, -4): carrot, (24, -4): carrot, (0, 12): carrot, (12, 12): grass, (24, 12): corn}
    assert piles == {(0, 29): 1, (12, 29): 1, (24, 29): 1}


def test_second_level_on_a_real_phone():
    """真机第二关的截图：12 种图案，两摞盲堆各压着 9 张；还有一张没见过的刷子，只露出上半截。"""
    img, eye = mirror.load(Path(__file__).parent / "data" / "level2.png"), Eye()
    frame = eye.sort_out(img, eye.look(img))
    want = {
        "叉子": [(24, 0), (24, 16), (24, 32)],
        "木桩": [(39, 0)],
        "营火": [(8, 0), (4, 20), (44, 20), (8, 40), (40, 40)],
        "毛线": [(24, 8), (12, 20), (36, 20), (24, 24), (24, 40), (24, 48), (24, 56), (24, 64)],
        "玉米": [(12, 12), (36, 12), (40, 32), (40, 48), (8, 64)],
        "稻草": [(0, 36)],
        "青草": [(48, 36)],
        "胡萝卜": [(8, 48), (40, 56)],
        "奶瓶": [(0, 52)],
        "手套": [(48, 52)],
        "水桶": [(8, 56)],
        "白菜": [(39, 64)],
    }
    got = {eye.cell(f): f.kind for f in frame.faces}
    name = {got[p]: k for k, ps in want.items() for p in ps if p in got}
    assert {p: name[k] for p, k in got.items()} == {p: k for k, ps in want.items() for p in ps}
    assert len(name) == len(set(got.values())) == 12 and not frame.loose and not frame.bar
    assert abs(eye.grid.unit - 11.33) < 0.05 and eye.album.closest() < 0.8

    under = {
        "叉子": [(28, 4), (8, 8), (28, 20), (28, 36)],
        "营火": [(16, 8), (28, 28), (32, 40)],
        "毛线": [(20, 12), (28, 12), (20, 20), (20, 44), (20, 52), (28, 52), (20, 60)],
        "玉米": [(20, 4), (40, 24), (20, 28), (28, 44), (16, 48), (28, 60)],
        "稻草": [(0, 32)],
        "青草": [(0, 40), (48, 40), (0, 56)],
        "胡萝卜": [(16, 0), (32, 8), (8, 16), (8, 24), (16, 24), (16, 40)],
        "奶瓶": [(20, 36), (48, 56)],
        "手套": [(48, 32)],
        "水桶": [(40, 8), (40, 16), (32, 32), (32, 48), (16, 56), (32, 56), (16, 64)],
        "白菜": [(0, 48)],
        "?": [(48, 48)],
    }
    dims, piles = eye.below(img, frame)
    seen = {(d.col, d.row): name.get(d.kind, "?") for d in dims}
    assert seen.pop((32, 24), "胡萝卜") == "胡萝卜"  # 只露出右下角，认不出来就记在 fog 里
    assert seen == {p: k for k, ps in under.items() for p in ps}
    assert piles == {(39, 0): 9, (39, 64): 9}


@pytest.mark.parametrize("rows", [(0, 16, 29), (0, 15, 30), (2, 19, 33), (0, 13, 27)])
def test_sparse_level_without_neighbours(rows):
    shape = [p for y, up in zip(rows, (4, 4, 1)) for x in (16, 28, 40) for p in ((x, y - up, 1), (x, y, 2))]
    ph = FakePhone(deal(shape, kinds=3, seed=rows[1]), replace(REAL, top=500.0))
    img, eye = ph.capture(), Eye()
    frame = eye.sort_out(img, eye.look(img))
    ox, oy = offset(ph, eye)
    kind = {(x, y): t for x, y, z, t in ((t["x"], t["y"], t["z"], t["t"]) for t in ph.tiles) if z == 2}
    got = {(c + ox, r + oy): f.kind for f in frame.faces for c, r in [eye.cell(f)]}
    assert got.keys() == kind.keys() and len({(got[p], kind[p]) for p in kind}) == len(set(kind.values()))
    dims, piles = eye.below(img, frame)
    assert {(d.col + ox, d.row + oy) for d in dims} == {(x, y - 4) for x in (16, 28, 40) for y in rows[:2]}
    assert {(c + ox, r + oy): n for (c, r), n in piles.items()} == {(x, rows[2]): 1 for x in (16, 28, 40)}


@pytest.mark.parametrize("shape", [modern_shape, daily_shape])
@pytest.mark.parametrize("seed", range(4))
def test_opening_drawn_like_the_real_phone(shape, seed):
    # 极少数时候，直的柄只露出一小截，会被认成错开半张的另一张牌
    check_board(FakePhone(deal(shape(random.Random(seed)), seed=seed), REAL, seed=seed), ghosts=1)
