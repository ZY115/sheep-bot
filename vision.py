"""从一张截图里认出：哪些牌能点、哪些被压住、槽里有什么。

不预设图案：亮牌的图案第一次出现时自动存成模板，之后靠模板匹配辨认。
牌的位置换算成游戏自己的网格坐标（一张牌 8 个单位），这样前后两帧可以精确对应。

牌的画法（从真实截图量出来的，以牌宽为 1）：四周描边 0.03，米色牌面约 0.94 见方，牌面下面
还有约 0.09 的厚度边。厚度边伸到格子外面，会盖住正下方同一层牌的顶部，也可能反过来被它盖住。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import edges
import numpy as np

TILE = 8  # 一张牌宽 8 个单位
Q = 5  # 归一化画面里每个单位占几个像素
N = TILE * Q  # 模板边长
OVER = round(0.1 * N)  # 厚度边伸到格子外面多长
TOP = 7  # 模板最上面几行可能被别的牌的厚度边盖住
CORE = slice(TOP, 34), slice(6, 34)  # 比较图案时用的行和列，避开描边和顶部
INNER = slice(TOP + 2, 32), slice(8, 32)  # 一小块一小块比的时候，再往里两格：模糊的时候会沾到旁边两格
FIT = 2.35  # 方块的边缘至少要这么吻合（满分 3.3）。真实截图里的牌都在 2.4 以上，绝大多数在 2.8 以上
CUTS = tuple((v, v - 65) for v in (198, 207, 215, 223, 232))  # 牌面至少多亮：(红和绿, 蓝)。第一次看画面时选最合适的


@dataclass
class Grid:
    """像素和网格坐标的换算。(x0, y0) 是网格 (0, 0) 处牌面左上角的像素。"""

    x0: float
    y0: float
    unit: float
    face_w: float
    face_h: float

    def cell(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x0) / self.unit, (y - self.y0) / self.unit

    def pixel(self, col: float, row: float) -> tuple[float, float]:
        return self.x0 + col * self.unit, self.y0 + row * self.unit

    @property
    def margin(self) -> float:
        """牌面左上角到整张牌左上角的距离（描边宽度）。"""
        return (TILE * self.unit - self.face_w) / 2


@dataclass
class Face:
    """一张完整露出的亮牌（牌面的外接矩形，像素）。"""

    x: float
    y: float
    w: float
    h: float
    kind: int = -1
    whole: bool = True  # False = 顶部被上面那张牌的厚度边盖住了一点
    fit: float = 0.0  # 边缘有多吻合，满分 3.3
    sure: bool = True  # 图案认得准。认不准的，多半是游戏里的提示条之类的东西压住了一角

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


@dataclass
class Dim:
    """被压住但看得见一部分的牌，坐标是网格单位。"""

    col: int
    row: int
    kind: int  # -1 = 认得出有牌，认不出图案
    seen: float  # 露出的比例
    depth: int = 0  # 第几层，0 是最上面的暗牌


@dataclass
class Frame:
    faces: list[Face]  # 牌堆里的亮牌
    bar: list[Face]  # 槽里的牌，从左到右
    loose: list[Face] = field(default_factory=list)  # 不在网格上的亮牌（例如移出的牌）


def cream(img: np.ndarray, cut: tuple[int, int]) -> np.ndarray:
    """哪些像素是亮牌的米色牌面（0/1）。草地的红色分量低；图案旁边的蓝色分量会被视频压缩拉低，所以放宽。"""
    return cv2.inRange(img, (cut[0] + 1, cut[0] + 1, cut[1] + 1), (255, 255, 255)) & 1


def squares(mask: np.ndarray) -> list[Face]:
    """米色连通块里像牌面的。图案大的牌，牌面会被切碎而漏掉，所以只用来估计牌有多大。"""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    out = []
    for x, y, w, h, area in stats[1:n]:
        if mask.shape[1] * 0.05 < w < mask.shape[1] * 0.2 and 0.8 < w / h < 1.35 and area > 0.12 * w * h:
            sub, qx, qy = mask[y : y + h, x : x + w], slice(w // 4, w - w // 4), slice(h // 4, h - h // 4)
            if min(e.mean() for e in (sub[:2, qx], sub[-2:, qx], sub[qy, :2], sub[qy, -2:])) > 0.45:
                out.append(Face(float(x), float(y), float(w), float(h)))
    return out


def rings(total: np.ndarray, w: float, h: float, top: int = 0, bottom: int | None = None) -> list[Face]:
    """找出所有大小为 w×h 的牌面：左、右、下三条边的里侧是米色，外侧不是。total 是米色像素的积分图。

    只看边缘，图案再大也不影响。顶边可能被别的牌的厚度边盖住，不作要求。
    """
    w, h = round(w), round(h)
    x0, x1 = 4, total.shape[1] - 1 - w - 4
    y0, y1 = max(4, top), min(total.shape[0] - 1, bottom or 1 << 30) - h - 4
    if x1 <= x0 or y1 <= y0:
        return []
    a, b, c, d = round(0.2 * h), round(0.7 * h), round(0.12 * w), round(0.76 * w)
    # 每条边取 2 像素宽的一条，里外各离边缘 1 像素，这样牌的位置和大小有 1 像素误差也没关系
    left, right, low, up = (1, a, 2, b), (w - 3, a, 2, b), (c, h - 3, d, 2), (c, 1, d, 2)
    left_out, right_out, low_out, up_out = (-3, a, 2, b), (w + 1, a, 2, b), (c, h + 1, d, 2), (c, -3, d, 2)
    def part(strip):
        dx, dy, bw, bh = strip
        x, y = xs + dx, ys + dy
        return (total[y + bh, x + bw] - total[y, x + bw] - total[y + bh, x] + total[y, x]) / (bw * bh)

    pts = edges.candidates(total, w, h, y0, y1, a, b, c, d)
    if pts is not None:
        xs, ys = pts
    else:
        box = total[y0 + a : y1 + a + b, x0 + 1 : x1 + 3]
        # 先沿纵向差分一次，再横向差分。不要在每一帧都分配三个全屏中间数组。
        vertical = cv2.subtract(box[b:], box[:-b])
        first = cv2.subtract(vertical[:, 2:], vertical[:, :-2])
        spots = cv2.findNonZero(cv2.inRange(first, 0.6 * 2 * b, 1e9))
        if spots is None:
            return []
        xs, ys = spots.reshape(-1, 2).T + [[x0], [y0]]

        # 先排掉牌面内部。左外边和左内边只差四个像素，缓存里已经有了。
        for strip, inside in ((left_out, 0), (right, 1), (low, 1), (right_out, 0), (low_out, 0)):
            ok = part(strip) >= 0.6 if inside else part(strip) <= 0.45
            ys, xs = ys[ok], xs[ok]
    if not xs.size:
        return []
    seen = part(up)
    score = part(left) + part(right) + part(low) - part(left_out) - part(right_out) - part(low_out) + 0.3 * (seen - part(up_out))
    order, out = np.argsort(-score, kind="stable"), []
    order = order[score[order] >= FIT]
    while order.size:  # 牌面互不重叠，每次取最好的一个；旁边差不多好的位置取平均，得到更准的位置
        k = order[0]
        dx, dy = np.abs(xs[order] - xs[k]), np.abs(ys[order] - ys[k])
        tie = order[(dx <= 2) & (dy <= 2) & (score[order] > score[k] - 0.2)]
        out.append(Face(float(xs[tie].mean()), float(ys[tie].mean()), float(w), float(h), whole=bool(seen[k] >= 0.5), fit=float(score[k])))
        order = order[(dx >= 0.85 * w) | (dy >= 0.85 * h)]
    return out


def measure(img: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """第一次看画面时：牌面有多亮、多大。返回 (CUTS 里的一组, (宽, 高))。"""
    tried = []
    for cut in CUTS:
        mask = cream(img, cut)
        boxes = squares(mask)
        if len(boxes) < 3:
            continue
        w, h = np.array([f.w for f in boxes]), np.array([f.h for f in boxes])
        same = np.abs(w[:, None] - w[None]) <= 0.04 * w
        good = same[np.argmax(same.sum(axis=1))]
        wide = float(np.median(w[good]))
        # 有的牌顶部被盖住一点，所以高取偏大的那一群
        tall = next((v for v in sorted(h[good], reverse=True) if v < 1.2 * wide and (np.abs(h[good] - v) <= 2).sum() >= 2), np.median(h[good]))
        total, fit, size = cv2.integral(mask), 0.0, None
        for dw in (0, -1, 1):
            for dh in (0, -1, 1):
                found = rings(total, wide + dw, tall + dh)
                if len(found) > 3 and (v := sum(f.fit for f in found)) > 1.02 * fit:  # 至少要有 4 张牌
                    fit, size = v, (round(wide + dw), round(tall + dh))
        # 亮度正好在分界线附近的像素越少，牌面和草地分得越清楚
        vague = cream(img, (cut[0] - 8, cut[1] - 8)).mean() - cream(img, (cut[0] + 8, cut[1] + 8)).mean()
        if size:
            tried.append((fit, vague, cut, size))
    if not tried:
        return None
    best = max(t[0] for t in tried)
    return min((t for t in tried if t[0] > 0.8 * best), key=lambda t: t[1] + 0.3 * (1 - t[0] / best))[2:]


def small(img: np.ndarray | None) -> np.ndarray | None:
    """画面的缩略图，不要最上面写着时间、会弹通知的那一条。用来认“弹窗后面是不是还是那一局”。"""
    return None if img is None else np.array(img[len(img) // 8 :: 8, ::8])


def near(a: Face, b: Face, part: float = 0.25) -> bool:
    """两个方块基本在同一个位置。"""
    return abs(a.x - b.x) < part * a.w and abs(a.y - b.y) < part * a.h


def spread_unit(gaps: np.ndarray, w: float) -> float | None:
    """没有紧挨着的牌时（例如第一关），由牌面的宽 w 和牌与牌的间距推出一个单位有多长：间距都是整数个单位。"""
    gaps = gaps[(gaps > 0.6 * w) & (gaps < 5 * w)]
    if not gaps.size:
        return None
    units = np.linspace(w / 0.97, w / 0.9, 141) / TILE  # 牌面占一张牌宽的 0.9～0.97
    off = np.abs(gaps[:, None] / units - np.round(gaps[:, None] / units)).mean(axis=0)
    good = np.flatnonzero(off < off.min() + 0.02)  # 差不多好的取中间那个
    return float(units[good[len(good) // 2]]) if off.min() < 0.12 else None


def fit_grid(faces: list[Face]) -> Grid | None:
    """由亮牌的间距推出网格。相邻两张牌正好相距 8 个单位，绝大多数坐标是 4 的倍数。"""
    if len(faces) < 4:
        return None
    w, h = faces[0].w, faces[0].h
    xs, ys = np.array([f.x for f in faces]), np.array([f.y for f in faces])
    dx, dy = np.abs(xs[:, None] - xs[None]), np.abs(ys[:, None] - ys[None])
    near = np.concatenate([dx[(dy < 0.1 * h) & (dx > 0.95 * w) & (dx < 1.3 * w)], dy[(dx < 0.1 * w) & (dy > 0.95 * h) & (dy < 1.35 * h)]])
    unit = float(np.median(near)) / TILE if len(near) > 1 else spread_unit(np.concatenate([dx[dy < 0.1 * h], dy[dx < 0.1 * w]]), w)
    if unit is None:
        return None
    first = unit
    for step, slack in ((4, 0.6), (1, 0.25)):  # 第一关每排错开的单位数可能各不相同，凑不成 4 的倍数就按 1 个单位对
        unit = first
        for _ in range(3):  # 用全部牌精修单位长度和原点
            best = None
            for ref in faces:
                kx, ky = np.round((xs - ref.x) / (step * unit)), np.round((ys - ref.y) / (step * unit))
                ok = (np.abs(xs - ref.x - kx * step * unit) < slack * unit) & (np.abs(ys - ref.y - ky * step * unit) < slack * unit)
                if best is None or ok.sum() > best[0]:
                    best = (ok.sum(), kx, ky, ok)
            _, kx, ky, ok = best
            # 解 x = x0 + step*u*kx, y = y0 + step*u*ky，u 共用
            a = np.zeros((2 * ok.sum(), 3))
            a[: ok.sum(), 0], a[: ok.sum(), 2] = 1, step * kx[ok]
            a[ok.sum() :, 1], a[ok.sum() :, 2] = 1, step * ky[ok]
            (x0, y0, unit), *_ = np.linalg.lstsq(a, np.concatenate([xs[ok], ys[ok]]), rcond=None)
        if ok.sum() >= 4:
            # 原点挪到最左上，坐标都是非负整数，且保持“多数是 4 的倍数”
            return Grid(float(x0 + step * unit * kx[ok].min()), float(y0 + step * unit * ky[ok].min()), float(unit), w, h)
    return None


def resample(img: np.ndarray, x: float, y: float, step: float, w: int, h: int) -> np.ndarray:
    """从 (x, y) 开始，每 step 个原始像素取一个点，得到 w×h 的浮点图。"""
    if step > 1.2:  # 缩小前先模糊防锯齿；只处理用得到的那一块
        pad = int(2 * step) + 3
        x0, y0 = min(max(0, int(x) - pad), img.shape[1] - 1), min(max(0, int(y) - pad), img.shape[0] - 1)
        x1, y1 = max(x0 + 1, int(x + w * step) + pad), max(y0 + 1, int(y + h * step) + pad)
        img = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 0.35 * step)
        x, y = x - x0, y - y0
    m = np.array([[step, 0, x + step / 2 - 0.5], [0, step, y + step / 2 - 0.5]], np.float32)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


class Album:
    """图案模板。kinds[i] 是第 i 种图案的彩色模板（N×N×3，浮点）。"""

    SAME = 0.85  # 相似度高于它才可能是同一种。真机截图里同种在 0.99 以上，不同种最高 0.82
    APART = 75.0  # 差得最多的那一小块，色差也得低于它。真机截图里同种最大 23（槽里的，位置没那么准），不同种最小 114

    def __init__(self):
        self.kinds: list[np.ndarray] = []
        self.count: list[int] = []
        self.whole: list[bool] = []  # 有没有见过顶部没被盖住的
        self.version = 0  # 模板每变一次就加 1
        self._cores: np.ndarray | None = None
        self._soft: list[np.ndarray] = []
        self.odd: list[tuple[float, np.ndarray]] = []  # 像某一种、却有一小块不同的牌：(什么时候看到的, 模糊过的样子)
        self.now = 0.0  # 现在几点，由 Player 告诉它

    @staticmethod
    def crop(img: np.ndarray, f: Face, g: Grid) -> np.ndarray:
        """取出整张牌（含描边）并缩放到 N×N，带亚像素对齐。"""
        k = f.w / g.face_w  # 槽里的牌可能和牌堆里的大小略有不同
        return resample(img, f.x - k * g.margin, f.y - k * g.margin, k * g.unit / Q, N, N)

    @staticmethod
    def _core(p: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
        v = p[CORE[0].start + dy : CORE[0].stop + dy, CORE[1].start + dx : CORE[1].stop + dx].reshape(-1)
        v = v - v.mean()
        return v / (np.linalg.norm(v) + 1e-6)

    def similar(self, patch: np.ndarray) -> np.ndarray:
        """和每种图案的相似度。位置可能差一个像素，所以上下左右挪一挪，取最像的。"""
        if self._cores is None:
            self._cores = np.stack([self._core(cv2.GaussianBlur(k, (0, 0), 0.8)) for k in self.kinds])
            self._soft = [cv2.blur(k, (5, 5)) for k in self.kinds]
        p = cv2.GaussianBlur(patch, (0, 0), 0.8)
        return (np.stack([self._core(p, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]) @ self._cores.T).max(axis=0)

    def alike(self, soft: np.ndarray, k: int) -> bool:
        """每一小块的颜色都和第 k 种差不多（位置允许差一个像素）。整体很像、只有中间的字或颜色不同的两种，靠它分开。soft：模糊过的 patch。"""
        (y0, y1), (x0, x1) = ((s.start, s.stop) for s in INNER)
        mid = soft[INNER]
        return any(float(cv2.absdiff(mid, self._soft[k][y0 + dy : y1 + dy, x0 + dx : x1 + dx]).max()) < self.APART for dy in (0, -1, 1) for dx in (0, -1, 1))

    LAST = 4.0  # 游戏里的提示条两三秒就走。过了这么久还是同一个样子，才是真的另一种图案

    def again(self, soft: np.ndarray) -> bool:
        """这个样子隔了好一会儿又看到了一次，不是飘过的雪花、闪光、提示条。第一次看到就先记下。"""
        mid = soft[INNER]
        at = [t for t, old in self.odd if float(cv2.absdiff(mid, old).max()) < 0.5 * self.APART]
        if not at:
            self.odd = [*self.odd[-60:], (self.now, np.array(mid))]
        return bool(at) and self.now - min(at) >= self.LAST

    def learn(self, img: np.ndarray, f: Face, g: Grid, new: bool = True) -> int:
        """认出亮牌的图案，顺便记下认得准不准；没见过的就新增一种（new=False 时返回 -1，模板也不更新）。"""
        patch, f.sure = self.crop(img, f, g), True
        if self.kinds:
            s, soft = self.similar(patch), cv2.blur(patch, (5, 5))
            like = [int(i) for i in np.argsort(-s) if s[i] > self.SAME]
            k = next((i for i in like if self.alike(soft, i)), -1)
            if k < 0 and like and not (new and self.again(soft)):  # 整体很像，却有一小块颜色不对
                f.sure = False
                return like[0]
            if k >= 0:
                if new and (self.count[k] < 8 or f.whole and not self.whole[k]):  # 前几次取平均，压掉压缩噪声
                    self.count[k] += 1
                    old, rate = self.kinds[k], 1 / min(self.count[k], 8)
                    old[TOP:] += (patch[TOP:] - old[TOP:]) * rate
                    if f.whole:
                        old[:TOP] += (patch[:TOP] - old[:TOP]) * (rate if self.whole[k] else 1)
                        self.whole[k] = True
                    self._cores, self.version = None, self.version + 1
                return k
        if not new:
            return -1
        self.kinds.append(patch)
        self.count.append(1)
        self.whole.append(f.whole)
        self._cores, self.version = None, self.version + 1
        return len(self.kinds) - 1

    def plates(self) -> np.ndarray:
        """全部模板。从没见过顶部的，用别的牌的顶部补上（都是描边和空白牌面）。"""
        k, full = np.stack(self.kinds), np.array(self.whole)
        if full.any():
            k[~full, :TOP] = np.median(k[full, :TOP], axis=0)
        return k

    def closest(self) -> float:
        """最像的两种图案有多像；太接近 SAME 说明可能认混。"""
        if len(self.kinds) < 2:
            return 0.0
        return max(float(np.delete(self.similar(k), i).max()) for i, k in enumerate(self.kinds))


class Eye:
    """有记忆的识别器：第一帧定网格，第一次点击后知道槽在哪里。"""

    def __init__(self):
        self.cut = CUTS[0]  # 牌面有多亮
        self.size: tuple[float, float] | None = None  # 牌堆里牌面的宽和高
        self.grid: Grid | None = None
        self.album = Album()
        self.bar: Face | None = None  # 槽里牌面的高度和大小（x 不用）
        self.rail: tuple[float, float] | None = None
        self.fixed: list[Face] = []  # 开局就在、但不是牌的白色方块（按钮、头像）
        self._hint: tuple[Face, float] | None = None  # 可能是槽里第一张的方块，以及从什么时候起就停在那里
        self.aside: list[tuple[float, float]] = []  # 移出的牌放在哪里（像素）
        self.tone: np.ndarray | None = None  # 暗牌的颜色 = 亮牌 × tone[0] + tone[1]（RGB）
        self.fog: list[tuple[int, int]] = []  # 有暗牌但认不出是哪张的地方，每处四分之一张
        self.forget()

    def reader(self, *, hidden=False):
        """A worker must never run __setstate__ on the live Album or change caches."""
        from copy import copy
        eye = Eye()
        eye.__dict__.update(self.__dict__)
        eye.grid = copy(self.grid)
        eye.album = copy(self.album)
        eye.album.kinds = [k.copy() for k in self.album.kinds]
        eye.album.whole, eye.album.count = self.album.whole.copy(), self.album.count.copy()
        eye.album.odd = list(self.album.odd)
        eye._names = self._names.copy()
        eye.aside, eye.fixed = list(self.aside), list(self.fixed)
        if hidden:
            eye._ref = None if self._ref is None else self._ref.copy()
            eye._piles = self._piles.copy()
            eye._judged = {k: v.copy() for k,v in self._judged.items()}
            eye.fog = list(self.fog)
        return eye

    def adopt_hidden(self, eye):
        """Only called after matching the board, grid and album version."""
        self._ref, self._field, self._sheet = eye._ref, eye._field, eye._sheet
        self._piles, self._judged = eye._piles, eye._judged
        self.fog, self.tone = eye.fog, eye.tone


    def forget(self) -> None:
        """下面这些都只是为了快：画面没变的地方，直接用上次的结论。"""
        self._names: dict[tuple, tuple] = {}  # 亮牌的位置 → (模板版本, 当时的样子, 图案)
        self._ref: np.ndarray | None = None  # 下面两张表是照着这张画面算的
        self._piles: dict[tuple, tuple] = {}  # 亮牌的格子 → pile 的结论
        self._judged: dict[tuple, dict] = {}  # 格子 → {露出的是哪些像素: _match 里的结论}
        self._sheet: tuple | None = None  # 由模板算出来的、比对时要用的东西
        self._field: tuple | None = None  # 牌堆占着哪一块，只会越来越大

    def __getstate__(self) -> dict:
        """存进度的时候，这些不用存。"""
        return {k: v for k, v in self.__dict__.items() if k not in ("_names", "_ref", "_piles", "_judged", "_sheet", "_field", "_hint")}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("rail", None)
        self._hint = None
        for name, value in dict(version=0, odd=[], now=0.0).items():
            self.album.__dict__.setdefault(name, value)
        self.album.__dict__.update(_cores=None, _soft=[], odd=[])  # 旧版本存的没有 _soft，都重新算；odd 里记的是开机以后的第几秒，重启过就不对了
        self.forget()

    def tray(self, img: np.ndarray) -> tuple[float, float] | None:
        """找横跨画面下方的两条木边。槽内的牌可能比牌堆里的大，也可能更暗。"""
        h, w = img.shape[:2]
        if not self.size or w < 240 or h < 1.35*w:
            return None
        pitch = w / 8.16
        if not .7 < self.size[0]/pitch < 1.22:
            return None
        offset = int(.67*h)
        crop = img[offset:int(.95*h)]
        r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
        brown = (r > 74) & (r < 216) & (g > 36) & (g < 156) & (b < 101) & (r-g > 22) & (g-b > 18)
        rows = brown.mean(axis=1)
        full = rows > .72
        for i in np.flatnonzero(full & ~np.r_[False, full[:-1]]):
            if i+1.55*pitch >= len(full):
                continue
            first = full[i:i+max(3,int(.08*pitch))]
            last = full[i+int(1.27*pitch):i+int(1.51*pitch)]
            if first.mean() < .85 or last.mean() < .48:
                continue
            # 要同时有上方的草地和两边的木柱。弹窗和半空的牌不能当成槽。
            y = i+int(.65*pitch)
            sides = brown[y-int(.28*pitch):y+int(.28*pitch)]
            if min(sides[:,int(w*a):int(w*c)].mean() for a,c in ((.045,.070),(.93,.955))) < .35:
                continue
            if rows[max(0,i-int(.15*pitch)):i].size < 2 or rows[max(0,i-int(.15*pitch)):i].mean() > .46:
                continue
            return float(offset+i), float(pitch)
        return None

    def tray_faces(self, img: np.ndarray) -> list[Face]:
        top, pitch = self.rail
        # 只在木边之间找牌，亮度和大小独立于上方牌堆。各格最多保留一个。
        y0 = max(0, round(top-.13*pitch))
        band = img[y0:round(top+1.38*pitch)]
        total = cv2.integral(cream(band, CUTS[0]))
        slots = {}
        w = img.shape[1]
        for scale in (.93, .91, .95):
            for f in rings(total, pitch*scale, pitch*(scale+.02)):
                f.y += y0
                x,y = f.center
                k = (x - w/2)/pitch+3
                idx = round(k)
                if 0 <= idx <= 6 and abs(k-idx)<.12 and abs(y-top-.63*pitch)<.125*pitch:
                    if idx not in slots or f.fit>slots[idx].fit:
                        slots[idx]=f
        return [slots[k] for k in sorted(slots)]

    # ---- 亮牌 ----
    def find(self, img: np.ndarray, *, tray=None) -> list[Face]:
        """画面里所有的亮牌，不管在牌堆里还是槽里。"""
        if self.size is None:
            got = measure(img)
            if got is None:
                return []
            self.cut, self.size = got
        total = cv2.integral(cream(img, self.cut))
        faces, b = rings(total, *self.size), self.bar
        if b and self._resized(b):  # 槽里的和移出的牌画得一样大，但和牌堆里的不同。移出的放在槽的正上方
            low = rings(total, b.w, b.h, int(b.y - 2 * b.h), int(b.y + 1.3 * b.h))
            faces = [f for f in faces if abs(f.y - b.y) > 0.5 * b.h and not any(near(f, o) for o in low)] + low
        if self.rail and b:
            t, pitch = self.rail
            faces = [f for f in faces if abs(f.center[1]-t-.63*pitch) > .34*pitch]
            faces.extend(self.tray_faces(img) if tray is None else tray)
        return [f for f in faces if not any(near(f, o) for o in self.fixed)]

    def _resized(self, f: Face) -> bool:
        """这张牌的大小和牌堆里的不一样。"""
        return abs(f.w - self.size[0]) > 1 or abs(f.h - self.size[1]) > 1

    def _any_size(self, img: np.ndarray, top: float, ok) -> list[Face]:
        """top 以下、符合条件 ok 的牌面，大小可以和牌堆里的不同。"""
        total, scales = cv2.integral(cream(img, self.cut)), [k / 50 for k in range(40, 61)]
        tries = [[f for f in rings(total, k * self.size[0], k * self.size[1], int(top)) if ok(f)] for k in scales]
        fit = [sum(f.fit for f in found) for found in tries]
        good = [i for i, v in enumerate(fit) if v > max(fit) - 0.2]
        # 差一两个像素也算吻合，所以合适的大小是连续的几个：包括原大小就用原大小，否则取中间那个
        return tries[good[len(good) // 2] if scales.index(1.0) not in good else scales.index(1.0)]

    def look(self, img: np.ndarray, learn: bool = True, *, tray=None) -> Frame:
        """learn=False 用于动画途中的画面：只认已知图案，避免把半张牌学成新图案。"""
        faces = self.find(img) if tray is None else self.find(img, tray=tray)
        if self.grid is None:
            self.grid = fit_grid([f for f in faces if not self.bar or f.y < self.bar.y - 0.5 * f.h])
            if self.grid is None:
                return Frame([], [])
        g = self.grid
        bar, board, loose = [], [], []
        for f in faces:
            if self.bar and abs(f.y - self.bar.y) < 0.25 * self.bar.h:
                bar.append(f)
                continue
            col, row = g.cell(f.x, f.y)
            if self._resized(f) or any(abs(f.x - x) < 0.4 * f.w and abs(f.y - y) < 0.4 * f.h for x, y in self.aside):
                loose.append(f)
            elif (not self.bar or f.y < self.bar.y) and abs(col - round(col)) < 0.3 and abs(row - round(row)) < 0.3:
                f.x, f.y = g.pixel(round(col), round(row))  # 网格由所有牌一起定，比单张量出来的准
                board.append(f)
            else:
                loose.append(f)
        for f in (*bar, *board, *loose):
            f.kind = self.album.learn(img, f, g, learn) if learn else self._name(img, f)
        return Frame(board, sorted(bar, key=lambda f: f.x), loose)

    def _name(self, img: np.ndarray, f: Face) -> int:
        """f 是什么图案。这个位置上次认过、样子又没变，就不用再认。"""
        at = round(f.x), round(f.y), round(f.w)
        face = img[at[1] : at[1] + int(f.h) : 3, at[0] : at[0] + at[2] : 3]
        version, before, kind, f.sure = self._names.get(at, (-1, None, -1, True))
        if version == self.album.version and before.shape == face.shape and cv2.absdiff(before, face).mean() < (2 if f.sure else 0.2):  # 上次没认准的，稍有变化就再认一次：压着它的雪花可能飘走了
            return kind
        kind = self.album.learn(img, f, self.grid, False)
        if kind >= 0:
            self._names[at] = self.album.version, np.array(face), kind, f.sure
        else:
            f.sure = self.clean(img, f)
        return kind

    def inset_tip(self, img, f, *, peers=()):
        """A compact centred taper may touch the inner margin, never the outside.

        Some shapes end one row higher after grid rounding. Require a continuous
        light row below the tip, clear side strips and three narrowing sections.
        The caller must also establish identity with a separate icon sample.
        """
        x,y,w,h = map(round, (f.x,f.y,f.w,f.h))
        if (self.cut is None or self.grid is None or w < 50 or h < 50
                or f.fit < 2.9 or x < 0 or y < 0 or x+w > img.shape[1] or y+h > img.shape[0]):
            return False
        mask = cream(img[y:y+h,x:x+w], self.cut)
        sides = mask[int(.18*h):int(.95*h)]
        if not sides[:,1:4].all() or not sides[:,-4:-1].all():
            return False
        inset = max(4, round(.065*w))
        strip = mask[:,inset:-inset]
        edge = 1 if strip[-1].all() else 2
        if (edge==2 and peers and f.whole and f.fit>=3.0
                and self.matching_rim(img,f,peers)):
            edge = 1
        if edge == 2 and (not strip[-2].all() or strip[-1].mean() > .35):
            return False
        widths = []
        for row in range(edge+1, edge+4):
            gap = np.flatnonzero(strip[-row] == 0) + inset
            if (len(gap)<2 or len(gap)>.27*w or gap[-1]-gap[0]+1 != len(gap)
                    or abs((gap[-1]+gap[0]+1)/2-w/2) > .055*w):
                return False
            widths.append(len(gap))
        return widths[0] < widths[1] <= widths[2] and widths[2]-widths[0] >= 3

    @staticmethod
    def matching_rim(img, f, peers):
        """Only for template acquisition. Match the antialiased last row
        and the two rows below it to two other intact, separate faces.
        """
        def sample(o):
            x,y,w,h = map(round,(o.x,o.y,o.w,o.h))
            return img[y+h-1:y+h+2,x+5:x+w-5]
        rim = sample(f)
        if rim.shape != (3,round(f.w)-10,3) or np.ptp(rim,axis=1).max()>32:
            return False
        mean = rim.mean(axis=1)
        if (mean[0,1]<203 or mean[0,2]<128 or mean[0,2]-mean[2,2]<34
                or mean[2,1]-mean[2,0]<12):
            return False
        support = []
        for o in peers:
            if (not o.sure or not o.whole or o.fit<3.0 or near(o,f,1.)
                    or any(near(o,p,1.) for p in support)):
                continue
            other = sample(o)
            if rim.shape == other.shape:
                diff = cv2.absdiff(rim,other)
                if diff.mean()<=11 and diff.max()<=32:
                    support.append(o)
                    if len(support)==2:
                        return True
        return False

    def paired_tips(self, img, faces):
        """Only for startup template acquisition. Require a separate intact twin."""
        todo = [f for f in faces if not f.sure]
        if (not 2 <= len(todo) <= 8
                or any(f.kind >= 0 or not self.inset_tip(img,f) for f in todo)):
            return False
        cores = [self.album._core(self.album.crop(img, f, self.grid)) for f in todo]
        return all(any(i != j and not near(f,g,1.) and (f.whole or g.whole)
                       and max(f.fit,g.fit) >= 3.1 and cores[i] @ cores[j] >= .995
                       for j,g in enumerate(todo)) for i,f in enumerate(todo))

    def confirmed_tip(self, img, f):
        """Additional evidence for a previously recognized visible target."""
        if (not f.sure or not 0 <= f.kind < len(self.album.kinds)
                or not self.album.whole[f.kind] or self.album.count[f.kind] < 2
                or not self.inset_tip(img, f)):
            return False
        scores = self.album.similar(self.album.crop(img, f, self.grid))
        return bool(scores[f.kind] >= .995 and int(np.argmax(scores)) == f.kind)

    def clean(self, img: np.ndarray, f: Face) -> bool:
        """牌面左、右、下三边的里侧全是米色，没有东西压在上面。个别图案画到了边上，也会被当成不干净。"""
        x, y, w, h = round(f.x), round(f.y), round(f.w), round(f.h)
        m = cream(img[max(0, y) : y + h, max(0, x) : x + w], self.cut)
        rows, cols = slice(int(0.18 * h), int(0.95 * h)), slice(int(0.05 * w), int(0.95 * w))
        if m[rows, 1:4].mean() <= .97:
            return False
        if m[rows, -4:-1].mean() <= .97:
            # 横向取整时树桩等图案会伸入右侧第 4 列。仅在外两列完整、
            # 缺口连续且局限于内部时复核向外平移一像素的同宽条带。
            if (not f.whole or f.fit < 3.1 or w < 45 or m.shape != (h, w)
                    or not m[rows, -2:].all() or m[rows, -3:].mean() <= .97):
                return False
            holes = np.flatnonzero(~m[rows, -4:-2].all(axis=1))
            if (not holes.size or holes[0] == 0 or holes[-1] >= len(m[rows])-1
                    or holes.size > .12*h or holes[-1]-holes[0]+1 != holes.size):
                return False
        if m[-4:-1, cols].mean() > .97:
            return True
        # 有些图案的底尖会伸入内沿。只接受底部中央的局部缺口，且两行外沿都得连续。
        # 横穿牌面的提示条、碰到侧边的遮挡仍按原规则等待。
        if not (f.whole and f.fit >= 3.1 and w >= 45 and m.shape == (h, w) and m[-2:, cols].all()):
            return False
        holes = np.flatnonzero(~m[-4:-2].all(axis=0))
        holes = holes[(holes >= cols.start) & (holes < cols.stop)]
        return bool(holes.size and holes[0] > .28*w and holes[-1] < .72*w and holes[-1]-holes[0] < .28*w)

    def sort_out(self, img: np.ndarray, frame: Frame) -> Frame:
        """第一次看画面时，分清哪些白方块是牌、哪些是按钮，以及槽在哪里（如果里面已经有牌）。"""
        self.rail = self.tray(img)
        if self.rail:
            y, pitch = self.rail
            self.bar = Face(img.shape[1]/2-3.465*pitch, y+.155*pitch, .93*pitch, .95*pitch)
            frame = self.look(img, learn=False)
        q = img[::4, ::4].reshape(-1, 3)
        code = (q // 16).astype(int) @ (256, 16, 1)
        grass = np.median(q[code == np.bincount(code).argmax()], axis=0)  # 占地方最大的颜色

        def patch(x, y, w, h):
            return img[int(y) : int(y + h) + 1, int(x) : int(x + w) + 1].reshape(-1, 3)

        def skirts(f):  # 牌面底边附近的颜色：边内一处，边外六处。左右两半分开取，因为下面那张牌可能错开半张
            ys = f.y + f.h + np.array([-0.04, 0.01, 0.025, 0.04, 0.055, 0.07, 0.085]) * f.w
            ys = ys.astype(int).clip(0, img.shape[0] - 1)
            return [np.median(img[ys, int(f.x + a * f.w) : int(f.x + (a + 0.25) * f.w)], axis=1) for a in (0.2, 0.55)]

        def joined(s):  # 紧挨着另一张牌的牌面：颜色和自己一样，或者整体暗一些
            r = s[-1] / np.maximum(s[0], 1)
            return np.ptp(r) < 0.15 and r.mean() > 0.3

        def find_row(faces):  # 槽有自己的底色：最后一张牌右边的空位是一整块均匀的、和草地不同的颜色
            for f in sorted(faces, key=lambda f: -f.y):
                last = max((o for o in faces if abs(o.y - f.y) < 0.1 * f.h), key=lambda o: o.x)
                if last.x + 1.8 * last.w < img.shape[1]:
                    spot = patch(last.x + 1.3 * last.w, last.y + 0.2 * last.h, 0.5 * last.w, 0.6 * last.h)
                    if spot.std(axis=0).max() < 14 and np.abs(np.median(spot, axis=0) - grass).max() > 45:
                        return Face(f.x, f.y, f.w, f.h)

        # 牌的下面不是厚度边就是另一张牌。厚度边长什么样，看大多数方块；和它们不一样的是按钮
        faces = [*frame.faces, *frame.bar, *frame.loose]
        lips = [s for f in faces for s in skirts(f) if not joined(s)]
        usual = np.median(lips, axis=0) if lips else np.zeros((7, 3))

        def is_tile(f):
            for s in skirts(f):  # 量出来的底边可能差 1 像素，所以每一处和前后三处比，取最接近的
                off = np.abs(s[1:-1, None] - np.stack([usual[:-2], usual[1:-1], usual[2:]], axis=1)).mean(axis=2).min(axis=1)
                if joined(s) or np.median(off) < 30:
                    return True
            return False

        tiles = [f for f in faces if (self.rail and any(f is b for b in frame.bar)) or is_tile(f)]
        if self.bar is None and tiles:
            floor = max(f.y for f in tiles) + 1.15 * self.size[1]
            self.bar = find_row(tiles) or find_row(self._any_size(img, floor, is_tile))
            if self.bar:
                tiles += [f for f in self.find(img) if abs(f.y - self.bar.y) < 0.25 * self.bar.h and is_tile(f)]
        boxes = [*self.find(img), *squares(cream(img, self.cut))]
        self.fixed = [f for f in boxes if not any(o.x < f.center[0] < o.x + o.w and o.y < f.center[1] < o.y + o.h for o in tiles)]
        old, self.grid, self.album = self.album, None, Album()  # 去掉假牌以后重新定网格、学图案
        self.album.odd, self.album.now = old.odd, old.now  # 刚才已经等过、看清了的，不用再等一遍
        self.forget()
        return self.look(img)

    def find_bar(self, before: Frame, img: np.ndarray, now: float) -> bool:
        """第一次点击后，牌飞到了槽里：牌堆下方新出现、并且停住了一秒的方块就是槽的位置。now：img 是什么时候截的。

        只看连着两眼一不一样不行：画面顿一下，飞在半空的牌也像停住了。认错了的话，这一局后面全乱。
        """
        floor = max(f.y for f in before.faces) + 1.15 * self.grid.face_h  # 刚露出来的牌最多比原来低不到一张
        old = (*self.fixed, *before.loose)  # 点击前就看得见的不算
        new = self._any_size(img, floor, lambda f: not any(near(f, o) for o in old))
        last, self._hint = self._hint, (new[0], now) if len(new) == 1 else None
        if last is None or self._hint is None or abs(last[0].x - new[0].x) > 2 or abs(last[0].y - new[0].y) > 2:
            return False
        if now - last[1] < 1:
            self._hint = last  # 还是那一个：从第一次看到它的时候算起
            return False
        self.bar, self._hint = new[0], None
        return True

    def cell(self, f: Face) -> tuple[int, int]:
        col, row = self.grid.cell(f.x, f.y)
        return round(col), round(row)

    # ---- 暗牌 ----
    def _raster(self, img: np.ndarray, frame: Frame):
        """把牌堆区域重采样到网格上：每个单位正好 Q 个像素，取任意一张牌就是切片。"""
        g = self.grid
        cells = [self.cell(f) for f in frame.faces]
        (left, right), (top, bottom) = ((min(v) - 16, max(v) + 16 + TILE) for v in zip(*cells))
        if self._field:
            left, top, right, bottom = min(left, self._field[0]), min(top, self._field[1]), max(right, self._field[2]), max(bottom, self._field[3])
        self._field = left, top, right, bottom
        x, y = g.pixel(left, top)
        return resample(img, x - g.margin, y - g.margin, g.unit / Q, (right - left) * Q, (bottom - top) * Q), left, top, cells

    def _refresh(self, img: np.ndarray) -> None:
        """和上次比，画面变了的地方，记着的结论都作废。视频噪声不算变。"""
        g = self.grid
        if self._ref is None or self._ref.shape != img.shape:
            self._ref, self._piles, self._judged = np.array(img), {}, {}
            return
        new = 255 - cv2.inRange(cv2.absdiff(img, self._ref), (0, 0, 0), (6, 6, 6))
        cv2.copyTo(img, new, self._ref)
        total, side = cv2.integral(new), TILE * g.unit

        def kept(cells, reach):
            """cells 里，周围 reach 这么远以内都没变的。"""
            at = np.array(list(cells), float).reshape(-1, 2)
            x, y = g.x0 + at[:, 0] * g.unit - g.margin, g.y0 + at[:, 1] * g.unit - g.margin
            x0, x1 = (v.astype(int).clip(0, img.shape[1]) for v in (x - reach, x + side + reach + 1))
            y0, y1 = (v.astype(int).clip(0, img.shape[0]) for v in (y - reach, y + side + reach + 1))
            return (total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] == 0).tolist()

        for table, reach in ((self._piles, 16 * g.unit), (self._judged, 7)):
            for c, ok in zip(list(table), kept(table, reach)):
                if not ok:
                    del table[c]

    @staticmethod
    def _dim_paper(pic: np.ndarray, shown: np.ndarray, paper: np.ndarray) -> np.ndarray | None:
        """暗牌的牌面是什么颜色。它和亮牌的牌面（paper）同一色调、只是更暗，在直方图里是一个明显的峰。"""
        px = pic[shown].reshape(-1, 3) / paper
        gray = px[np.ptp(px, axis=1) < 0.15]
        r = gray.mean(axis=1)
        if ((r > 0.2) & (r < 0.88)).sum() < N * N // 4:
            return None
        hist, edge = np.histogram(r, bins=68, range=(0.2, 0.88))
        k = int(np.argmax(np.convolve(hist, [1, 1, 1], "same")))
        return np.median(gray[np.abs(r - edge[k] - 0.005) < 0.02], axis=0) * paper

    @staticmethod
    def _tune(pic: np.ndarray, plates: np.ndarray, marks: list) -> np.ndarray | None:
        """用已经认出来的暗牌校准颜色：暗牌 = 亮牌 × a + b。只取颜色平坦的地方，错开一个像素也不受影响。"""
        k3 = np.ones((3, 3), np.uint8)
        flat = [(cv2.dilate(p, k3) - cv2.erode(p, k3)).max(axis=2) < 20 for p in plates]
        bright = [plates[k][seen & flat[k]] for k, _, _, seen in marks]
        dark = [pic[y : y + N, x : x + N][seen & flat[k]] for k, y, x, seen in marks]
        if sum(map(len, bright)) < 1000:
            return None
        bright, dark, tone = np.concatenate(bright), np.concatenate(dark), np.zeros((2, 3))
        for c in range(3):
            u, v = bright[:, c], dark[:, c]
            if u.std() < 12:
                return None
            for _ in range(3):  # 每次去掉偏得远的点再拟合
                a, b = np.polyfit(u, v, 1)
                ok = np.abs(bright[:, c] * a + b - dark[:, c]) < 14
                if ok.sum() < 500:
                    return None
                u, v = bright[ok, c], dark[ok, c]
            tone[:, c] = a, b
        return tone if (tone[0] > 0.1).all() and (tone[0] < 0.95).all() else None

    def below(self, img: np.ndarray, frame: Frame, hints: list[tuple[int, int]] | None = None) -> tuple[list[Dim], dict[tuple[int, int], int]]:
        """亮牌下面有什么。返回 (看得见的暗牌, {盲堆顶牌的位置: 下面还有几张})。

        hints 是额外要试的位置，例如以前记录过的布局。
        """
        self.fog = []
        if self.grid is None or not frame.faces or not self.album.kinds:
            return [], {}
        self._refresh(img)
        found = {}
        for f in frame.faces:
            c = self.cell(f)
            found[c] = self._piles[c] = self._piles.get(c) or self.pile(img, f)
        strips = [(c, r, n, way) for (c, r), (n, way) in found.items() if n]
        return self._dims(img, frame, hints, strips), {(c, r): n for c, r, n, _ in strips}

    def _dims(self, img: np.ndarray, frame: Frame, hints, strips) -> list[Dim]:
        """找被压住的牌。看得出有牌、但认不出是哪张的地方记在 self.fog。"""
        pic, c0, r0, cells = self._raster(img, frame)
        rows, cols = pic.shape[0] // Q, pic.shape[1] // Q
        shown = np.ones(pic.shape[:2], bool)  # 没被更上面的牌挡住的像素
        g, (h, w) = self.grid, img.shape[:2]
        (x, y), side = g.pixel(c0, r0), TILE * g.unit
        inside = lambda c, r: -g.unit < x - g.margin + (c - c0) * g.unit < w - side + g.unit and -g.unit < y - g.margin + (r - r0) * g.unit < h - side + g.unit
        for axis, (start, size) in enumerate(((y, h), (x, w))):  # 截图外面什么也没有
            at = start - g.margin + (np.arange(pic.shape[axis]) + 0.5) * g.unit / Q
            shown[(at < 0) | (at >= size) if axis == 0 else np.s_[:, (at < 0) | (at >= size)]] = False
        for c, r in cells:
            self._cover(shown, (r - r0) * Q, (c - c0) * Q)
        for c, r, n, (dc, dr) in strips:  # 盲堆露出的一条条边已经数过了，别再当成一张大牌
            for k in range(1, n + 2):
                self._cover(shown, (r - r0 + k * dr) * Q, (c - c0 + k * dc) * Q)
        mc = max(range(4), key=lambda k: sum(c % 4 == k for c, _ in cells))
        mr = max(range(4), key=lambda k: sum(r % 4 == k for _, r in cells))
        todo = {(c, r) for c in range(c0, c0 + cols - TILE + 1) if c % 4 == mc for r in range(r0, r0 + rows - TILE + 1) if r % 4 == mr}
        extra = [(c + dc, r + dr) for c, r in cells if c % 4 != mc or r % 4 != mr for dc in (-4, 0, 4) for dr in (-4, 0, 4)]  # 和大多数牌没对齐的，下面的牌跟着它错开
        todo |= {(c, r) for c, r in [*extra, *(hints or [])] if 0 <= c - c0 <= cols - TILE and 0 <= r - r0 <= rows - TILE}
        todo = sorted(p for p in todo - set(cells) if inside(*p))
        if not todo:
            return []
        todo = [p for p, n in zip(todo, self._count(shown, [((r - r0) * Q, (c - c0) * Q) for c, r in todo], N)) if n > 0.04 * N * N]
        if not todo:
            return []
        at = [((r - r0) * Q, (c - c0) * Q) for c, r in todo]
        plates = self.album.plates()
        if self.tone is None:
            # 第一次还不知道暗牌是怎么变暗的。先假设纯粹变暗，再假设蒙了一层灰，取能认出最多的，然后校准
            paper = np.median(plates[:, 8:34, 3:5].reshape(-1, 3), axis=0)
            dim, best = self._dim_paper(pic, shown, paper), (-1, [], [])
            if dim is None:
                return []
            for veil in (0, 20, 40, 60):
                found, marks = self._match(pic, shown.copy(), plates * (dim - veil).clip(0) / paper + veil, todo, at)
                clear = sum(int(m.sum()) for *_, m in marks)
                if clear > 1.05 * best[0]:
                    best = clear, found, marks
            self.tone = self._tune(pic, plates, best[2])
            if self.tone is None:
                return best[1]
        dark = plates * self.tone[0] + self.tone[1]
        if self._sheet is None or self._sheet[0] != self.album.version:  # 模板变了，以前的结论都不算
            self._sheet, self._judged = (self.album.version, self._prepare(dark)), {}
        found = self._match(pic, shown, dark, todo, at, self._sheet[1], self._judged)[0]
        self.fog = self._unread(pic, shown, dark, (c0, r0), (mc, mr))
        return found

    def _unread(self, pic: np.ndarray, shown: np.ndarray, dark: np.ndarray, start: tuple[int, int], phase: tuple[int, int]) -> list[tuple[int, int]]:
        """看得出有暗牌、但认不出是哪张的地方。每处是四分之一张牌（4×4 个单位），返回左上角的格子坐标。"""
        paper = np.median(dark[:, 8:34, 3:5].reshape(-1, 3), axis=0)
        low, high = (tuple(map(float, paper + d)) for d in (-self.TOL, self.TOL))
        like = shown & (cv2.inRange(pic, low, high) > 0)
        half = 4 * Q
        spots = [
            (c, r) for r in range((phase[1] - start[1]) % 4, pic.shape[0] // Q - 3, 4) for c in range((phase[0] - start[0]) % 4, pic.shape[1] // Q - 3, 4)
        ]  # fmt: skip
        at = [(r * Q, c * Q) for c, r in spots]
        many, some = self._count(shown, at, half) > 0.6 * half * half, self._count(like, at, half) > 0.12 * half * half
        return [(c + start[0], r + start[1]) for (c, r), a, b in zip(spots, many, some) if a and b]

    @staticmethod
    def _count(mask: np.ndarray, at: list, side: int) -> np.ndarray:
        """mask 里，以 at 各处为左上角、边长 side 的方块里各有几个像素。"""
        total, (y, x) = cv2.integral(mask.astype(np.uint8)), np.array(at).reshape(-1, 2).T
        return total[y + side, x + side] - total[y, x + side] - total[y + side, x] + total[y, x]

    @staticmethod
    def _cover(shown: np.ndarray, y: int, x: int) -> None:
        """(y, x) 处有一张牌，它和它的厚度边挡住的地方都看不见了。"""
        shown[max(0, y - 1) : max(0, y + N + OVER + 1), max(0, x - 1) : max(0, x + N + 1)] = False

    @staticmethod
    def _crossed(m: np.ndarray, dark: np.ndarray, own: np.ndarray | None) -> bool:
        """露出的部分有没有被一条深色的线贯穿，而图案本身（own）不该有。有就说明这里其实是两张牌的交界。"""
        for axis in (0, 1):
            n = m.sum(axis=axis)
            bad = (n >= 8) & ((m & dark).sum(axis=axis) >= 0.9 * n)
            if own is not None:
                bad &= (m & own).sum(axis=axis) < 0.5 * n
            if bad[3:-3].any():
                return True
        return False

    @staticmethod
    def _prepare(kinds: np.ndarray) -> tuple:
        """由变暗后的模板 kinds 算出比对时要用的东西。"""
        blank = np.median(kinds, axis=0)
        bright = blank[8:34, 3:5].max()
        common = kinds.std(axis=0).max(axis=2) < 8  # 不同图案之间没有差别的地方：描边和牌面边缘
        # 最外一圈会混进邻居或背景的颜色，圆角外露出的是背景，都不参与比较
        body = np.zeros((N, N), bool)
        body[1:-1, 1:-1] = True
        for cy, cx in ((0, 0), (0, N - 4), (N - 4, 0), (N - 4, N - 4)):
            body[cy : cy + 4, cx : cx + 4] = False
        # 描边有多深。描边挨着亮的草地时会被冲淡，所以门槛放在描边和牌面之间偏亮的地方
        rim = cv2.erode(blank.clip(0, 255).astype(np.uint8), np.ones((3, 3), np.uint8)).max(axis=2)
        rim = np.median(np.concatenate([rim[0, 4:-4], rim[4:-4, 0], rim[4:-4, -1]]))
        own, plate, stamps = kinds.max(axis=3) < 0.62 * bright, blank.clip(0, 255).astype(np.uint8), kinds.clip(0, 255).astype(np.uint8)
        return common, body, 0.4 * rim + 0.6 * bright, 0.62 * bright, own, plate, stamps

    @staticmethod
    def _split_overlaps(hits):
        """两张错开半格的暗牌可能拼出一个完整的未知轮廓。"""
        if not any(h[3].kind < 0 for h in hits):
            return hits
        reliable = [d for score, _, _, d in hits if d.kind >= 0 and d.seen >= .40
                    and score - .05 * d.seen >= 1.91]
        if not reliable:
            return hits
        return [h for h in hits if h[3].kind >= 0 or not any(
            abs(o.col - h[3].col) < TILE and abs(o.row - h[3].row) < TILE for o in reliable)]

    def _match(self, pic: np.ndarray, shown: np.ndarray, kinds: np.ndarray, todo: list, at: list, sheet: tuple | None = None, memo: dict | None = None):
        """拿变暗后的模板 kinds 去比对，从上往下一层层认。返回 (暗牌, 认出图案的那些是凭哪些像素认的)。

        memo：以前比对过的结论，露出来的还是那些像素、画面也没变就直接用。
        """
        common, body, inky, deep, own, plate, stamps = sheet or self._prepare(kinds)
        k3 = np.ones((3, 3), np.uint8)
        # 允许 1 像素的错位：模板颜色只要落在邻域的最暗~最亮之间就算吻合
        pic = pic.clip(0, 255).astype(np.uint8)
        low, high = cv2.erode(pic, k3), cv2.dilate(pic, k3)
        under = lambda p, v: cv2.inRange(p, (0, 0, 0), (float(np.ceil(v)) - 1,) * 3) > 0  # 三个颜色分量都小于 v
        line, dark = under(low, inky), under(pic, deep)  # line：1 像素以内有没有描边那样深的线
        floor, roof = np.maximum(low, self.TOL) - self.TOL, 255 - np.maximum(255 - high, self.TOL) + self.TOL  # 每个颜色分量的上下限

        def fits(stamp: np.ndarray, spot: tuple, part: np.ndarray) -> np.ndarray:
            """spot 处的 part 这些像素，有多大比例和 stamp 吻合。"""
            t = stamp[..., part, :]
            return ((t >= floor[spot][part]) & (t <= roof[spot][part])).all(axis=-1).mean(axis=-1)

        def judge(i: int, top: int) -> tuple[float, np.ndarray, int] | None:
            """第 i 个位置像不像有一张牌。返回 (多吻合, 凭哪些像素, 图案)。

            top > 0 表示假设它的顶部被上面那张牌的厚度边盖住了，最上面 top 行不参与比较。
            """
            y, x = at[i]
            spot = np.s_[y : y + N, x : x + N]
            m = shown[spot] & body
            m[:top] = False
            if m.sum() < 60:
                return None
            # 上、左、右三条描边，凡是没被挡住的地方都应该是深色。顶部被盖住时，上边那条是厚度边的底线
            here, ink = shown[spot], line[spot]
            up = max((ink[r, 4:-4][here[r, 4:-4]] for r in (range(OVER - 1, OVER + 3) if top else (0,))), key=lambda v: v.sum())
            rows = slice(max(4, top), -4)
            side = np.concatenate([ink[rows, c][here[rows, c]] for c in (0, -1)])
            edge = len(up) + len(side)
            if edge >= 10 and up.sum() + side.sum() < 0.85 * edge:
                return None
            rest, look = m & common, m & ~common
            plain = float(fits(plate, spot, rest)) if rest.any() else 1.0
            if plain < 0.94:
                return None
            f = fits(stamps, spot, look) if look.sum() >= 40 else np.zeros(len(kinds))
            k = int(np.argmax(f))
            lead = (f[k] - (np.partition(f, -2)[-2] if len(f) > 1 else 0.0)) * look.sum()
            sure = bool(f[k] > 0.9 and lead >= 12)
            if self._crossed(m, dark[spot], own[k] if sure else None):
                return None
            # 要么图案明显就是某一种，要么它自己的顶边和侧边都看得见（只看见一条边时，沿着边的方向定不下位置）
            if not (f[k] > 0.94 and lead >= 40) and (top or len(up) < 8 or len(side) < 8):
                return None
            # 图案对不上：要么是没见过的新图案，要么是上面还压着一张没认出来的牌。描边露得够多才敢说“有牌但不认识”
            if look.sum() >= 40 and not sure and f[k] < 0.85 and edge < 30:
                return None
            return plain + float(f[k]), m, k if sure else -1

        found, marks, alive = [], [], set(range(len(todo)))
        memo, count, last = {} if memo is None else memo, {}, {}  # 露出的像素只会越来越少，数目没变，结论就不变
        for depth in range(40):
            hits, open_ = [], self._count(shown, at, N).tolist()
            for i in sorted(alive):
                (y, x), n = at[i], open_[i]
                if count.get(i) != n:
                    seen, known = shown[y : y + N, x : x + N].tobytes(), memo.setdefault(todo[i], {})
                    if seen not in known:  # 顶部可能被同一层、还没认出来的牌的厚度边盖住，所以不行就照这个假设再试一次
                        known[seen] = judge(i, 0) or judge(i, TOP)
                    count[i], last[i] = n, known[seen]
                if got := last[i]:
                    hits.append((got[0] + 0.05 * n / N**2, i, got[1], Dim(*todo[i], got[2], n / N**2, depth)))
            if not hits:
                break
            # 暂缓的候选仍在 alive 中，下一层按剩余像素重新判断。
            hits = self._split_overlaps(hits)
            # 露得少的容易认错，所以每一轮只认露得多的，等它们占的地方扣掉以后再看剩下的
            most = max(h[3].seen for h in hits)
            layer: list[Dim] = []
            for _, i, m, d in sorted((h for h in hits if h[3].seen >= 0.6 * most), key=lambda h: -h[0]):
                if any(abs(o.col - d.col) < TILE and abs(o.row - d.row) < TILE for o in layer):
                    continue  # 同一层的牌不会互相重叠，留更吻合的
                layer.append(d)
                alive.discard(i)
                if d.kind >= 0:
                    marks.append((d.kind, *at[i], m))
            for d in layer:
                self._cover(shown, *at[todo.index((d.col, d.row))])
            found += layer
        return found, marks

    TOL = 16  # 像素颜色允许的误差（镜像视频流有压缩噪声）

    @staticmethod
    def lower_edges(strip, line, rough):
        """向下的盲堆只露出深绿色厚度边。描边可能落在下一格的第一像素。"""
        # 仅接受连续、等距、横向均匀的边，且最后一条外面已见亮背景。
        # 保留原识别器处理的上下左右纸面、单层和被遮挡的情况。
        if not 35 < line[3] < 86:
            return 0
        for i in range(8, len(line) - 5, 8):
            band = slice(i - 6, i - 2)
            r, g, b = strip[band].mean(axis=(0, 1))
            if not (45 < r < 98 and 70 < g < 128 and g > r + 15 and b < 38):
                return 0
            edge = i - 1 + int(np.argmin(line[i-1:i+2]))
            if (rough[band].max() > 10 or rough[edge] > 10
                    or line[edge] > .8 * line[band].mean()):
                return 0
            if line[i+3:i+6].min() > 135:
                if i == 8:
                    # 单条边没有重复间距作证，额外要求清晰描边和紧邻的草地。
                    r, g, b = strip[i+3:i+6].mean(axis=(0, 1))
                    if not (155 < r < 222 and g > 215 and 95 < b < 172
                            and line[edge] < .7 * line[band].mean()):
                        return 0
                return i // 8
        return 0

    def pile(self, img: np.ndarray, f: Face) -> tuple[int, tuple[int, int]]:
        """盲堆：亮牌一侧有一条条等宽的边，每条是下面的一张牌。返回 (下面几张, 方向)。"""
        g = self.grid
        s, reach = 8, 14  # 每个单位 8 个采样，最多数 14 张
        best, single = (0, (0, 0)), (0, (0, 0))
        x, y, side = f.x - g.margin, f.y - g.margin, TILE * g.unit
        paper = np.median(img[int(f.y + 0.3 * f.h) : int(f.y + 0.8 * f.h), int(f.x + 0.03 * f.w) : int(f.x + 0.1 * f.w)].reshape(-1, 3), axis=0)
        for dc, dr in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if dr:
                top = y - reach * g.unit if dr < 0 else y + side * (1 + OVER / N)
                strip = resample(img, x + side * 0.25, top, g.unit / s, 4 * s, reach * s)
            else:
                left = x - reach * g.unit if dc < 0 else x + side
                strip = resample(img, left, y + side * 0.25, g.unit / s, reach * s, 4 * s).swapaxes(0, 1)
            if dr < 0 or dc < 0:
                strip = strip[::-1]  # 统一成从亮牌往外数
            band = strip.mean(axis=2)
            line, rough = band.mean(axis=1), band.std(axis=1)
            # 只露出一条边：下面只有一张。整条都是均匀的暗牌面，外沿是描边
            tint = np.median(strip[1:5].reshape(-1, 3), axis=0) / np.maximum(paper, 1)
            if np.ptp(tint) < 0.1 and 0.3 < tint.mean() < 0.88 and rough[1:5].max() < 8 and line[5:9].min() < 0.7 * line[1:5].mean() and rough[5 + int(np.argmin(line[5:9]))] < 16:
                single = (1, (dc, dr))
            if dr == 1 and (depth := self.lower_edges(strip, line, rough)):
                if depth == 1:
                    single = (1, (dc, dr))
                elif depth > best[0]:
                    best = (depth, (dc, dr))
                continue
            seg = line.reshape(reach, s)
            ref = np.median(seg[:3], axis=0)
            # 每条边露出的是下面那张牌的外沿，所以描边（最暗处）在远离亮牌的一侧；
            # 反过来说明这些边属于对面那张牌
            if np.ptp(ref) < 20 or int(np.argmin(ref)) < s // 2:
                continue
            n = 0
            for k in range(reach):
                # 近侧要是同样的牌面颜色，远侧要有描边。最后一条的外面是背景，所以只看这两点。
                v = line[k * s : (k + 1) * s + 2]
                if rough[k * s : k * s + 6].mean() > 16 or np.abs(np.median(v[1:4]) - np.median(ref[1:4])) > 0.3 * np.ptp(ref):
                    break
                if v[3:].min() > ref.min() + 0.45 * np.ptp(ref):
                    break
                n += 1
            if n > best[0]:
                best = (n, (dc, dr))
        return best if best[0] >= 2 else single
