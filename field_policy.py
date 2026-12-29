"""Public-board decisions only. No device, level database or hidden deal input."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, permutations
import re

import cv2
import numpy as np

from items import buttons, lit_playfield
from world import overlap
from solver import push


@dataclass
class Rhythm:
    """Session-local feedback, reset on each board. Never relax the safety checks."""
    cap: int = 6
    streak: int = 0

    def feedback(self, requested, sent, accepted, verdict):
        previous = self.cap
        if not sent and not accepted and verdict == "复核":
            # No contact reached the phone. This is a vision retry, not a
            # measurement of how many touches the phone can deliver.
            self.streak = 0
            return False
        if verdict in ("漏点", "没点中", "有出入") or sent != accepted:
            self.cap, self.streak = 2, 0
        elif requested > sent:
            self.cap, self.streak = max(2, min(self.cap - 1, sent + 1)), 0
        elif sent and verdict in ("点中", "看清") and self.cap < 6:
            self.streak += 1
            if self.streak >= 2:
                self.cap, self.streak = min(6, self.cap + 2), 0
        return previous != self.cap


def partial_tray(shown, expected):
    """Only one or two missing symbols in order. This permits waiting, never a tap."""
    if not 5 <= len(expected) <= 6 or not 0 < len(expected)-len(shown) <= 2:
        return False
    pending = iter(expected)
    return all(k >= 0 and k in pending for k in shown)


def safe_window(base, airborne, upcoming):
    """No credit for a disappearing triple. Cover every drop and landing order.

    The previous stable row is fixed. With at most six physical cards only
    six distinct icons can strand the tray. With seven, a lost tap leaves at
    most six. If all arrive, any one of the moving icons may be last, so
    *each* must complete its own triple. A clearance before that only helps.
    """
    moving = (*airborne, *upcoming)
    counts = Counter((*base, *moving))
    size = len(base) + len(moving)
    if (not upcoming or size > 7 or len(counts) >= 6 or len(base) > 6
            or any(k < 0 for k in counts) or any(n > 2 for n in Counter(base).values())):
        return False
    return size <= 6 or all(counts[k] == 3 for k in moving)


def bounded_group(base, upcoming):
    """Upper bound for every subset, prefix and order of up to six clicks.

    Only for an agreed or source-confirmed base. Accepted triples clear
    immediately. For each kind the worst possible residue is therefore at
    most two, and never more than the total available of that kind. If their
    sum is at most six, a full seventh slot cannot survive any prefix. Also
    exclude six distinct icons even when their sum fits. No timing premise.
    """
    if not 1<=len(upcoming)<=6 or len(base)>6 or any(n>2 for n in Counter(base).values()):
        return False
    counts=Counter((*base,*upcoming))
    return (len(counts)<6 and all(type(k) is int and k>=0 for k in counts)
            and sum(min(2,n) for n in counts.values())<=6)


def below_flight(previous, target):
    """A lower target in the first tile or two of a descending sprite."""
    x,y = previous.center
    u,v = target.center
    return .55*previous.h <= v-y <= 1.8*previous.h and abs(u-x) < .75*previous.w


def possible_pass(previous, target):
    """Coarse rejection filter for looking upstream of the next target."""
    x,y = previous.center
    u,v = target.center
    return (v-y >= .55*previous.h and abs(u-x)<=previous.w+1.15*(v-y))


def approaching(previous, moving, target):
    """Motion extrapolation is only a veto, never evidence of a click.

    Match an observed moving face to a possible source. Its centre can
    cross the destination between the latest image and phone touch-down.
    Work in face units. No assumed insertion slot or absolute frame rate.
    """
    x,y = previous.center
    a,b = moving.center
    u,v = target.center
    rise = b-y
    remaining = v-b
    if (moving.kind not in (-1,previous.kind) or not possible_pass(previous,target)
            or rise < .25*previous.h or not -.48*target.h <= remaining <= 3.1*target.h
            or abs(a-x)>1.15*rise+.15*previous.w):
        return False
    projected = a+(a-x)*max(0.,remaining)/rise
    return (abs(projected-u)<.82*target.w
            or abs(a-u)<.60*target.w and remaining<.8*target.h)


def order_extras(faces, chosen, extra, *, rail=None, base=()):
    """Order only interchangeable additions. Retain the solver's full prefix."""
    def score(order):
        row = [*chosen,*order]
        start = len(row)-len(order)
        direct = sum((3 if j==i-1 else 1) for i in range(start,len(row))
                     for j in range(max(0,i-2),i) if below_flight(faces[row[j]],faces[row[i]]))
        if not rail:
            return direct,0
        # Estimate paths only to break ties between interchangeable orders.
        # Actual insertions can shift. The next live frame has the final veto.
        cx,ty,pitch = rail
        tray = list(base)
        crossings = 0
        for j,idx in enumerate(row):
            f = faces[idx]
            x,y = f.center
            slot = len(tray)-tray[::-1].index(f.kind) if f.kind in tray else len(tray)
            tx = cx+(slot-3)*pitch
            tray = push(tray,f.kind)
            if ty<=y:
                continue
            for i in range(max(j+1,start),min(j+5,len(row))):
                u,v = faces[row[i]].center
                gap = i-j
                if not max(.55,.75*gap-1.)*f.h <= v-y <= (1.6*gap+.5)*f.h:
                    continue
                distance = abs(x+(tx-x)*(v-y)/(ty-y)-u)/f.w
                crossings += max(0.,1.-distance)/(i-start+1)
        return direct,crossings
    if len(extra)<2 or len(extra)>3 or len({faces[j].kind for j in extra})!=1:
        return extra
    return min(permutations(extra),key=score)


def flight_history(hits, taken, current, clearing):
    """Rebuild from the last agreed tray. Never derive a slot from a timer."""
    if not hits or len(hits) != len(taken):
        return None
    base = list(hits[0][2])
    row, kinds, triples = base, [], []
    for (_, kind, before), f in zip(hits, taken):
        if (row != before or not f.sure or f.kind != kind or kind < 0
                or len(row) > 6 or len(row) == 6 and row.count(kind) != 2):
            return None
        if row.count(kind) == 2:
            triples.append(kind)
        kinds.append(kind)
        row = push(row, kind)
    if (row != current or triples != [k for k, _ in clearing]
            or len(base) + len(kinds) != len(current) + 3 * len(clearing)):
        return None
    return base, kinds



def fifth_base(hits, current):
    """One dispatched ordinary card since the last reconciliation. No assumed clear."""
    if len(current) != 5 or len(hits) != 1:
        return None
    _, k, old = hits[0]
    if len(old) != 4 or k < 0 or push(old, k) != current:
        return None
    return tuple(old)


def safe_bridge(old, current, kind):
    # Even a dropped fifth tap must leave a pair or a clear. Never use this
    # when the next pick would be a new singleton or requires a released slot.
    if old is None or len(old) != 4 or len(current) != 5 or kind not in current:
        return False
    if not any(push(list(old), k) == current for k in set(current)):
        return False
    return all(len(after) <= 5 or (len(after) == 6 and len(set(after)) < 6)
               for after in (push(list(old), kind), push(current, kind)))


@dataclass(frozen=True)
class FlightBridge:
    """A single next action with five or six occupied slots, no pending clear.

    A missing or reordered delivery must leave a safe physical prefix.
    No disappearing triple is treated as available space. The possible
    partial rows are evidence for checking a frame, never a new game state.
    """
    base: tuple
    moving: tuple
    expected: tuple

    @classmethod
    def from_hits(cls, hits, taken, current):
        if len(current) not in (5,6) or not 1 <= len(taken) <= 3:
            return None
        history = flight_history(hits, taken, current, [])
        if not history:
            return None
        base, moving = history
        if len(current) == 6 and (len(set(moving)) != 1 or current.count(moving[0]) != 2):
            return None
        if any(k < 0 for k in current) or len(set(current)) >= 6:
            return None
        return cls(tuple(base), tuple(moving), tuple(current))

    def permits(self, kind):
        if kind not in self.expected or not safe_window(self.base,self.moving,[kind]):
            return False
        if len(self.expected)==6:
            # The only allowed seventh is the last of this very set.
            return self.expected.count(kind)==2 and all(k==kind for k in self.moving)
        return True

    def obscured(self, row):
        """Allows another observation only. No claim that a press arrived."""
        if not row or any(k<0 for k in row):
            return False
        for order in permutations(self.moving):
            projected = list(self.base)
            for k in order:
                projected = push(projected,k)
            pending = iter(projected)
            if 0<=len(projected)-len(row)<=2 and all(k in pending for k in row):
                return True
        return False

    def observed(self, row):
        # At most 3! orders. An obscured stable base, a foreign icon, a
        # fourth of a kind or a reordered base always forces reconciliation.
        amount = len(row) - len(self.base)
        if not 0 <= amount <= len(self.moving):
            return False
        for order in permutations(self.moving, amount):
            projected = list(self.base)
            for k in order:
                projected = push(projected,k)
            if row == projected:
                return True
        return False


def projected_sets(s, chosen, options, eligible, kind, need, *, alternatives=48):
    """Score complete groups by the next visible clear and known support.

    Only original visible options can be dispatched. Covered tiles are useful
    to compare continuations, never as targets. No invented unknown kinds.
    """
    if not 1 <= need <= 3:
        return []
    ids = [i for i in dict.fromkeys(options) if eligible(i)
           and (kind is None or s.tiles[i].kind == kind)]
    by_kind = {}
    for i in ids:
        by_kind.setdefault(s.tiles[i].kind, []).append(i)
    # Round robin across icons so a frequent one cannot consume the whole budget.
    streams = [iter(combinations(row, need)) for row in by_kind.values() if len(row) >= need]
    candidates = []
    for _ in range(alternatives):
        any_left = False
        for stream in streams:
            group = next(stream, None)
            if group is None:
                continue
            any_left = True
            if all(eligible(i, group[:j]) for j, i in enumerate(group)):
                candidates.append(group)
            if len(candidates) >= alternatives:
                break
        if not any_left or len(candidates) >= alternatives:
            break
    if len(candidates) < 2:
        return candidates

    lit = {i for i, t in enumerate(s.tiles) if t.lit and t.x < 1000}
    possible = set(chosen).union(*candidates)
    # Only immediately underlying faces. A deeper layer or fog never counts
    # as another already available move.
    exposed = []
    for t in s.tiles:
        if t.lit or t.x >= 1000 or t.kind < 0 or t.pile > 0:
            continue
        blockers = {i for i in lit if s.tiles[i].z > t.z and
                    overlap((t.x,t.y), (s.tiles[i].x,s.tiles[i].y))}
        if (blockers and blockers <= possible and not any(
                not u.lit and u.z > t.z and overlap((t.x,t.y),(u.x,u.y)) for u in s.tiles)):
            exposed.append((blockers, t.kind))
    available = Counter(s.tiles[i].kind for i in lit if s.tiles[i].pile <= 0)
    def score(extra):
        gone = set(chosen).union(extra)
        left = available.copy()
        tray = list(s.bar)
        for i in (*chosen, *extra):
            k = s.tiles[i].kind
            tray = push(tray, k)
            left[k] -= 1
        gained = [k for blockers, k in exposed if blockers <= gone]
        left.update(gained)
        paired = Counter(tray)
        # Prefer routes that can free actual occupied slots before another
        # blind draw. Only credit a next set that fits this projected tray.
        exits = [paired[k] for k, n in left.items() if n + paired[k] >= 3
                 and len(tray) + 3 - paired[k] <= 7]
        return (max(exits, default=-1), len(exits), len(gained))
    return sorted(candidates, key=score, reverse=True)


@dataclass(frozen=True)
class BoardHeader:
    """Separate the permission scope from the actual move policy."""
    level: tuple | None
    area: tuple = ()
    patch: object = None
    custom_id: str | None = None

    @classmethod
    def identify(cls, img, stage, read):
        level = stage(img)
        if level in ((1,2),(2,2)):
            return cls(level)
        if not lit_playfield(img) or not buttons(img):
            return None
        # OCR is confined to the board title and runs once. Save just the
        # current title's pixels in memory, without any list of level IDs.
        h, w = img.shape[:2]
        x, y = round(.25*w), round(.078*h)
        region = img[y:round(.15*h),x:round(.75*w)]
        words = read(region)
        labels = [t for t in words if re.fullmatch(r"关卡[:：]?[0-9]{3,10}", t.text)]
        if len(labels) != 1:
            return None
        t = labels[0]
        if (t.w < .11*w or t.h < .006*h or
                abs(x+t.x+t.w/2-w/2) > .085*w or abs(y+t.y+t.h/2-.114*h) > .026*h):
            return None
        box = np.s_[max(0,y+int(t.y)-2):y+round(t.y+t.h)+2,
                    max(0,x+int(t.x)-2):x+round(t.x+t.w)+2]
        patch = cv2.cvtColor(img[box],cv2.COLOR_RGB2GRAY)
        if not (.02 < (patch > 175).mean() < .60 and (patch < 65).mean() > .30):
            return None
        return cls(None, box, patch, re.search(r"[0-9]+",t.text).group())

    def matches(self, img, stage):
        if self.level is not None:
            return stage(img) == self.level
        if self.patch is None or stage(img) is not None:
            return False
        area = img[self.area]
        if area.shape[:2] != self.patch.shape:
            return False
        delta = cv2.absdiff(cv2.cvtColor(area, cv2.COLOR_RGB2GRAY),self.patch)
        # A digit changing locally matters even when most of the title is identical.
        return float(delta.mean()) < 4 and not np.any(cv2.blur(delta,(7,7)) > 55)
