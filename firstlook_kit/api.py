"""OneFlex. Suggest one ordinary action on the current public board only."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Literal

from ._native import library
from .adviser.reader import Reader
from .returns.return_api import public


@dataclass(frozen=True, slots=True)
class Advice:
    """Only pick is a candidate for host validation. None means no tap advice."""
    pick: int | None
    status: Literal["keep", "replace", "review", "defer"]
    reason: str
    once: bool = True
    # Diagnostic only, including the original research output before the stop guard.
    suggested: int | None = None
    same_face: int | None = None
    release: int = 0
    peak: int = -1
    next_slots: int | None = None
    visible_clear: bool | None = None
    # Optional inspection aid, never automatic. Each member has a visible follow-up.
    pair_alternatives: tuple[int, ...] = ()


def _kind(s, index):
    return s.tiles[index].kind if index >= 0 else -1 - index


def _legal(s, index):
    if type(index) is not int or not -s.kinds <= index < len(s.tiles):
        return False
    if index >= 0:
        t = s.tiles[index]
        if not t.lit or s.held == index or not 0 <= t.kind < s.kinds:
            return False
    elif s.out[-1 - index] <= 0:
        return False
    return len(s.bar) < 6 or s.bar.count(_kind(s, index)) == 2


def _valid(s):
    if not 0 < s.kinds <= 24 or len(s.out) != s.kinds or len(s.bar) > 6:
        return False
    if not -1 <= s.held < len(s.tiles):
        return False
    if s.held >= 0 and not s.tiles[s.held].lit:
        return False
    if any(type(k) is not int or not 0 <= k < s.kinds for k in s.bar):
        return False
    if any(type(v) is not int or v < 0 for v in s.out):
        return False
    for tile in s.tiles:
        if tile.lit and tile.kind < 0:
            return False
        if any(type(x) is not int for x in (tile.x, tile.y, tile.z, tile.kind, tile.pile)):
            return False
    # The table deliberately declines all held frames. Validate their shape
    # separately, then leave the original ban intact for Reader and _legal.
    check = copy(s) if s.held >= 0 else s
    if s.held >= 0:
        check.held = -1
    return public(check) is not None


def _assess(s, pick):
    """Post-tap tray and known immediate clear, ignoring all newly revealed tiles."""
    kind = _kind(s, pick)
    tray = list(s.bar)
    if tray.count(kind) == 2:
        tray = [k for k in tray if k != kind]
    else:
        tray.append(kind)
    pairs = {k for k in tray if tray.count(k) == 2}
    clear = any(t.lit and i != pick and t.kind in pairs for i, t in enumerate(s.tiles))
    clear = clear or any(s.out[k] > int(pick == -1 - k) for k in pairs)
    return len(tray), clear, len(tray) == 6 and not pairs


class OneFlex:
    """One instance per decision thread. Does not start a solver or execute actions."""

    def __init__(self):
        self._reader = Reader(library(), "Flexible")

    def advise(self, s, answer, pick: int | None) -> Advice:
        """Use the same Situation, Answer and host-approved ordinary pick.

        Never pass an item, a revival move or a pick from a previous observation.
        A changed first action need not be among the solver's truncated options.
        Always discard the rest of the old line and observe again after one tap.
        """
        if pick is None or answer is None or not answer.options:
            return Advice(None, "defer", "no_ordinary_pick")
        if not s.out:
            # solver.Situation defaults to [] for an empty reserve.
            s = copy(s)
            s.out = [0] * s.kinds if 0 < s.kinds <= 24 else []
        if not _valid(s):
            return Advice(None, "defer", "unsupported_observation")
        if not _legal(s, pick):
            return Advice(None, "defer", "invalid_original")
        hint = self._reader.advise(s, answer, pick)
        if not _legal(s, hint.pick):
            return Advice(None, "defer", "invalid_suggestion")
        n, clear, six = _assess(s, hint.pick)
        info = dict(suggested=hint.pick, same_face=hint.same_face, release=hint.release,
                    peak=hint.peak, next_slots=n, visible_clear=clear)
        if six:
            # A guaranteed alternative needs a pair AND a second visible copy.
            # Leave any stored complete route or post-undo restriction untouched.
            choices = ()
            if s.held < 0 and answer.options[0].route_moves < 0:
                ranked = {o.tile: i for i, o in enumerate(answer.options)}
                ids = (i for i in range(-s.kinds, len(s.tiles)) if _legal(s, i))
                choices = tuple(sorted(
                    (i for i in ids if _kind(s, i) in s.bar and _assess(s, i)[1]),
                    key=lambda i: (ranked.get(i, len(ranked) + len(answer.options)), i),
                ))
            return Advice(None, "review", "six_distinct", pair_alternatives=choices, **info)
        changed = hint.pick != pick
        if answer.options[0].route_moves >= 0:
            reason = "planned_route"
        elif s.held >= 0:
            reason = "after_undo"
        elif hint.peak >= 0:
            reason = "release_route"
        elif changed:
            reason = "same_face_position"
        else:
            reason = "original"
        return Advice(hint.pick, "replace" if changed else "keep", reason, **info)
