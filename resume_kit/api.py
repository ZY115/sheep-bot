"""Suggest at most one ordinary tap. The host owns inventory, checks, and execution."""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from ._native import library
from .forward.recommend import creates_six
from .public_risk.resume import Resume as _Reader
from .returns.return_api import public


@dataclass(frozen=True, slots=True)
class Advice:
    pick: int | None
    status: Literal["keep", "replace", "review", "defer"]
    reason: str
    next_tick: int
    once: bool = True


def _legal(s, i):
    if type(i) is not int or not -s.kinds <= i < len(s.tiles):
        return False
    if i >= 0:
        t = s.tiles[i]
        if not t.lit or s.held == i or not 0 <= t.kind < s.kinds:
            return False
        kind = t.kind
    else:
        kind = -1 - i
        if s.out[kind] <= 0:
            return False
    return len(s.bar) < 6 or s.bar.count(kind) == 2


def _snapshot(s, answer):
    """Normalize only the solver's documented empty reserve representation."""
    ints = lambda seq: all(type(x) is int for x in seq)
    if type(s.kinds) is not int or not 0 < s.kinds <= 24 or not answer.options:
        return None
    if s.out == [] or s.out == ():
        s = copy(s)
        s.out = [0] * s.kinds
    if not ints(s.out) or not ints(s.bar) or sum(s.out) > 3 or any(x < 0 for x in s.out):
        return None
    if type(s.held) is not int or not -1 <= s.held < len(s.tiles):
        return None
    if s.held >= 0 and not s.tiles[s.held].lit:
        return None
    if s.mixed not in (False, True):
        return None
    for t in s.tiles:
        if not ints((t.kind, t.x, t.y, t.z, t.pile)) or t.lit not in (False, True):
            return None
        if t.lit and t.kind < 0:
            return None
    if any(len(p) != 4 or not ints(p) for p in s.past):
        return None
    if any(len(p) != 2 or not ints(p) for p in s.fog):
        return None
    # The geometric table itself does not consume a post-undo frame.
    probe = s
    if s.held >= 0:
        probe = copy(s)
        probe.held = -1
    if public(probe) is None:
        return None
    for v in answer.options:
        if not ints((v.tile, v.route_moves, v.runs)) or v.runs < 0:
            return None
        if not -s.kinds <= v.tile < len(s.tiles):
            return None
        if v.tile < 0 and not s.out[-1-v.tile]:
            return None
        if not all(isfinite(x) and abs(x) < 1e30 for x in (v.win, v.value, v.runs)):
            return None
    return s


class Resume:
    """One reader per decision thread. The caller commits ticks after confirmed taps."""

    def __init__(self):
        self._reader = _Reader(library())

    def advise(self, s, answer, original_pick: int | None, *, tick: int, spent: bool,
               check: Callable[[int], int | None] | None = None) -> Advice:
        """Rate an already approved ordinary move using one current observation.

        check(i) may return a checked ordinary index, or None to keep control.
        It must not tap, spend items, alter the inputs, or update any counters.
        The host still validates the returned move before any actual action.
        """
        if type(tick) is not int or tick < 0 or type(spent) is not bool:
            raise ValueError("Expected nonnegative tick and an explicit boolean spent")
        if original_pick is None or answer is None:
            return Advice(None, "defer", "no_ordinary_action", tick)
        try:
            s = _snapshot(s, answer)
        except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
            s = None
        if s is None:
            return Advice(None, "defer", "unsupported_observation", tick)
        if not spent and (s.mixed or any(s.out)):
            return Advice(None, "defer", "missing_item_history", tick)
        if not _legal(s, original_pick):
            return Advice(None, "defer", "invalid_original", tick)
        first = self._reader.first(s, answer, original_pick)
        if not _legal(s, first.pick):
            return Advice(None, "review", "invalid_first", tick)
        pick = first.pick if check is None else check(first.pick)
        if not _legal(s, pick):
            return Advice(None, "review", "first_not_approved", tick)
        corrected = pick != first.pick
        hint = self._reader.refine(s, answer, pick, tick, spent=spent,
                                   protected=spent and corrected)
        if not _legal(s, hint.pick):
            return Advice(None, "review", "invalid_refinement", tick)
        if hint.pick != pick and check is not None:
            revised = check(hint.pick)
            if not _legal(s, revised) or revised != hint.pick:
                return Advice(None, "review", "refinement_not_approved", tick)
        if hint.six or creates_six(s, hint.pick):
            return Advice(None, "review", "six_distinct", tick)
        if hint.pick != pick:
            reason = "risk"
        elif corrected:
            reason = "host_choice"
        elif first.pick != original_pick:
            reason = "position_or_release"
        else:
            reason = "original"
        status = "keep" if hint.pick == original_pick else "replace"
        return Advice(hint.pick, status, reason, hint.next_tick)
