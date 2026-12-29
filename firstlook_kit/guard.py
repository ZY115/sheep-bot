"""Conservative single-step advice. Python only, with no library initialization.

A six-singleton tray cannot clear with one tap, even if every unseen card is
revealed. A known pair and a separate visible third copy give a two-tap exit.
This proves a local fact only. The host must re-observe after the first tap.
"""
from __future__ import annotations

from copy import copy

from .api import Advice, _assess, _kind, _legal, _valid


class SlotGuard:
    """Keep every legal ordinary first choice except a forced six-singleton tray.

    Only take an alternative when the first and second copies are available
    independently right now. No item, tap, permission, or image is handled here.
    """

    def advise(self, s, answer, pick: int | None) -> Advice:
        if pick is None or answer is None or not answer.options:
            return Advice(None, "defer", "no_ordinary_pick")
        if not s.out:
            s = copy(s)
            s.out = [0] * s.kinds if 0 < s.kinds <= 24 else []
        if not _valid(s):
            return Advice(None, "defer", "unsupported_observation")
        if not _legal(s, pick):
            return Advice(None, "defer", "invalid_original")
        n, clear, six = _assess(s, pick)
        if not six:
            return Advice(pick, "keep", "original", suggested=pick,
                          next_slots=n, visible_clear=clear)

        # Neither a previously planned route nor a restored tile is overruled.
        if s.held < 0 and answer.options[0].route_moves < 0:
            # Use only options already proposed by the host, in its own order.
            # Deduplicate a repeated negative ID for a reserve of equal faces.
            choices = tuple(dict.fromkeys(
                o.tile for o in answer.options
                if _legal(s, o.tile) and _kind(s, o.tile) in s.bar
                and _assess(s, o.tile)[1]
            ))
            if choices:
                return Advice(choices[0], "replace", "visible_pair",
                              suggested=choices[0], next_slots=6,
                              visible_clear=True, pair_alternatives=choices)
        return Advice(None, "review", "six_distinct", suggested=pick,
                      next_slots=6, visible_clear=False)
