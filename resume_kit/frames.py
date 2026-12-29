"""Optional ordered-frame adapter. It never captures frames or dispatches input."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from .api import Advice, Resume


def _key(s):
    # Preserve order: identical kinds at different positions are distinct actions.
    return (
        tuple((t.x, t.y, t.z, t.kind, t.pile, t.lit) for t in s.tiles),
        tuple(s.bar), s.kinds, tuple(s.out), s.held, s.mixed,
        tuple(map(tuple, s.past)), tuple(map(tuple, s.fog)),
        tuple(s.cleared), s.hidden, s.last, s.last_kind,
        s.moves, s.shuffles, s.undos,
    )


@dataclass(frozen=True, eq=False, slots=True)
class Turn:
    frame: int
    state: object
    tick: int
    spent: bool

    def suggest(self, reader: Resume, answer, original_pick, *, check=None) -> Proposal:
        result = reader.advise(self.state, answer, original_pick, tick=self.tick,
                               spent=self.spent, check=check)
        return Proposal(self, result)


@dataclass(frozen=True, eq=False, slots=True)
class Proposal:
    turn: Turn
    advice: Advice


class FrameGate:
    """Use one gate per game. Serialize gate methods on the host event loop.

    Solve a Turn's copied state on a worker if needed. The newest stable
    observation must still agree when reserving an action. Readback and
    confirmation of the physical target remain the host's responsibility.
    """

    def __init__(self, *, tick=0, spent=False, after_frame=-1):
        if type(tick) is not int or tick < 0 or type(spent) is not bool:
            raise ValueError("Bad episode context")
        if type(after_frame) is not int or after_frame < -1:
            raise ValueError("Bad frame watermark")
        self.tick, self.spent = tick, spent
        self._last = after_frame
        self._turn = self._key = self._pending = None

    def observe(self, frame: int, state, *, stable: bool) -> Turn | None:
        if type(frame) is not int or frame <= self._last:
            return None
        self._last = frame
        if self._pending is not None:
            return None
        if stable is not True or state is None:
            self._turn = self._key = None
            return None
        key = _key(state)
        if self._key == key:
            return None
        self._key = key
        self._turn = Turn(frame, deepcopy(state), self.tick, self.spent)
        return self._turn

    def reserve(self, proposal: Proposal) -> bool:
        """Call immediately before the host sends a checked tap, at most once."""
        turn, advice = proposal.turn, proposal.advice
        if self._pending is not None or turn is not self._turn or advice.pick is None:
            return False
        if advice.status not in ("keep", "replace") or _key(turn.state) != self._key:
            return False
        if advice.next_tick not in (self.tick, self.tick + 1):
            return False
        self._pending = proposal, self._last
        return True

    def confirm(self, proposal: Proposal, *, after_frame: int, frame: int,
                accepted_pick: int, state, stable: bool) -> bool:
        """Only call on a host-confirmed tap with its settled post-action state."""
        if self._pending is None or self._pending[0] is not proposal:
            return False
        if type(frame) is not int or type(after_frame) is not int:
            return False
        if not self._pending[1] <= after_frame < frame or frame < self._last:
            return False
        if stable is not True or state is None or type(accepted_pick) is not int:
            return False
        if accepted_pick != proposal.advice.pick or _key(proposal.turn.state) != self._key:
            return False
        prior = proposal.turn.state
        k = prior.tiles[accepted_pick].kind if accepted_pick >= 0 else -1 - accepted_pick
        hand = Counter(prior.bar)
        hand[k] += 1
        if hand[k] == 3:
            del hand[k]
        if Counter(state.bar) != hand:
            return False
        reserve = Counter({i: n for i, n in enumerate(prior.out) if n})
        if accepted_pick < 0:
            reserve[k] -= 1
        if reserve != Counter({i: n for i, n in enumerate(state.out) if n}):
            return False
        self.tick = proposal.advice.next_tick
        self._last = frame
        self._pending = self._turn = self._key = None
        return True

    def item_confirmed(self, frame: int) -> None:
        """Invalidate outstanding calculations after an independently confirmed item."""
        if self._pending is not None or type(frame) is not int or frame < max(0, self._last):
            raise ValueError("Resolve pending actions and confirm the current item first")
        self._last = frame
        self.spent = True
        self._turn = self._key = None
