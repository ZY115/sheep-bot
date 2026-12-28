"""Narrow impossibility checks for the last item of a non-revival game."""
from .inventory import MOVE, SHUFFLE, UNDO, after_undo


def pointless(s, used, usable, *, allow_revive):
    """Return the last unusable resource only when the tray proves no escape.

    Assumes the current bright set is complete. Do not apply when any future
    item could alter the tray, including a conditional revival.
    """
    if (allow_revive or len(s.bar)!=6 or MOVE not in used or len(usable)!=1
            or any(k<0 or k>=s.kinds for k in s.bar) or s.fog
            or any(t.lit and t.kind<0 for t in s.tiles)):
        return None
    if usable=={SHUFFLE} and UNDO in used and len(set(s.bar))==6:
        # No amount of reordering can supply two taps in a single space.
        return SHUFFLE
    if usable=={UNDO} and SHUFFLE in used:
        q=after_undo(s)
        if q is None or len(set(q.bar))!=5:
            return None
        # Returning a tile can only cover other tiles. Overestimate the
        # first-tap choices by keeping all currently bright cards plus the
        # returned card (even though the policy avoids an immediate retap).
        free={t.kind for t in s.tiles if t.lit}
        free.update(k for k,n in enumerate(s.out) if n)
        free.add(s.last_kind)
        if free.isdisjoint(q.bar):
            return UNDO
    return None
