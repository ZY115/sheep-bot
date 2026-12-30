"""Frozen single-frame advice with the same checks and clock as Resume 1.0.0."""
from collections import Counter

from resume_kit import Advice, Resume, __version__ as resume_version
from resume_kit.forward.recommend import Advice as Plan, creates_six
from resume_kit.public_risk.suggest import Suggestion


def _kind(s, i):
    return s.tiles[i].kind if i >= 0 else -1 - i


def _stock(s):
    counts = Counter(t.kind for t in s.tiles if t.lit)
    counts.update(s.bar)
    counts.update({k: v for k, v in enumerate(s.out) if v})
    return counts


def _plentiful(s):
    """Count visible sets. Only the intermediate case can rely on identified dim faces."""
    bright = sum(t.lit for t in s.tiles)
    if bright >= 18:
        return True
    triples = sum(v // 3 for v in _stock(s).values())
    if bright >= 12 and triples >= 3:
        return True
    if bright < 10 or triples < 2:
        return False
    read = sum(not t.lit and t.kind >= 0 and t.x < 1000 for t in s.tiles)
    unknown = sum(t.kind < 0 and t.x < 1000 for t in s.tiles)
    return read >= bright and 2 * unknown + len(s.fog) <= 2 * read


def _fixed(s, answer, i):
    return (s.held >= 0 or answer.options[0].route_moves >= 0 or
            any(o.tile == i and o.route_moves >= 0 for o in answer.options))


def _ordinary(s, i):
    return Plan(i, True, i, 0, -1, 0, creates_six(s, i))


def _keep(s, i, tick):
    return Suggestion(i, tick, "keep", 0., creates_six(s, i))


class _Rules:
    """Use a separate instance on each thread. No game state enters the next decision."""

    def __init__(self, old, position_only):
        self.old = old
        self.position_only = position_only
        self.stats = Counter()  # Aggregate diagnostics only. Never consulted by the policy.

    def location(self, s, answer, pick):
        face = _kind(s, pick)
        copies = [j for j, t in enumerate(s.tiles) if t.lit and t.kind == face]
        if s.out[face]:
            copies.append(-1 - face)
        if len(copies) < 2:
            return pick
        scores = self.old.base.scores(s)
        if not scores:
            return pick
        rank = {o.tile: j for j, o in enumerate(answer.options)}
        best = max(copies, key=lambda j: (scores.get(j, 0.), j == pick, -rank.get(j, 1000 + j)))
        if scores.get(best, 0.) - scores.get(pick, 0.) > 0.5:
            return best
        return pick

    def first(self, s, answer, pick):
        if _fixed(s, answer, pick):
            return _ordinary(s, pick)
        if not self.position_only:
            rich = _plentiful(s)
            self.stats["rich" if rich else "thin"] += 1
            if rich:
                return self.old.first(s, answer, pick)
        chosen = self.location(s, answer, pick)
        if _kind(s, chosen) != _kind(s, pick):
            raise ValueError("Location ranking changed the requested face")
        return _ordinary(s, chosen)

    def refine(self, s, answer, pick, tick, *, spent, protected):
        if self.position_only or _fixed(s, answer, pick):
            return _keep(s, pick, tick)
        return self.old.refine(s, answer, pick, tick, spent=spent, protected=protected)


class _Adviser(Resume):
    _position_only = False

    def __init__(self):
        if resume_version != "1.0.0":
            raise RuntimeError("Choice requires the verified Resume 1.0.0 reader API")
        super().__init__()
        self._reader = _Rules(self._reader, self._position_only)


class Choice(_Adviser):
    """Use visible opportunities to decide when a change of face is appropriate."""


class Position(_Adviser):
    """Rank equivalent copies only. A host veto always retains control."""

    _position_only = True

    def advise(self, s, answer, original_pick, *, tick, spent, check=None):
        result = super().advise(s, answer, original_pick, tick=tick, spent=spent, check=check)
        if result.pick is not None and _kind(s, result.pick) != _kind(s, original_pick):
            return Advice(None, "review", "host_changed_face", tick)
        return result
