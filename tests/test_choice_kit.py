"""Offline contract checks. No captures, real games, solver calls or training library."""
from copy import deepcopy
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock

from resume_kit import FrameGate
from resume_kit.forward.recommend import Advice as Plan
from resume_kit.public_risk.suggest import Suggestion
from choice_kit import Choice, Position
from choice_kit import policy


def tile(face, i, lit=True):
    return Record(kind=face, x=12*i, y=0, z=10, pile=0, lit=lit)


def frame(faces=(0, 0, 1), tray=(), kinds=15):
    return Record(tiles=[tile(k, i) for i, k in enumerate(faces)], kinds=kinds,
                  held=-1, bar=list(tray), out=[0]*kinds, past=[], fog=[], mixed=False,
                  cleared=[], hidden=-1, last=-1, last_kind=-1, moves=0, shuffles=0, undos=0)


def answer(*indices, solved=None):
    return Record(options=[Record(tile=i, route_moves=4 if i == solved else -1, runs=32,
                                  win=0.1, value=1.0) for i in indices])


def adviser(cls, rules):
    reader = cls.__new__(cls)
    reader._reader = rules
    return reader


def rules(*, position_only=False, values=None):
    scores = {0: 4., 1: 10.} if values is None else values
    estimator = Mock()
    estimator.scores.side_effect = lambda s: dict(scores)
    base = Mock()
    base.base = estimator
    return policy._Rules(base, position_only)


class TestSupply(unittest.TestCase):
    def test_visible_stock_includes_reserve_and_tray(self):
        s = frame(range(12), (0, 0, 1, 1))
        self.assertFalse(policy._plentiful(s))
        s.out[2] = 2
        self.assertTrue(policy._plentiful(s))
        s.tiles.pop()
        self.assertFalse(policy._plentiful(s))

    def test_evidence_needed_in_intermediate_region(self):
        s = frame(range(10), (0, 0, 1, 1))
        self.assertFalse(policy._plentiful(s))
        s.tiles += [tile(i, 10+i, False) for i in range(10)]
        self.assertTrue(policy._plentiful(s))
        s.fog = [(i, 0) for i in range(21)]
        self.assertFalse(policy._plentiful(s))
        s.fog.clear()
        s.tiles[-1].kind = -1
        self.assertFalse(policy._plentiful(s))

    def test_many_lit_cards_and_few_lit_cards(self):
        self.assertTrue(policy._plentiful(frame([i % 15 for i in range(18)])))
        self.assertFalse(policy._plentiful(frame([0]*3 + [1]*3 + [2]*3)))


class TestAdvice(unittest.TestCase):
    def test_invalid_or_incomplete_never_calls_model(self):
        engine = Mock()
        api = adviser(Choice, engine)
        def score(s, a, i, spent=False):
            return api.advise(s, a, i, tick=5, spent=spent)
        s, a = frame(), answer(0, 1)
        self.assertEqual(score(s, None, None).status, "defer")
        self.assertEqual(score(s, a, -1).status, "defer")
        s.out[0] = 1
        self.assertEqual(score(s, a, -1).reason, "missing_item_history")
        s.out[0] = 0
        s.tiles[0].kind = -1
        self.assertEqual(score(s, a, 0).status, "defer")
        self.assertEqual(score(frame(tray=[1,2,3,4,5,6]), a, 0).reason, "invalid_original")
        with self.assertRaises(ValueError):
            score(s, a, 0, 1)
        self.assertFalse(engine.mock_calls)

    def test_proven_picks_and_undo_freeze_both_layers(self):
        for held, solved in ((-1, 0), (-1, 1), (2, None)):
            for cls in (Choice, Position):
                s, a = frame(), answer(1, 0, 2, solved=solved)
                s.held = held
                engine = rules(position_only=cls is Position)
                hint = adviser(cls, engine).advise(s, a, 0, tick=2, spent=held >= 0)
                self.assertEqual((hint.pick, hint.status, hint.next_tick), (0, "keep", 2))
                self.assertFalse(engine.old.mock_calls)

    def test_bar_capacity_and_six_singletons(self):
        api = adviser(Position, rules(position_only=True))
        a = answer(0)
        review = api.advise(frame([0], [1,2,3,4,5]), a, 0, tick=0, spent=False)
        self.assertEqual((review.pick, review.reason), (None, "six_distinct"))
        keep = api.advise(frame([0], [0,0,1,2,3,4]), a, 0, tick=7, spent=True)
        self.assertEqual((keep.pick, keep.next_tick), (0, 7))

    def test_position_keeps_face_and_rechecks_host(self):
        api = adviser(Position, rules(position_only=True))
        s, a = frame(), answer(0, 1, 2)
        before = deepcopy((s, a))
        decision = api.advise(s, a, 0, tick=4, spent=False)
        self.assertEqual((decision.pick, decision.next_tick, decision.once), (1, 4, True))
        for changed in (None, 2):
            hint = api.advise(s, a, 0, tick=4, spent=False, check=lambda i: changed)
            self.assertEqual((hint.pick, hint.status, hint.next_tick), (None, "review", 4))
        self.assertEqual((s, a), before)

    def test_strict_margin_and_last_slot_without_changing_face(self):
        s, a = frame(tray=(0, 0, 1, 2, 3, 4)), answer(0, 1)
        for gap, expected in ((0.5, 0), (0.5001, 1)):
            engine = rules(position_only=True, values={0: 3., 1: 3.+gap})
            hint = adviser(Position, engine).advise(s, a, 0, tick=7, spent=True)
            self.assertEqual((hint.pick, hint.next_tick), (expected, 7))

    def test_score_ties_prefer_host_then_solver_rank(self):
        s = frame([0, 0, 0])
        a = answer(2, 1, 0)
        for host_score, expected in ((10., 0), (2., 2)):
            engine = rules(position_only=True, values={0: host_score, 1: 10., 2: 10.})
            hint = adviser(Position, engine).advise(s, a, 0, tick=1, spent=False)
            self.assertEqual(hint.pick, expected)

    def test_corrected_after_tool_cannot_be_replaced_by_risk(self):
        s, a = frame(), answer(0, 1, 2)
        engine = rules()
        engine.old.refine.return_value = Suggestion(0, 7, "protected", 0., False)
        result = adviser(Choice, engine).advise(s, a, 0, tick=7, spent=True, check=lambda i: 0)
        self.assertEqual((result.pick, result.next_tick), (0, 7))
        self.assertEqual(engine.old.refine.call_args.kwargs, {"spent": True, "protected": True})

    def test_reserve_is_a_candidate_with_one_kind_id(self):
        s = frame([0, 1])
        s.out[0] = 2
        hint = adviser(Position, rules(position_only=True)).advise(
            s, answer(-1, 0, 1), -1, tick=0, spent=True)
        self.assertEqual(hint.pick, 0)
        self.assertEqual(s.out[0], 2)

    def test_unavailable_geometry_and_equal_scores_keep_host(self):
        for values in ({}, {0:4., 1:4.}):
            engine = rules(position_only=True, values=values)
            hint = adviser(Position, engine).advise(frame(), answer(0, 1), 0, tick=8, spent=False)
            self.assertEqual((hint.pick, hint.status, hint.next_tick), (0, "keep", 8))

    def test_scarce_supply_blocks_only_the_combination_layer(self):
        engine = rules()
        api = adviser(Choice, engine)
        s = frame([i % 10 for i in range(18)])
        a = answer(0, 1)
        engine.old.first.return_value = Plan(1, True, 0, 0, -1, 0, False)
        engine.old.refine.side_effect = lambda state, a, i, t, **kw: Suggestion(i, t, "keep", 0., False)
        rich = api.advise(s, a, 0, tick=3, spent=False)
        self.assertEqual(rich.pick, 1)
        engine.old.first.assert_called_once()
        engine.old.first.reset_mock()
        s.tiles = s.tiles[:3]
        engine.old.refine.return_value = Suggestion(1, 4, "y", 1., False)
        engine.old.refine.side_effect = None
        s.bar = [1, 1, 2]
        poor = api.advise(s, a, 0, tick=3, spent=False)
        self.assertEqual((poor.pick, poor.next_tick), (1, 4))
        engine.old.first.assert_not_called()
        rejected = api.advise(s, a, 0, tick=3, spent=False, check=lambda i: i if i==0 else None)
        self.assertEqual((rejected.status, rejected.next_tick), ("review", 3))

    def test_tick_only_committed_by_frame_gate(self):
        s = frame([0, 1, 2], [0, 0, 1])
        a = answer(0, 1)
        engine = rules()
        engine.old.refine.return_value = Suggestion(0, 6, "keep", 0., False)
        api = adviser(Choice, engine)
        gate = FrameGate(tick=5)
        turn = gate.observe(1, s, stable=True)
        proposal = turn.suggest(api, a, 0)
        self.assertEqual(proposal.advice, turn.suggest(api, a, 0).advice)
        self.assertTrue(gate.reserve(proposal))
        self.assertFalse(gate.reserve(proposal))
        self.assertEqual(gate.tick, 5)
        after = frame([1, 2], [1])
        self.assertFalse(gate.confirm(proposal, after_frame=1, frame=2, state=after,
                                      stable=True, accepted_pick=1))
        self.assertEqual(gate.tick, 5)
        self.assertTrue(gate.confirm(proposal, after_frame=1, frame=3, state=after,
                                     stable=True, accepted_pick=0))
        self.assertEqual(gate.tick, 6)


if __name__ == "__main__":
    unittest.main()
