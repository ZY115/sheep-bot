"""Configuration and transport checks. Never connect to a phone or run a game."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import plan48
import play
import solver


class Plan48Tests(unittest.TestCase):
    def parse(self, *flags):
        with patch.object(sys, "argv", ["play.py", "go", *flags]), \
                patch.object(play, "cmd_go") as launch, patch.object(play, "connect") as phone:
            play.main()
            phone.assert_not_called()
            launch.assert_called_once()
            return launch.call_args.args[0]

    def test_one_game_itemless(self):
        for flags in (["--plan48"], ["--blind", "--plan48", "--tries", "1", "--no-items", "--steps", "1"]):
            args = self.parse(*flags)
            self.assertTrue(args.no_items and args.blind and args.plan48)
            self.assertFalse(args.auto_rescue or args.auto_revive or args.revive_ad or args.share_self)
            self.assertEqual((args.think, args.tries, args.total), (0, 1, None))
            self.assertEqual((args.move_out, args.shuffle, args.undo), (0, 0, 0))

    def test_original_defaults(self):
        args = self.parse("--blind")
        self.assertFalse(args.plan48)
        self.assertEqual((args.think, args.tries), (.02, 1))
        args = self.parse("--think", "0.1")
        self.assertEqual((args.think, args.tries), (.1, 5))

    def test_incompatible_flags_rejected_before_connect(self):
        for bad in ("--auto-rescue", "--share-self", "--auto-revive", "--revive-ad", "--resume-stuck x",
                    "--tries 2", "--steps 0", "--think .02", "--total 234", "--undo 1", "--shuffle 1", "--move-out 1"):
            with self.subTest(flag=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self.parse("--plan48", *bad.split())
            self.assertEqual(caught.exception.code, 2)

    def test_prepare_is_private(self):
        with patch.object(sys, "argv", ["play.py", "prepare-plan48"]), \
                patch.object(play, "connect") as phone, patch.object(solver, "warm") as warm, \
                patch.object(plan48, "Session") as session, contextlib.redirect_stdout(io.StringIO()):
            play.main()
            session.assert_called_once()
            session.return_value.__enter__.return_value.check_load.assert_called_once()
            warm.assert_not_called()
            phone.assert_not_called()

    def test_damaged_install_cannot_launch(self):
        with patch.object(sys, "argv", ["play.py", "go", "--plan48"]), patch.object(play, "connect") as phone, \
                patch.object(plan48, "WEIGHTS", "0" * 64), self.assertRaises(SystemExit) as caught:
            play.main()
        phone.assert_not_called()
        self.assertIn("校验失败", str(caught.exception))

    def test_configured_player(self):
        phone = Mock()
        with tempfile.TemporaryDirectory() as folder:
            p = play.Plan48Player(phone, log=None, home=Path(folder), say=print)
            self.assertEqual((p.given, p.seconds, p.threads, p.rollouts, p.review_mode), ((0, 0, 0), 0, 1, 240, "off"))
            self.assertTrue(p.paced)
            self.assertIsNone(p.on_stuck)
            self.assertIsNone(p.shelf)
            sit = solver.Situation([solver.Tile(1, 1, 1, 2)], [2, 2], 3)
            fixed = solver.Situation([solver.Tile(1, 1, 2, 2)], [2, 2], 3)
            with patch("verification.study.visibility.repair", return_value=fixed) as fix, \
                    patch.object(solver, "decide", return_value=solver.Answer([])) as call:
                p.ask(sit, 0)
            fix.assert_called_once_with(sit, area=1)
            self.assertIs(call.call_args.args[0], fixed)
            self.assertEqual(call.call_args.args[1:], (0, 240, 1))

    def test_unrecognized_board_stops_without_navigation_or_item_use(self):
        args = self.parse("--plan48")
        phone = Mock(fast=False)
        phone.clock.return_value = 1.0
        session = Mock(fingerprint="test-binary")
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(play, "OUT", Path(tmp)))
            stack.enter_context(patch.object(play.subprocess, "Popen"))
            stack.enter_context(patch.object(play, "stage", return_value=None))
            guide = stack.enter_context(patch.object(play, "Guide")).return_value
            trace = stack.enter_context(patch("matchlog.MatchLog")).return_value
            trace.file = None
            items = stack.enter_context(patch.object(play, "Helper"))
            original = stack.enter_context(patch.object(play, "Player"))
            blocked = stack.enter_context(patch.object(play.Plan48Player, "play", side_effect=play.NoBoard("stop")))
            with self.assertRaises(play.NoBoard):
                play.run(args, phone, None, Mock(), session)
            blocked.assert_called_once()
            trace.event.assert_called_once_with("policy", name=plan48.POLICY, selection=plan48.LOCK,
                                                binary="test-binary", threads=1, area=1, review="off")
            items.assert_not_called()
            original.assert_not_called()
            phone.click.assert_not_called()
            guide.reach.assert_not_called()

    def test_pinned_inputs_and_isolated_process(self):
        files = plan48.sources()
        self.assertIn("gpu/observed.hpp", files)
        self.assertIn("solver/frontier.hpp", files)
        self.assertIn("gpu/frontier.hpp", files)
        self.assertEqual(plan48.digest(files["observe.cpp"]), plan48.OBSERVE)
        settings = plan48.parameters()
        models = [Path(v) for v in settings.values() if v.endswith(".bin")]
        self.assertEqual(len(models), 6)
        self.assertTrue(all(m.is_file() and m.is_relative_to(plan48.PLAN.parent) for m in models))
        self.assertEqual(settings["STUDY_STAGE_AT"], "48")
        with patch.dict(os.environ, STUDY_AGENT="unused", STUDY_BAD="unused"):
            env = plan48.environment(settings)
            self.assertNotIn("STUDY_BAD", env)
            self.assertEqual(env["STUDY_AGENT"], settings["STUDY_AGENT"])
            self.assertEqual(os.environ["STUDY_AGENT"], "unused")
        with tempfile.TemporaryDirectory() as tmp:
            plan48.materialize(Path(tmp), files)
            for name, data in files.items():
                self.assertEqual((Path(tmp) / name).read_bytes(), data)

    def test_native_check_sends_no_board_and_detects_rejection(self):
        with patch.object(plan48, "build", return_value=plan48.HERE / "v82/observe.cpp"), \
                patch.object(plan48.subprocess, "run") as invoke, plan48.Session() as session:
            invoke.return_value = Mock(returncode=0, stdout=b"")
            session.check_load()
            self.assertEqual(invoke.call_args.kwargs["input"], b"")
            self.assertEqual(invoke.call_args.args[0][-1], "--session")
            invoke.return_value = Mock(returncode=2, stdout=b"", stderr=b"actor")
            with self.assertRaisesRegex(RuntimeError, "actor"):
                session.check_load()

    def test_session_uses_plan_binary_and_loading_errors_stop(self):
        # Windows emulates socketpair with a loopback listener, which may
        # block indefinitely in a restricted test host. Mock both handles.
        parent, child = Mock(), MagicMock()
        with patch.object(plan48.socket, "socketpair", return_value=(parent, child)), \
                patch.object(plan48, "build", return_value=plan48.HERE / "v82/observe.cpp"), \
                patch.object(plan48.subprocess, "Popen") as popen:
            popen.return_value.poll.return_value = None
            with plan48.Session() as session:
                first = session._start()
                self.assertIs(session._start(), first)
                popen.assert_called_once()
                self.assertEqual(popen.call_args.args[0], [str(session.exe), str(solver.NET), "--session"])
                self.assertEqual(popen.call_args.kwargs["env"]["STUDY_STAGE_AT"], "48")
            self.assertIs(first, parent)
            parent.close.assert_called_once()
            child.__exit__.assert_called_once()
        with patch.object(plan48, "build", side_effect=OSError("missing clang")), self.assertRaises(play.Stop):
            play.open_plan48()


if __name__ == "__main__":
    unittest.main()
