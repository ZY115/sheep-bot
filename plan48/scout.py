"""Optional one-tap stack decision. The existing player owns all input and UI checks."""
from __future__ import annotations

import ctypes as c
from dataclasses import replace
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from verification.mechanism.risk import Chance, position
from . import ROOT, checked, digest

POLICY = "stack-v1"
SOURCE = "744b3b60c6f6f6896a6c2c0c923025aae5c78e696b4b7bfefe7a4ae24fecf59b"
REGIMES = ("uniform", "quota15", "quota18", "avoid", "repeat")
FLAGS = ("-O3", "-std=c++20", "-dynamiclib")


class Native(Chance):
    """Reuse the Windows experiment's public state encoding and calling convention."""

    def __init__(self, library: Path):
        self.dll = c.CDLL(str(library))
        self.ev = self.dll.evaluate_group
        ptr = c.POINTER(c.c_int)
        self.ev.argtypes = [c.c_int, c.c_int, ptr, ptr, ptr, c.c_int, c.c_double, c.c_int, c.POINTER(c.c_double)]
        self.ev.restype = c.c_int


def source():
    raw = checked(ROOT / "verification/mechanism/chance.cpp", SOURCE)
    # Preserve the audited Windows input and only change the symbol export for Mach-O.
    return raw.replace(b"__declspec(dllexport)", b'__attribute__((visibility("default")))')


def load():
    if sys.platform != "darwin":
        raise RuntimeError("盲堆实机选项仅支持 Mac。")
    raw = source()
    stamp = digest(raw + repr((platform.machine(), FLAGS)).encode())[:20]
    root = ROOT / "out/plan48" / stamp
    root.mkdir(exist_ok=True, parents=True)
    path, mark = root / "stack.dylib", root / "stack.sha256"
    if not (path.is_file() and mark.is_file() and mark.read_bytes() == digest(path.read_bytes()).encode()):
        print("正在编译可选的盲堆决策程序……", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            src = Path(tmp)
            (src / "stack.cpp").write_bytes(raw)
            result = subprocess.run(["clang++", *FLAGS, "stack.cpp", "-o", path.name],
                                    cwd=src, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError("盲堆程序编译失败，请检查 Xcode 命令行工具。\n" + result.stderr)
            (src / mark.name).write_bytes(digest((src / path.name).read_bytes()).encode())
            (src / path.name).replace(path)
            (src / mark.name).replace(mark)
    return Advisor(Native(path))


class Advisor:
    def __init__(self, engine):
        self.engine = engine

    def review(self, player, s, answer, faces):
        if (not 3 <= len(s.bar) <= 5 or not 12 <= s.kinds <= 24 or s.held >= 0
                or player.pending or player.clearing or getattr(player.on_stuck, "proposed", None) is s
                or not answer.line or not answer.options or answer.line[0] < 0
                or answer.line[0] != answer.options[0].tile or answer.options[0].route_moves >= 0
                or not faces or not all(f.sure and f.kind >= 0 for f in faces)
                or not any(t.lit and t.pile > 0 for t in s.tiles)):
            return answer
        view = position(s)
        if view is None:
            return answer
        original = answer.line[0]
        plans = []
        for name in REGIMES:
            status, rates, _ = self.engine.rates(view, name, original)
            if status != "blind" or original not in rates:
                return answer
            plans.append(rates)
        rank = {o.tile: j for j, o in enumerate(answer.options)}
        candidates = [i for i, t in enumerate(s.tiles) if i in rank and i < len(faces)
                      and t.lit and t.pile > 0 and t.x < 1000 and faces[i].kind == t.kind
                      and all(i in p for p in plans)]
        if not candidates:
            return answer

        def gains(i):
            return [p[i] - p[original] for p in plans]

        best = max(candidates, key=lambda i: (min(gains(i)), sum(gains(i)), -rank[i]))
        delta = gains(best)
        # With unresolved dim cells record the counterfactual only.
        change = not s.fog and min(delta) > .04 + 1e-9
        if player.trace:
            player.trace.event("stack_choice", original=original, candidate=best,
                               selected=best if change else original, gains=[round(d * 10000) for d in delta])
        if not change:
            return answer
        options = list(answer.options)
        options.insert(0, options.pop(rank[best]))
        return replace(answer, line=[best], options=options)
