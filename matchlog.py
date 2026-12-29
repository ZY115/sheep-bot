"""把单局实际收发的求解文本和点击结果保存在当前局目录。只写，不参与决策。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Lock

import numpy as np

ROOT = Path(__file__).resolve().parent


def encode(value):
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dataclass_fields__"):
        return vars(value)
    raise TypeError(type(value).__name__)


class MatchLog:
    def __init__(self, player, session, level, run_id):
        self.player, self.session = player, session
        self.lock = Lock()
        self.spans = []
        self.seq = self.decision = self.dropped = 0
        self.file = None
        self.folder = player.log
        self.start = time.perf_counter()
        try:
            path = self.folder / "对局.jsonl"
            self.file = os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8")
            versions = {}
            for rel in ("solver/blind.bin", "solver/net.bin", "solver/build/decide", "player.py",
                        "play.py", "vision.py", "world.py", "solver/__init__.py", "matchlog.py",
                        "mirror.py", "slots.py", "panel.py", "hud.py", "tape.py", "items.py", "solver/tree.hpp",
                        "edges.py", "solver/edges.cpp", "solver/build/edges.dylib", "ponder.py",
                        "auto_rescue.py", "resume_stuck.py", "lifeline.py", "reward.py",
                        "plan48/inventory.py", "plan48/rescue.py", "plan48/terminal.py",
                        "field_start.py", "window_stream.py", "window_stream.m", "field_policy.py", "tray_motion.py",
                        "guide.py", "plan48/capture.py", "plan48/scout.py", "verification/mechanism/chance.cpp",
                        "verification/mechanism/risk.py",
                        "firstlook_kit/guard.py", "firstlook_kit/api.py", "firstlook_kit/returns/return_api.py",
                        "solver/decide.cpp", "solver/known.hpp", "solver/core.hpp", "solver/deal.hpp",
                        "solver/context.hpp", "solver/frontier.hpp", "solver/predict.inc"):
                f = ROOT/rel
                if f.is_file():
                    versions[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
            hook = getattr(player, "on_stuck", None)
            self.event("start", schema=2, time=datetime.now().astimezone().isoformat(), level=level,
                       run_id=run_id, blind=True, items=bool(hook), versions=versions,
                       rescue=bool(getattr(hook, "evaluate", None)),
                       share_self=bool(getattr(hook, "share", False)),
                       allow_revive=bool(getattr(hook, "allow_revive", False)),
                       revive_ad=bool(getattr(hook, "allow_ad", False)),
                       base_seconds=player.seconds, rollouts=player.rollouts)
        except Exception as exc:
            self.warn(exc)

    def warn(self, exc):
        self.dropped += 1
        if self.dropped == 1:
            print(f"完整对局记录异常，仍保留原有录像与日志。{type(exc).__name__}", file=sys.stderr, flush=True)

    def measure(self, stage, fn, *args, **kw):
        """用同一时钟记起止区间。随原有事件一起落盘，避免为计时额外写文件。"""
        if self.file is None:
            return fn(*args, **kw)
        start = time.perf_counter()
        try:
            return fn(*args, **kw)
        finally:
            stop = time.perf_counter()
            with self.lock:
                if len(self.spans) < 128:
                    self.spans.append((stage, round((start-self.start)*1000, 4),
                                       round((stop-self.start)*1000, 4)))

    def event(self, event, **fields):
        if self.file is None:
            return
        try:
            with self.lock:
                self.seq += 1
                if self.spans:
                    fields["spans"], self.spans = self.spans, []
                msg = dict(seq=self.seq, event=event, step=self.player.steps, decision=self.decision,
                           t=self.player.phone.clock(), elapsed_ms=round((time.perf_counter()-self.start)*1000, 3), **fields)
                self.file.write(json.dumps(msg, ensure_ascii=False, default=encode, separators=(",",":"))+"\n")
                self.file.flush()
        except Exception as exc:
            self.warn(exc)

    def request(self, text, timeout):
        # 原始报文保留遮挡、暗牌线索、已消除图案、推断缓存、种子以及本步实际预算。
        self.decision += 1
        self.event("request", text=text, timeout=timeout)
        begin = time.perf_counter()
        try:
            reply = self.measure("solver", self.session.request, text, timeout)
        except BaseException as exc:
            self.event("solver_error", error=type(exc).__name__)
            raise
        self.event("answer", text=reply, compute_ms=round((time.perf_counter()-begin)*1000, 4))
        return reply

    def finish(self, result, error, kinds_sheet):
        p = self.player
        if self.file is None:
            return
        try:
            if p.eye.album.kinds:
                kinds_sheet(p.eye).save(self.folder/"图案编号.png")
                np.savez_compressed(self.folder/"图案模板.npz", rgb=np.stack(p.eye.album.kinds),
                                    count=p.eye.album.count, whole=p.eye.album.whole)
        except Exception as exc:
            self.warn(exc)
        try:
            w = p.world
            self.event("end", result=result, error=error, won=p.won, first=p.first, used=p.used,
                       no_item_win=bool(p.won and not p.used and not p.first),
                       bar=w.bar if w else None, cleared=w.cleared if w else None,
                       layout=w.layout if w else None, conflicts=w.conflicts if w else None,
                       frames=p.tape.frames if p.tape else 0, lost_frames=p.tape.lost if p.tape else 0,
                       pending=p.pending, log_errors=self.dropped)
            os.fsync(self.file.fileno())
            self.file.close()
        except Exception as exc:
            self.warn(exc)
