"""在等卡槽时用独立进程复核有争议的单步。每次复核只属于发起它的那一帧。"""
from __future__ import annotations

from dataclasses import replace
import os
import subprocess
from threading import Lock, Thread
import time

import solver


def eligible(s: solver.Situation, a: solver.Answer) -> bool:
    """不拆连点，不碰已证路线、道具、已知底牌或没有竞争的局面。"""
    if (s.hidden != -1 or s.kinds < 12 or s.moves or s.shuffles or s.undos or s.mixed
            or any(s.out) or len(a.line) != 1 or len(a.options) < 2):
        return False
    top, second = a.options[:2]
    i = top.tile
    return (a.line == [i] and 0 <= i < len(s.tiles) and s.tiles[i].lit and s.tiles[i].kind >= 0
            and top.route_moves < 0 and top.runs > 0 and 0 <= top.value < .98
            and 12 * second.runs >= top.runs)


def choose(s: solver.Situation, a: solver.Answer, check: solver.Answer) -> solver.Answer:
    """只换首选。沿用前台对这副牌的记忆、牌数和原始评分。"""
    if (not eligible(s, a) or not check.options or check.line != [check.options[0].tile]):
        return a
    best, other = a.options[0], check.options[0]
    i = other.tile
    if (i == best.tile or not 0 <= i < len(s.tiles) or not s.tiles[i].lit
            or s.tiles[i].kind < 0 or other.route_moves >= 0
            or (len(s.bar) >= 6 and s.bar.count(s.tiles[i].kind) != 2)):
        return a
    old = next((o for o in a.options if o.tile == i), None)
    rival = next((o for o in check.options if o.tile == best.tile), None)
    # 稳局的分歧留给复盘。仅在主答不乐观且双方都推演过两条路时比较证据。
    if (old is None or rival is None or old.route_moves >= 0 or min(old.runs, rival.runs, other.runs) <= 0
            or not (0 <= best.win < .50 and best.value < .75
                    and other.runs + old.runs >= 1.25 * (rival.runs + best.runs)
                    and other.win >= rival.win + .025 and other.value >= rival.value + .005)):
        return a
    return replace(a, line=[i], options=[old] + [o for o in a.options if o.tile != i])


class Review:
    """一次独立复核。主线程只取截止时已经交卷的结果，不等进程退出。

    进程只读本次 Situation，不接触手机、日志或前台会话。锁内只交换少量引用，
    启动、通信和回收都在工作线程完成。主线程关闸后，即使工作线程晚启动也不能发布。
    """
    def __init__(self, seed: int, threads: int | None, rollouts: int, slack: float):
        self.seed = seed + 104729
        self.threads = min(6, threads or max(1, (os.cpu_count() or 4)-2))
        self.until = time.perf_counter() + max(0., slack)
        self.rollouts = rollouts
        self.lock = Lock()
        self.stopped = False
        self.proc = self.worker = None
        self.started = self.done = None
        self.answer = None
        self.text = self.reply = self.error = None

    def start(self, s: solver.Situation, a: solver.Answer) -> None:
        if not eligible(s, a):
            return
        # 时间估计只决定后台预算。难局的 C++ 搜索有自动加时，预先缩短基础预算。
        spare = self.until - time.perf_counter()
        if spare < .05:
            return
        factor = 1 + 9 * min(1., max(0., (.8 - a.options[0].value) / .4))
        seconds = min(.32, max(.01, .72 * (spare-.03)/factor))
        worker = Thread(target=self.run, args=(s,seconds), name="slot-review")
        with self.lock:
            if self.stopped or self.started is not None:
                return
            self.started = time.perf_counter()
            self.worker = worker
        try:
            worker.start()
        except RuntimeError as e:
            with self.lock:
                self.error = type(e).__name__

    def request(self, text: str, timeout: float) -> str:
        with self.lock:
            if self.stopped:
                raise InterruptedError
            self.text = text
        # 每次用独立的单次命令。中断这个子进程不会影响主求解器下一步的响应。
        with subprocess.Popen([str(solver.BINARY), str(solver.NET)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            with self.lock:
                cancelled = self.stopped
                self.proc = proc
            try:
                if cancelled:
                    proc.terminate()
                    raise InterruptedError
                reply, _ = proc.communicate(text, timeout=min(timeout, 1.5))
                if proc.returncode or not reply.strip():
                    raise RuntimeError("复核未完成")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
            finally:
                with self.lock:
                    self.proc = None
        self.reply = reply
        return reply

    def run(self, s: solver.Situation, seconds: float) -> None:
        try:
            answer = solver.decide(s, seconds, self.rollouts, self.threads, seed=self.seed,
                                   guesses=64, most=1, session=self)
            with self.lock:
                if not self.stopped:
                    self.done = time.perf_counter()
                    self.answer = answer
        except Exception as e:
            with self.lock:
                if not self.stopped:
                    self.error = type(e).__name__

    def stop(self):
        cutoff = time.perf_counter()
        with self.lock:
            self.stopped = True
            proc = self.proc
            if self.started is None:
                return None, None
            ready = self.done is not None and self.done <= cutoff
            record = dict(ms=round(1000*max(0.,(self.done if ready else cutoff)-self.started), 3),
                          ready=ready, error=self.error, text=self.text, reply=self.reply if ready else None,
                          runs=sum(o.runs for o in self.answer.options) if ready else 0)
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass  # 已经退出。工作线程负责回收。
        return self.answer if ready else None, record
