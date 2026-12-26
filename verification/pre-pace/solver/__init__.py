"""调用 C++ 求解器。第一次用或源码改动后会自动编译。"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINARY = HERE / "build" / "decide"
SOURCES = [
    HERE / "decide.cpp",
    *sorted(HERE.glob("*.hpp")),
    *sorted(HERE.glob("*.inc")),
]
NET = HERE / "net.bin"  # 网络的权重，由 train.cpp 练出来


@dataclass
class Tile:
    x: int
    y: int
    z: int  # 压在上面的更大
    kind: int = -1  # -1 = 认不出
    pile: int = 0  # 盲堆顶牌下面还有几张；-1 = 确定下面没有别的牌
    lit: bool = True  # False = 暗的，上面还压着东西（哪怕没认出来是什么），不能点


@dataclass
class Situation:
    tiles: list[Tile]
    bar: list[int]
    kinds: int
    cleared: list[int] = field(default_factory=list)
    out: list[int] = field(default_factory=list)
    hidden: int = 0  # 除了 tiles 和盲堆，还有几张看不见的牌；-1 = 不知道，由求解器按关卡的套路推算
    moves: int = 0
    shuffles: int = 0
    undos: int = 0
    past: list[tuple[int, int, int, int]] = field(default_factory=list)  # 已经拿走的牌原来的 (x, y, z) 和图案（-1 = 不记得），用来推算下面还有什么
    mixed: bool = False  # 这一局洗过牌：看不见的牌就真的是随机的了
    last: int = -1  # past 里哪一张是刚拿走、还在槽里的，撤回就是把它放回去；-1 = 没有，撤回不了
    last_kind: int = -1
    held: int = -1  # tiles 里哪一张是刚撤回的，下一步先不选它；-1 = 没有
    fog: list[tuple[int, int]] = field(default_factory=list)  # 有暗牌但认不出是哪张的地方，每处四分之一张
    mind: list[str] = field(default_factory=list)  # 上一步 Answer.mind 原样带回来；新的一局留空


@dataclass
class Option:
    tile: int  # 第几张牌；负数 -1-t 表示点回一张已移出的 t
    win: float
    value: float
    runs: int  # 0 = 没有推演
    route_moves: int = -1  # 找到的完整路线用几次移出，-1 表示没有完整路线


@dataclass
class Answer:
    options: list[Option]  # 最好的在最前；空 = 不用道具就走不下去
    line: list[int] = field(default_factory=list)  # 从最好的一步开始，可以连着点的几张（编号同 Option.tile），中间不用再看画面
    move_out: float = -1.0  # 走不下去时，三种道具各自的价值；-1 = 没有，或者用了也没用
    shuffle: float = -1.0
    undo: float = -1.0
    after: int = 99999  # 复活前点满槽时选哪张（编号同 Option.tile）；99999 = 没有
    left: int = 0  # 估计牌堆里还有几张
    mind: list[str] = field(default_factory=list)  # 推断出的下面的结构，下一步从这里接着想会更准


def ready() -> bool:
    """已经编译好了。"""
    return BINARY.exists() and BINARY.stat().st_mtime >= max(p.stat().st_mtime for p in SOURCES)


def build() -> Path:
    if not ready():
        BINARY.parent.mkdir(exist_ok=True)
        fresh = BINARY.with_suffix(f".{os.getpid()}")
        cmd = ["clang++", "-O3", "-ffast-math", "-std=c++20", "-march=native", "-o", str(fresh), str(SOURCES[0])]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"求解器编译失败：\n{done.stderr}")
        fresh.replace(BINARY)
    return BINARY


class Session:
    """在 with 块里复用一个本地求解进程。各次决定的牌局信息仍全部来自 Situation。"""

    def __init__(self):
        self._pipe: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _stop(self) -> None:
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _start(self) -> socket.socket:
        if self._proc is not None and self._proc.poll() is None and self._pipe is not None:
            return self._pipe
        self._stop()
        # 只在父子进程间传字节，不监听端口，不在文件系统里创建套接字。
        self._pipe, child = socket.socketpair()
        with child:
            self._proc = subprocess.Popen([str(build()), str(NET), "--session"],
                                          stdin=child, stdout=child, stderr=subprocess.STDOUT)
        return self._pipe

    def request(self, text: str, timeout: float) -> str:
        data = text.encode()
        with self._lock:
            try:
                pipe = self._start()
                until = time.monotonic() + timeout
                pipe.settimeout(timeout)
                pipe.sendall(str(len(data)).encode() + b"\n" + data)
                reply = bytearray()
                while not reply.endswith(b"\nend\n"):
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("求解器超时")
                    pipe.settimeout(remaining)
                    chunk = pipe.recv(65536)
                    if not chunk:
                        raise RuntimeError(reply.decode(errors="replace").strip() or "求解器异常退出")
                    reply.extend(chunk)
                    if len(reply) > 4 * 1024 * 1024:
                        raise RuntimeError("求解器输出过长")
                return reply[:-4].decode()
            except BaseException:
                # 中途退出的请求不能污染下一次重试。
                self._stop()
                raise


def warm(session: Session | None = None) -> None:
    """编译好，再空跑一次：第一次运行要慢一点。"""
    decide(Situation([Tile(0, 0, 0, 0)], [0, 0], 1), 0.01, session=session)


def decide(s: Situation, seconds: float = 0.5, rollouts: int = 1_000_000, threads: int | None = None, seed: int = 1, guesses: int = 32, most: int = 12, *, session: Session | None = None) -> Answer:
    """返回候选步骤和最多 most 张连点。seconds 和 rollouts 是单步基础预算，困难局最多十倍。

    设置 seconds=0 只按次数，正数至少为 1 毫秒。布局推断和进程启动另计。
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("思考时间必须是非负的有限秒数")
    # C++ 的 0 表示只按推演次数限制。用户明确给了正数时，不能四舍五入成不限时。
    millis = max(1, round(seconds * 1000)) if seconds else 0
    threads = threads or max(1, (os.cpu_count() or 4) - 2)
    pad = lambda v: " ".join(str(x) for x in (list(v) + [0] * s.kinds)[: s.kinds])
    text = "\n".join(
        [
            f"{s.kinds} {s.moves} {s.shuffles} {s.undos} {s.hidden} {rollouts} {millis} {threads} {seed} {guesses} {most} {int(s.mixed)}",
            f"bar {len(s.bar)} " + " ".join(map(str, s.bar)),
            "cleared " + pad(s.cleared),
            "out " + pad(s.out),
            f"tiles {len(s.tiles)}",
            *(f"{t.x} {t.y} {t.z} {t.kind} {t.pile} {int(t.lit)}" for t in s.tiles),
            f"past {len(s.past)}",
            *(f"{x} {y} {z} {k}" for x, y, z, k in s.past),
            f"last {s.last} {s.last_kind} {s.held}",
            f"fog {len(s.fog)}",
            *(f"{x} {y}" for x, y in s.fog),
            f"mind {len(s.mind)}",
            *s.mind,
        ]
    )
    timeout = 10 + 150 * seconds
    if session is None:
        done = subprocess.run([str(build()), str(NET)], input=text, capture_output=True, text=True, timeout=timeout, close_fds=False)
        if done.returncode:
            raise RuntimeError(done.stderr.strip() or f"求解器异常退出（{done.returncode}）")
        reply = done.stdout
    else:
        reply = session.request(text, timeout)
    answer = Answer([])
    for line in reply.splitlines():
        head, *rest = line.split()
        if head == "left":
            answer.left = int(rest[0])
        elif head == "stuck":
            answer.move_out, answer.shuffle, answer.undo = map(float, rest[:3])
            answer.after = int(rest[3])
        elif head == "line":
            answer.line = [int(i) for i in rest]
        elif head == "mind":
            answer.mind.append(" ".join(rest))
        else:
            answer.options.append(Option(int(head), float(rest[0]), float(rest[1]), int(rest[2]), int(rest[3]) if len(rest) > 3 else -1))
    return answer


def push(bar: list[int], kind: int) -> list[int]:
    """把一张牌放进槽：同图案挨着放，满三张消除。"""
    if bar.count(kind) == 2:
        return [k for k in bar if k != kind]
    at = len(bar) - bar[::-1].index(kind) if kind in bar else len(bar)
    return bar[:at] + [kind] + bar[at:]
