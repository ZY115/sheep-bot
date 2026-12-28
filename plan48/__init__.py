"""Pinned CPU inference for one opt-in Mac blind game. No training dependencies."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import solver

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT / "verification/study"
PLAN = STUDY / "results/195-selection"
POLICY = "planf1e14p500r0"
LOCK = "6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323"
WEIGHTS = "9e3099d9b23422a81b32757fbcbfff548d1cdeb80635d788c5fb5bf90eed51c0"
INPUTS = "6f47b2452335f100b3a2ee031307e03e8bcb9dbe8a159c31bb3a752ab78dc681"
OBSERVE = "c592506ecae1fcec80e88b707875a0b169174f0deb65995564df028aca5c8bfa"
VISIBILITY = "f01efcc7c94809e9d234f717740472d9eabdc30a0bc61206a0a482ea3264cd9d"
FLAGS = ("-O3", "-ffast-math", "-std=c++20")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, expected: str) -> bytes:
    if not path.resolve().is_relative_to(ROOT) or not path.is_file():
        raise RuntimeError(f"Plan48 缺少仓库文件或文件指向仓库外部，请检查分支和下载内容。{path.name}")
    data = path.read_bytes()
    if digest(data) != expected:
        raise RuntimeError(f"Plan48 文件校验失败，请检查同步是否完整。{path.name}")
    return data


def parameters() -> dict[str, str]:
    """Map the original training paths to archived, verified in-tree weights."""
    lock = json.loads(checked(PLAN / "lock.json", LOCK))
    catalog = json.loads(checked(PLAN / "weights.json", WEIGHTS))
    if lock["primary"] != POLICY or set(catalog) != set(lock["models"]):
        raise RuntimeError("Plan48 的模型清单不匹配。")
    for name, path in catalog.items():
        checked(ROOT / path, lock["models"][name])
    checked(STUDY / "visibility.py", VISIBILITY)
    settings = lock["settings"][POLICY]
    return {
        k: str(ROOT / catalog[v]) if str(v).endswith(".bin") else str(v)
        for k, v in settings.items() if k.startswith("STUDY_")
    }


def sources() -> dict[str, bytes]:
    """Build from the selected revision even with a shallow clone or zip."""
    info = json.loads(checked(PLAN / "inputs.json", INPUTS))
    files = {"observe.cpp": checked(HERE / "v82/observe.cpp", OBSERVE)}
    for key, expected in info["files"].items():
        if not key.startswith(("solver/", "verification/study/gpu/")):
            continue
        if Path(key).suffix not in (".h", ".hpp", ".inc"):
            continue
        name = key.removeprefix("verification/study/")
        # Only these headers changed between selection and the research tip.
        path = HERE / "v82" / Path(name).name if name in ("gpu/flow.hpp", "gpu/reserve.hpp") else ROOT / key
        files[name] = checked(path, expected)
    return files


def materialize(folder: Path, files: dict[str, bytes]) -> None:
    for name, raw in files.items():
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(raw)


def build() -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("Plan48 实机入口仅支持 Mac。")
    files = sources()
    stamp = digest(repr((platform.machine(), INPUTS, OBSERVE, FLAGS)).encode())[:20]
    root = ROOT / "out/plan48" / stamp
    root.mkdir(exist_ok=True, parents=True)
    exe = root / "observe"
    mark = root / "observe.sha256"
    if (exe.is_file() and os.access(exe, os.X_OK) and mark.is_file()
            and mark.read_bytes() == digest(exe.read_bytes()).encode()):
        return exe
    print("首次使用 Plan48，正在编译本机 C++20 求解器……", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        src = Path(tmp)
        materialize(src, files)
        proc = subprocess.run(
            ["clang++", *FLAGS, "-Isolver", "-I.", "observe.cpp", "-o", "observe"],
            cwd=src, text=True, capture_output=True,
        )
        if proc.returncode:
            raise RuntimeError("Plan48 编译失败，请检查 Xcode 命令行工具。\n" + proc.stderr)
        (src / mark.name).write_bytes(digest((src / exe.name).read_bytes()).encode())
        (src / exe.name).replace(exe)
        (src / mark.name).replace(mark)
    return exe


def environment(settings: dict[str, str]) -> dict[str, str]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("STUDY_")}
    return {**clean, **settings}


class Session(solver.Session):
    """Reuse the existing framed local socket protocol and its timeout handling."""

    def __init__(self) -> None:
        super().__init__()
        self.settings = parameters()
        self.exe = build()
        self.fingerprint = digest(self.exe.read_bytes())

    def command(self) -> list[str]:
        return [str(self.exe), str(solver.NET), "--session"]

    def check_load(self) -> None:
        # EOF after loading checks the native parser without presenting a board.
        try:
            result = subprocess.run(self.command(), env=environment(self.settings), input=b"",
                                    capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"无法加载 Plan48 程序。{exc}") from exc
        if result.returncode or result.stdout:
            detail = result.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"Plan48 加载失败，退出码 {result.returncode}。{detail}")

    def _start(self) -> socket.socket:
        if self._proc is not None and self._proc.poll() is None and self._pipe is not None:
            return self._pipe
        self._stop()
        self._pipe, child = socket.socketpair()
        with child:
            self._proc = subprocess.Popen(
                self.command(), env=environment(self.settings),
                stdin=child, stdout=child, stderr=subprocess.STDOUT,
            )
        return self._pipe
