"""macOS single-window video source. No capture during import or prepare()."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "window_stream.m"
BUILD = HERE / "solver" / "build"


def prepare():
    build_id = hashlib.sha256(SOURCE.read_bytes() + os.uname().machine.encode()).hexdigest()[:16]
    target = BUILD / f"window-{build_id}.dylib"
    if not target.is_file():
        BUILD.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            lib = Path(tmp) / "capture.dylib"
            frameworks = ("ScreenCaptureKit", "Foundation", "CoreMedia", "Accelerate", "CoreVideo", "CoreGraphics")
            subprocess.run(["/usr/bin/xcrun", "clang", "-dynamiclib", "-O2", "-fobjc-arc", "-fno-modules",
                            "-mmacosx-version-min=14.2", str(SOURCE), "-o", str(lib),
                            *(v for name in frameworks for v in ("-framework", name))],
                           check=True, timeout=25, capture_output=True)
            lib.replace(target)
    api = C.CDLL(str(target))
    ptr, num = C.c_void_p, C.c_int
    api.sheep_open.argtypes = [C.c_uint32, num, num, num]
    api.sheep_open.restype = ptr
    api.sheep_read.argtypes = [ptr, ptr, C.c_size_t, num, num, C.POINTER(C.c_double), C.POINTER(C.c_uint64)]
    api.sheep_current.argtypes = [ptr, C.c_uint64, num, num]
    api.sheep_current.restype = num
    api.sheep_read.restype = num
    for fn in (api.sheep_discard, api.sheep_close):
        fn.argtypes, fn.restype = [ptr], None
    return api


class WindowStream:
    """All calls come from the play thread. Idle screens may not generate frames."""
    def __init__(self, window, shape):
        self.api = prepare()
        self.shape = shape
        self.age_ms = None
        self.misses = 0
        self.token = 0
        self.handle = self.api.sheep_open(window.id, window.pid, shape[1], shape[0])
        if not self.handle:
            raise OSError("窗口视频流不可用")

    def discard(self):
        if self.handle:
            self.api.sheep_discard(self.handle)

    def current(self, token, limit=24, *, latest=True):
        return bool(self.handle and token and self.api.sheep_current(self.handle, token, limit, latest))

    def read(self, *, initial=False, verify=False, wait_ms=None):
        if not self.handle:
            return None
        out = np.empty(self.shape, np.uint8)
        age, token = C.c_double(), C.c_uint64()
        # 60 Hz 帧的间隔约 16.7ms，17ms 超时常会刚好错过。
        # 只增加等下一帧的上限，帧到即唤醒，不改变点击时效。
        wait = 650 if initial else (25 if not self.misses else 0)
        if wait_ms is not None:
            wait = max(0 if verify or self.misses else 25, min(32, int(wait_ms)))
        limit = 250 if initial else 22 if verify else 42
        code = self.api.sheep_read(self.handle, out.ctypes.data, out.nbytes, wait, limit,
                                   C.byref(age), C.byref(token))
        if code < 0:
            raise OSError("窗口流已停止")
        if not code or not 0 <= age.value <= limit or token.value <= self.token:
            if not verify:
                self.misses += 1
            return None
        self.token = token.value
        self.age_ms = round(age.value, 2)
        self.misses = 0
        return out

    def close(self):
        handle, self.handle = self.handle, None
        if handle:
            self.api.sheep_close(handle)


def aligned(video, reference):
    """Require matching sRGB pixels across the frame, allowing small game animations."""
    if (video is None or reference is None or video.shape != reference.shape
            or video.ndim != 3 or video.shape[2] != 3 or video.dtype != np.uint8):
        return False
    a, b = video[::4, ::4], reference[::4, ::4]
    if np.ptp(a) < 40 or np.ptp(b) < 40:
        return False
    delta = np.abs(a.astype(np.int16) - b)
    return bool(delta.mean() < 5 and np.mean(delta.max(axis=2) > 30) < .055)

