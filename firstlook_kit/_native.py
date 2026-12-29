"""Build and verify the local OneFlex CPU library. Importing does not build."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
UNITS = ("adviser/feature_entry.cpp", "bottleneck/context.cpp",
         "returns/match_pairs.cpp", "closures/peaks.cpp")
INPUTS = (*UNITS, "partial/tower.cpp", "reach.hpp",
          "adviser/reader.py", "returns/return_api.py", "adviser/context.f32")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify() -> dict[str, str]:
    files = json.loads((ROOT / "sources.json").read_text("utf-8"))
    if set(files) != set(INPUTS):
        raise RuntimeError("OneFlex source list is incomplete")
    for path, digest in files.items():
        source = ROOT / path
        if not source.resolve().is_relative_to(ROOT) or _hash(source) != digest:
            raise RuntimeError(f"OneFlex source mismatch: {path}")
    return files


def _target():
    source = verify()
    if sys.platform == "darwin":
        flags = ["-std=c++20", "-O3", "-dynamiclib", "-fPIC", "-fvisibility=hidden"]
        suffix = ".dylib"
    elif sys.platform == "win32":
        flags = ["-target", "x86_64-windows-gnu", "-mcpu=x86_64_v3", "-std=c++20",
                 "-O3", "-fno-sanitize=all", "-s", "-shared"]
        suffix = ".dll"
    else:
        raise RuntimeError("This release supports macOS and the Windows research toolchain.")
    spec = dict(host=sys.platform, machine=platform.machine(), flags=flags, sources=source)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
    root = ROOT / "_build" / key
    return root / ("oneflex" + suffix), root / "build.json", spec


def library() -> Path:
    path, note, spec = _target()
    if not path.is_file() or not note.is_file():
        raise RuntimeError("Build the local library first: python3 -m firstlook_kit prepare")
    if not path.resolve().is_relative_to(ROOT) or not note.resolve().is_relative_to(ROOT):
        raise RuntimeError("Unexpected library location")
    receipt = json.loads(note.read_text("utf-8"))
    if receipt["spec"] != spec or receipt["binary"] != _hash(path):
        raise RuntimeError("OneFlex library mismatch. Rebuild with prepare --rebuild.")
    return path


def prepare(*, zig: str | None = None, rebuild: bool = False) -> Path:
    """Compile the four C++20 translation units without running a game or benchmark."""
    path, note, spec = _target()
    if not rebuild and path.is_file() and note.is_file():
        return library()
    if sys.platform == "darwin":
        compiler = ["clang++"]
    else:
        compiler = [str(Path(zig).resolve()) if zig else "zig", "c++"]
    if not path.parent.resolve().is_relative_to(ROOT):
        raise RuntimeError("Unexpected build directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        result = Path(scratch) / path.name
        meta = Path(scratch) / note.name
        subprocess.run([*compiler, *spec["flags"], *UNITS, "-o", str(result)],
                       cwd=ROOT, check=True)
        if verify() != spec["sources"]:
            raise RuntimeError("OneFlex inputs changed during the build")
        info = dict(spec=spec, compiler=version, binary=_hash(result))
        meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        result.replace(path)
        meta.replace(note)
    return library()
