"""Verify package contents and build a local CPU library with a host-specific cache."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
UNITS = ("adviser/feature_entry.cpp", "bottleneck/context.cpp", "returns/match_pairs.cpp",
         "bridges/fronts.cpp", "hazard/inference.cpp")
EXTRA = ("partial/tower.cpp", "closures/peaks.cpp", "reach.hpp", "adviser/context.f32",
         "public_risk/y.f32", "public_risk/numeric.json")
PYTHON = ("adviser/reader.py", "returns/return_api.py", "forward/recommend.py",
          "hazard/observables.py", "hazard/policy_math.py", "hazard/public_peak.py",
          "public_risk/suggest.py", "public_risk/resume.py")
LOCAL = ("__init__.py", "__main__.py", "_native.py", "api.py", "frames.py")
PACKAGES = tuple(sorted({str(Path(name).parent) for name in PYTHON}))
INPUTS = (*UNITS, *EXTRA, *PYTHON, *LOCAL, *(key + "/__init__.py" for key in PACKAGES))
MAC_FLAGS = ("-std=c++20", "-O3", "-fPIC", "-fvisibility=hidden")
WIN_FLAGS = ("-target", "x86_64-windows-gnu", "-mcpu=x86_64_v3", "-std=c++20", "-O3",
             "-fno-sanitize=all", "-s", "-shared")


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify() -> dict[str, str]:
    if sys.version_info < (3, 11) or not __debug__:
        raise RuntimeError("Use Python 3.11 or newer without -O")
    manifest = json.loads((ROOT / "sources.json").read_bytes())
    if set(manifest) != set(INPUTS):
        raise RuntimeError("Incomplete Resume source manifest")
    for name, digest in manifest.items():
        file = ROOT / name
        if not file.resolve().is_relative_to(ROOT) or not file.is_file() or _hash(file) != digest:
            raise RuntimeError(f"Unexpected or missing package input {name}")
    return manifest


def _target():
    manifest = verify()
    if sys.platform == "darwin":
        flags, suffix = [*MAC_FLAGS, "-dynamiclib"], ".dylib"
    elif sys.platform == "win32":
        flags, suffix = list(WIN_FLAGS), ".dll"
    else:
        raise RuntimeError("Build on macOS or with the Windows research toolchain")
    spec = dict(system=sys.platform, machine=platform.machine(), flags=flags, sources=manifest)
    key = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
    folder = ROOT / "_build" / key
    if not folder.resolve().is_relative_to(ROOT):
        raise RuntimeError("Unexpected build directory")
    return folder / ("resume" + suffix), folder / "build.json", spec


def library() -> Path:
    path, note, spec = _target()
    if not path.is_file() or not note.is_file():
        raise RuntimeError("Run python3 -m resume_kit prepare with this Python first")
    if not all(p.resolve().is_relative_to(ROOT) for p in (path, note)):
        raise RuntimeError("Unexpected library location")
    saved = json.loads(note.read_bytes())
    if saved["spec"] != spec or saved["binary"] != _hash(path):
        raise RuntimeError("Library mismatch. Run python3 -m resume_kit prepare --rebuild")
    return path


def prepare(*, zig: str | None = None, rebuild: bool = False) -> Path:
    """Only build trusted, local sources. No download, regression, or game access."""
    output, note, spec = _target()
    if not rebuild and output.is_file() and note.is_file():
        return library()
    if sys.platform == "darwin":
        compiler = ["clang++"]
    else:
        compiler = [str(Path(zig).resolve(strict=True)) if zig else "zig", "c++"]
        if subprocess.check_output([compiler[0], "version"], text=True).strip() != "0.15.2":
            raise RuntimeError("Windows requires the research toolchain, Zig 0.15.2")
    version = subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        product = Path(tmp) / output.name
        receipt = Path(tmp) / note.name
        subprocess.run([*compiler, *spec["flags"], *UNITS, "-o", str(product)], cwd=ROOT, check=True)
        if verify() != spec["sources"]:
            raise RuntimeError("Source changed during build")
        meta = dict(spec=spec, compiler=version, binary=_hash(product))
        receipt.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        product.replace(output)
        receipt.replace(note)
    return library()
