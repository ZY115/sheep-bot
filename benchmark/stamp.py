"""Stamp only the inputs of the portable research executable."""
from pathlib import Path
from hashlib import sha256
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def signature():
    paths = [ROOT/'verification/blind/race.cpp', HERE/'driver.hpp', HERE/'data.hpp']
    paths.extend(f for f in (ROOT/'solver').iterdir() if f.suffix in ('.hpp', '.inc'))
    rows = [f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT).as_posix()}\n" for f in sorted(paths)]
    return sha256(''.join(rows).encode('ascii')).hexdigest()[:16]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    out = HERE/'version.hpp'
    code = signature()
    info = f'#pragma once\nconstexpr const char* codeVersion="{code}";\n'.encode('ascii')
    if cli.parse_args().check:
        if out.read_bytes()!=info:
            raise SystemExit('Benchmark inputs changed. Rebuild the reference or check the Git revision.')
    else:
        out.write_bytes(info)
    print(code)
