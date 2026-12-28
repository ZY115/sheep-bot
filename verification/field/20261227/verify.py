"""Verify the archived field recordings without running the solver."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    files = manifest['files']
    problems = []
    for name, expected in files.items():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            problems.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']:
            problems.append(name)
    if problems:
        raise SystemExit('Missing or changed files\n' + '\n'.join(problems))
    print(f"OK: {len(files)} files, {manifest['games']} games, {len(manifest['segments'])} segments")


if __name__ == '__main__':
    main()
