"""Synthetic boards only. No field log or image enters generation."""
import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'verification')]
from tools.make import make_set
from blind.rebuild import GROUPS

LEVELS = ROOT / 'out/levels.exe'
GENERATOR = 'aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
SETS = {'trial': (1797281321, 160), 'fresh': (1797381321, 1600)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    assert sys.platform == 'win32' and sha(LEVELS) == GENERATOR
    seeds, hashes = set(), set()
    old = ROOT / 'out/study'
    for name in ('dev','pilot','hold','lock','screen16','phone480'):
        path = old / name / 'manifest.csv'
        if path.exists():
            for r in csv.DictReader(path.read_text(encoding='utf-8-sig').splitlines()):
                seeds.add(r['seed'])
                hashes.add(r['sha256'])
    for name, (seed, count) in SETS.items():
        folder = ROOT / 'out/items' / name
        if not folder.exists():
            make_set(folder, ROOT, seed, count // len(GROUPS), GROUPS, LEVELS)
        manifest = folder / 'manifest.csv'
        rows = list(csv.DictReader(manifest.read_text().splitlines()))
        assert len(rows) == count and {int(r['seed']) for r in rows} == set(range(seed, seed+count))
        for r in rows:
            assert r['seed'] not in seeds and r['sha256'] not in hashes
            assert sha(folder / (r['case']+'.txt')) == r['sha256']
            seeds.add(r['seed'])
            hashes.add(r['sha256'])
        print(name, count, sha(manifest))


if __name__ == '__main__':
    prepare()
