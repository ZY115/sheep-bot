"""Fresh seeds for development, second-stage screening and one locked comparison."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'verification')]
from tools.make import make_set
from blind.rebuild import GROUPS, unpack

SETS = {
    'dev': (435721003, 320, 'bb7e6ec95aba92d2da336736abcb313b09bae4f9ebae5f45e827f446b3a1a831'),
    'pilot': (680217263, 1600, '8bb75732fd4e5673276e2986f0d63602789734e81d7cf039e648755b834e7c7d'),
    'lock': (1428651097, 6400, '1b48be585775faefab3847233289051bd708290c916e30c34d265c10a022e370')
}


def prepare(base, generator):
    distinct=set()
    for tag in ('hold', *SETS):
        dest = base/tag
        if dest.exists():
            raise FileExistsError(dest)
        if tag=='hold':
            unpack(dest)
        else:
            start, count, digest = SETS[tag]
            make_set(dest, ROOT, start, count//len(GROUPS), GROUPS, generator)
            if sha256((dest/'manifest.csv').read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Unexpected {tag} manifest. Check generator build and platform.')
        with (dest/'manifest.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        for r in rows:
            h=r['sha256']
            if h in distinct or sha256((dest/(r['case']+'.txt')).read_bytes()).hexdigest()!=h:
                raise ValueError(f'Duplicate or corrupt board in {tag}')
            distinct.add(h)
        (dest/'all.ids').write_text(''.join(r['case']+'\n' for r in rows))
        print(tag,len(rows),flush=True)


if __name__=='__main__':
    prepare(ROOT/'out/study', ROOT/'out/levels.exe')
