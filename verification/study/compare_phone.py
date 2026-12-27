"""Post-hoc adjudication of opposite outcomes on the same virtual phone deck.

The winning line is a witness for a shared prefix. Reordering the next
action may extend that lower bound. Failed reordering alone proves nothing.
No action IDs, geometry, pictures or move lists go to the summary.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import subprocess
from run import sha, BASE, rows, indexed
from record import write

CASES = {
    'glass': ('phone320', 'glass', 'safe7q', 320),
    'noise': ('phone480', 'shifts480', 'selected', 480),
}
JUDGE = 'b0744a1c0eb17adbb902194410f2d3e9c2b11ae0c79e48b5e069df4bbacda45e'


class Audit:
    def __init__(self, file):
        cards = [tuple(map(int, row.split())) for row in file.read_text().splitlines()]
        self.parents = [sum(1 << j for j, (u, v, h, _) in enumerate(cards)
                            if h > z and abs(x-u) < 8 and abs(y-v) < 8)
                        for x, y, z, _ in cards]
        self.suit = [c[3] for c in cards]
        self.n = len(cards)
        self.start = (1 << self.n) - 1

    def scan(self, path):
        left = self.start
        bars = [0] * (max(self.suit) + 1)
        used = 0
        for i in path:
            bit = 1 << i
            if not bit & left or left & self.parents[i]:
                return None
            left ^= bit
            kind = self.suit[i]
            if bars[kind] == 2:
                bars[kind] = 0
                used -= 2
            else:
                bars[kind] += 1
                used += 1
            if used > 6:
                return None
        legal = sum(bool(left & (1 << i)) and not left & self.parents[i] and
                    (used < 6 or bars[k] == 2) for i, k in enumerate(self.suit))
        return left.bit_count(), used, legal

    def extend(self, chosen, witness, start):
        # Successful attempts are certified by full replay, including all
        # parent links and the tray limit, independently of the C++ judge.
        assert self.scan(witness) == (0, 0, 0)
        assert chosen[:start] == witness[:start]
        witness = witness.copy()
        k = start
        while k < len(chosen):
            x = chosen[k]
            t = self.suit[x]
            j = witness.index(x, k)
            if j != k:
                attempt = witness[:k] + [x] + witness[k:j] + witness[j+1:]
                if not self.scan(attempt):
                    # Try a label-preserving exchange when direct rotation
                    # would fill slot seven at an intermediate point.
                    first = next(i for i in range(k, j+1) if self.suit[witness[i]] == t)
                    attempt = witness.copy()
                    attempt[first], attempt[j] = attempt[j], attempt[first]
                    attempt[k:first+1] = [x] + attempt[k:first]
                    if not self.scan(attempt):
                        break
                witness = attempt
            assert witness[k] == x
            k += 1
        assert witness[:k] == chosen[:k] and self.scan(witness) == (0, 0, 0)
        return k


def prepare(name, out):
    local, source, new, count = CASES[name]
    data, root = BASE / local, BASE / source
    manifest = indexed(root/'manifest.csv')
    full = rows(data/'trials.csv')
    assert len(manifest) == count
    all_rows = {(int(r['case']), r['arm']): r for r in full}
    assert len(full) == len(all_rows)
    entries = []
    ids = []
    for i in range(count):
        a, b = [all_rows[i, k] for k in ('stock', new)]
        meta = manifest[i]
        assert a['group'] == b['group'] == meta['group'] and a['n'] == b['n'] == meta['n']
        file = root/f'{i}.txt'
        assert sha(file) == meta['sha256']
        paths = []
        for row in (a, b):
            p = data / row['arm'] / f'{i}.local'
            assert sha(p) == row['path']
            path = json.loads(p.read_text())
            assert len(path) == int(row['accepted'])
            paths.append(path)
        prefix = next((k for k, (x, y) in enumerate(zip(*paths)) if x != y), min(map(len, paths)))
        u, v = int(a['win']), int(b['win'])
        outcome = {(0,0): 'neither', (1,1): 'both', (0,1): 'gain', (1,0): 'loss'}[u, v]
        record = dict(case=i, group=a['group'], condition=a.get('condition','normal'), outcome=outcome,
                      stock_taps=len(paths[0]), new_taps=len(paths[1]), common=prefix,
                      equal=int(paths[0] == paths[1]), lower=None, status='unchanged',
                      last_live=None, first_dead=None, fatal=None, delay=None, hit=None,
                      held=None, live_choices=None, dead_choices=None, unknown=None)
        entries.append(record)
        if u == v:
            continue
        good = paths[0 if u else 1]
        bad = paths[1 if u else 0]
        r = b if u else a
        record['status'] = 'nonterminal'
        if any(int(r[k]) for k in ['overflow', 'legal']) or not int(r['synchronized']) or int(r['bar']) != 6:
            continue
        audit = Audit(file)
        assert audit.scan(bad) == (audit.n-len(bad), 6, 0)
        assert prefix < len(bad)
        record['lower'] = audit.extend(bad, good, prefix)
        assert record['lower'] < len(bad)
        # Only use the post-game physical index. There is no information
        # on how many accepted taps were originally part of one request.
        with (out/f'{i}.taps.csv').open('x', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['case', 'after', 'step', 'tile', 'judge'])
            writer.writerows((i, 0, step, 0, tile) for step, tile in enumerate(bad, 1))
        ids.append(i)
    (out/'ids').write_text(''.join(f'{i}\n' for i in ids))
    print(name, 'contrasts', len(ids), flush=True)
    return entries, root, data


def conclude(out, entries, root):
    summaries = {}
    for p in sorted(out.glob('proof*/cases.csv')):
        for r in rows(p):
            i = int(r['case'])
            ref = entries[i]
            assert r['status'] in ('lost', 'unknown')
            audit = Audit(root / f'{i}.txt')
            taps = [int(v['judge']) for v in rows(out / f'{i}.taps.csv')]
            lo, hi = int(r['lo']), int(r['hi'])
            assert len(taps) == int(r['steps'])
            if lo >= 0:
                path = list(map(int, (p.parent / f'{i}.witness').read_text().split()))
                assert path[:lo] == taps[:lo] and audit.scan(path) == (0, 0, 0)
            lo = max(lo, ref['lower'])
            if i in summaries:
                lo = max(lo, ref['last_live'])
                hi = min(hi, ref['first_dead'])
            assert ref['common'] <= ref['lower'] <= lo < hi <= len(taps)
            ref.update(status='exact' if lo+1 == hi else 'bounds', last_live=lo, first_dead=hi)
            summaries[i] = ref
            if lo+1 != hi:
                continue
            cards = audit.scan(taps[:lo])
            k = audit.suit[taps[lo]]
            had = sum(audit.suit[j] == k for j in taps[:lo]) % 3
            ref.update(fatal=hi, delay=len(taps)-hi, hit=int(had == 2), held=cards[1])
            if r['status'] == 'lost':
                assert hi == int(r['boundary'])
                options = [v for v in rows(p.parent/f'{i}.labels.csv')
                           if int(v['after']) == lo and v['legal'] == '1']
                counts = Counter(int(v['status']) for v in options)
                assert len(options) == cards[2] == sum(counts[x] for x in (1,0,-1))
                assert counts[1] and counts[0]
                ref.update(live_choices=counts[1], dead_choices=counts[0], unknown=counts[-1])
    assert set(summaries) == set(map(int, (out/'ids').read_text().split()))
    for key in ['gain', 'loss']:
        group = [v for v in summaries.values() if v['outcome'] == key]
        exact = [v for v in group if v['status'] == 'exact']
        delays = [v['delay'] for v in exact]
        print(key, len(group), 'moved', sum(v['lower'] > v['common'] for v in group),
              'live after first difference', sum(v['last_live'] > v['common'] for v in group),
              'exact', len(exact), 'delay', statistics.median(delays) if delays else None,
              'hits', sum(v['hit'] for v in exact), flush=True)
    write(out/'comparison.csv', entries)


def main(args):
    out = BASE / ('phone-audit-' + args.study)
    assert 1 <= args.jobs <= 16 and sha(args.judge) == JUDGE
    params = dict(prefix=args.nodes, beam=args.beam, jobs=args.jobs, tool=sha(args.judge))
    if not args.extend:
        out.mkdir()
        entries, root, data = prepare(args.study, out)
        params.update(trials=sha(data/'trials.csv'), manifest=sha(root/'manifest.csv'),
                      code=sha(__file__))
        with (out/'parameters.json').open('x') as f:
            json.dump(params, f, indent=2)
        write(out/'initial.csv', entries)
        ids = out/'ids'
        dest = out/'proof1'
    else:
        keys = [int(r['case']) for r in rows(out/'comparison.csv') if r['status'] == 'bounds']
        assert keys
        ids = out/'more.ids'
        with ids.open('x') as f:
            f.writelines(f'{i}\n' for i in keys)
        with (out/'extension.json').open('x') as f:
            json.dump(params, f, indent=2)
        _, source, _, _ = CASES[args.study]
        root = BASE / source
        entries = rows(out/'initial.csv')
        for r in entries:
            for k in ('case', 'stock_taps', 'new_taps', 'common', 'equal', 'lower'):
                if r[k] != '':
                    r[k] = int(r[k])
        dest = out/'proof2'
    subprocess.run([args.judge, root, ids, out, dest, str(args.jobs),
                    str(args.nodes), '0', str(args.beam)], check=True)
    conclude(out, entries, root)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    cli = argparse.ArgumentParser()
    cli.add_argument('study', choices=CASES)
    cli.add_argument('--judge', type=Path, default=BASE/'judge52.exe')
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--nodes', type=int, default=50000)
    cli.add_argument('--beam', type=int, default=96)
    cli.add_argument('--extend', action='store_true')
    main(cli.parse_args())
