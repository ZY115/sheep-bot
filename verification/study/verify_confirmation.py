"""Independent Windows confirmation audit with the Python standard library.

The analysis takes input only from the fixed manifests and the unrounded
per-game counts. It does not call the policy, simulator or report code.
Run --collect NAME locally once for each finished comparison. Without this
option all checks use the compact committed tables and need no build.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = HERE / 'results/195-selection'
ARCHIVE = HERE / 'results/197-confirm'
HISTORY = HERE / 'results/01-replay/cpu-v1/round-1.csv'
SIZE = {'dev': 320, 'hold': 1280, 'lock': 6400}
EXPECTED = {
    'dev': 'be79c5b41ef4962326c8fb4958f7e4f63d5d166d1adff0c889cf0d7ee10561f8',
    'hold': '8e1f728fc06740a6c735857e5ee31fbfc8a70d530a7c51b8f8438a70d0e72204',
    'lock': '6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323',
}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def table(payload, n):
    records = list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    assert len(records) == n
    data = {int(row['case']): row for row in records}
    assert set(data) == set(range(n))
    return data


def design(name):
    raw = (FROZEN / (name + '.json')).read_bytes()
    assert sha(raw) == EXPECTED[name]
    cfg = json.loads(raw)
    assert cfg['n'] == SIZE[name] and cfg['dataset'] == name
    assert cfg['jobs'] == 16 and cfg['solver_threads'] == 1
    assert cfg['policies'] == ['stock', 'planf1e14p500r0']
    assert cfg['rules'] == {'p95_ratio': 1.05, 'alpha': .05, 'ci_multiplier': 1.96, 'illegal': 0}
    src = (FROZEN / 'v82-agent.json').read_bytes()
    assert sha(src) == cfg['configuration'] and json.loads(src)['exe'] == cfg['program']
    models = json.loads((FROZEN / 'weights.json').read_bytes())
    assert set(models) == set(cfg['models'])
    for key, rel in models.items():
        model = (ROOT / rel).resolve()
        assert model.is_relative_to(ROOT) and sha(model.read_bytes()) == cfg['models'][key]
    return cfg


def probability(gained, lost):
    # Two equal-probability tails. Recur over integer binomial coefficients.
    m = gained + lost
    term = tail = 1
    for j in range(1, min(gained, lost) + 1):
        term = term * (m + 1 - j) // j
        tail += term
    return min(1., (2 * tail) / (1 << m))


def effect(a, b, ids):
    n = len(ids)
    turns = Counter((int(a[i]['win']), int(b[i]['win'])) for i in ids)
    g, l = turns[0, 1], turns[1, 0]
    change = (g - l) / n
    radius = 1.96 * math.sqrt((g + l - n * change ** 2) / (n * (n - 1)))
    changed = sum(a[i]['path'] != b[i]['path'] for i in ids)
    return dict(gained=g, lost=l, paths_changed=changed, p=probability(g, l),
                delta_pp=100 * change,
                ci95_pp=[100 * (change - radius), 100 * (change + radius)])


def same(expected, actual):
    assert set(expected) == set(actual)
    for key, value in expected.items():
        if key == 'ci95_pp':
            assert len(actual[key]) == 2
            assert all(abs(x-y) <= .000501 for x, y in zip(value, actual[key]))
        elif key == 'delta_pp':
            assert abs(value - actual[key]) <= .000501
        else:
            assert actual[key] == value, (key, value, actual[key])


def inspect(name, cfg, data):
    n = SIZE[name]
    assert sha(data['manifest.csv']) == cfg['manifest']
    manifest = table(data['manifest.csv'], n)
    assert len({m['seed'] for m in manifest.values()}) == n
    assert len({m['sha256'] for m in manifest.values()}) == n
    assert Counter(m['group'] for m in manifest.values()) == cfg['groups']
    ordered = ''.join(f'{i}\r\n' for i in manifest).encode('ascii')
    assert sha(ordered) == cfg['order']
    result = json.loads(data['paired.json'])
    assert result['dataset'] == name and result['selection'] == EXPECTED[name]
    assert result['invalid'] == 0 and set(result['by_group']) == set(cfg['groups'])
    assert set(result['requests']) == set(cfg['policies'])
    tables, p95 = [], []
    for label, policy in zip(['stock', 'candidate'], cfg['policies']):
        meta = json.loads(data[label + '-meta.json'])
        payload = data[label + '.csv']
        assert meta['dataset'] == name and meta['results'] == sha(payload)
        assert meta['manifest'] == cfg['manifest'] and meta['ids'] == cfg['order']
        assert meta['exe'] == cfg['program'] and meta['build'] == cfg['configuration']
        assert meta['parameters'] == dict(cfg['settings'][policy], JOBS=16)
        assert meta['model'] == cfg['models']['solver/blind.bin']
        for tag in ['agent', 'other', 'third', 'later', 'height', 'batch_plan']:
            file = meta['parameters'].get('STUDY_' + tag.upper())
            assert meta.get(tag) == cfg['models'].get(file)
        games = table(payload, n)
        tables.append(games)
        total = Counter()
        elapsed = []
        for i, row in games.items():
            count = int(manifest[i]['n'])
            assert int(row['n']) == count and int(row['invalid']) == 0
            assert 0 <= int(row['steps']) <= count
            assert int(row['win']) == int(int(row['steps']) == count)
            ms = float(row['ms'])
            assert 0 <= ms < math.inf
            elapsed.append(ms)
            for k in ['steps', 'win', 'looks', 'visits_incl_review', 'guard']:
                value = int(row[k])
                assert value >= 0
                total[k] += value
        elapsed.sort()
        p95.append(elapsed[math.ceil(.95 * n) - 1])
        assert result[label] == dict(n=n, wins=total['win'], steps=round(total['steps'] / n, 2),
                                     visits=round(total['visits_incl_review'] / n),
                                     interventions=total['guard'], median_ms=round(elapsed[(n-1)//2], 3),
                                     p95_ms=round(p95[-1], 3))
        assert result['requests'][policy] == dict(games=n, wins=total['win'], taps=total['steps'],
                                                  looks=total['looks'], per_100=100*total['looks']/total['steps'])
    a, b = tables
    e = effect(a, b, range(n))
    same(e, result['outcomes'])
    for group in cfg['groups']:
        ids = [i for i in manifest if manifest[i]['group'] == group]
        expected = effect(a, b, ids)
        expected.update(stock=sum(int(a[i]['win']) for i in ids),
                        candidate=sum(int(b[i]['win']) for i in ids))
        same(expected, result['by_group'][group])
    assert result['p95_ratio'] == p95[1] / p95[0]
    passed = (e['ci95_pp'][0] > 0 and e['p'] < .05 and p95[1] / p95[0] <= 1.05)
    assert result['accepted'] is (passed if name == 'lock' else None)
    if name == 'hold':
        payload = HISTORY.read_bytes()
        assert sha(payload) == cfg['historical']
        original = table(payload, n)
        replay = effect(original, a, range(n))
        replay['changed'] = {k: sum(original[i][k] != a[i][k] for i in range(n))
                             for k in ('win', 'steps', 'looks', 'path', 'visits_incl_review', 'change', 'review')}
        same(replay, result['replay'])
    print(name, n, result['stock']['wins'], result['candidate']['wins'],
          e['gained'], e['lost'], result['outcomes']['ci95_pp'], result['accepted'])
    return {(v['seed'], v['sha256']) for v in manifest.values()}


def check(name, collect=False):
    cfg = design(name)
    local = ROOT / 'out/study'
    folder = local / ('confirm-' + name)
    paths = {'manifest.csv': local / name / 'manifest.csv', 'paired.json': folder / 'paired.json'}
    for tag, arm in zip(['stock', 'candidate'], cfg['policies']):
        paths[tag + '.csv'] = folder / arm / 'games.csv'
        paths[tag + '-meta.json'] = folder / arm / 'meta.json'
    def target(key):
        return ARCHIVE / (name + '-' + key + ('.gz' if key.endswith('.csv') else ''))
    if collect:
        assert sha((folder / 'selection.json').read_bytes()) == EXPECTED[name]
        data = {k: p.read_bytes() for k, p in paths.items()}
        inspect(name, cfg, data)
        ARCHIVE.mkdir(exist_ok=True)
        for k, raw in data.items():
            path = target(k)
            packed = gzip.compress(raw, mtime=0) if path.suffix == '.gz' else raw
            if path.exists():
                assert path.read_bytes() == packed
            else:
                with path.open('xb') as f:
                    f.write(packed)
    data = {}
    for k in paths:
        dest = target(k)
        raw = dest.read_bytes()
        data[k] = gzip.decompress(raw) if dest.suffix == '.gz' else raw
    return inspect(name, cfg, data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', choices=SIZE)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        assert not args.collect
        for key in SIZE:
            d = design(key)
            p = ROOT / 'out/study' / key
            raw = (p / 'manifest.csv').read_bytes()
            manifest = table(raw, SIZE[key])
            order = ''.join(f'{i}\r\n' for i in manifest).encode('ascii')
            assert sha(raw) == d['manifest'] and sha(order) == d['order']
        print('Plans, models, manifests and orders verified')
    elif args.collect:
        check(args.collect, True)
    else:
        decks = set().union(*(check(key) for key in SIZE))
        assert len(decks) == len({k for k, _ in decks}) == len({v for _, v in decks}) == sum(SIZE.values())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must remain enabled')
    main()
