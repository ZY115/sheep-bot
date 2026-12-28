"""Read only. Return in-memory anonymous maps (x,y,minimum exposure depth) -> local kind.

There is no API from this directory to a solver, trainer, tuner or model selector.
No raw game data or per-position maps are exported by the audit.
"""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'out' / 'mechanism'
BLIND = HERE.parent / 'blind'
PREFIX = 'a72bc3079f936b3a41a0628fa7d2bacd3a1e4595:verification/field/20261227/'
DIGEST = {174: 'dcd7e01f31ee02b42ff800cf170e1e2092802bb088db7372bd5b07ef972a8fdc',
          234: 'cea2f3fbdbc8e7286b8ae4e419861d040ef9df233a829d810130aeaa833ef06f'}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def above(x, y, known):
    return 1 + max((d for a,b,d in known if abs(x-a)<8 and abs(y-b)<8), default=0)


def complete():
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    h = BLIND/'holdout'/'live-174'
    assert digest(h/'layouts.json') == DIGEST[174]
    assert digest(BLIND/'round234.json') == DIGEST[234]
    live = runpy.run_path(str(h/'verify.py'))
    meta, data = live['load']()
    raw = json.loads((BLIND/'round234.json').read_bytes())
    with redirect_stdout(StringIO()):
        trace = live['check_trace'](meta, data)
        spots = live['check_layout'](data, trace)
        split = runpy.run_path(str(BLIND/'check.py'))['verify'](raw)
    assert split == (156, 48, 25286)
    out = {}
    for n, rows in [(174, [(v['x'], v['y'], v['kind'], v['level'])
                           for v in sorted(spots,key=lambda x: x['level'])]),
                    (234, [tuple(v[1:]) for v in raw['cards']])]:
        a = {}
        for x,y,k,d in rows:
            assert d == above(x,y,a) and k>=0
            a[x,y,d] = k
        assert len(a)==n and all(c%3==0 for c in Counter(a.values()).values())
        out[n] = a
    # 174 has a separately reported capture conflict. Also recompute depth in actual tap order.
    accepted = {}
    for event in trace:
        f = event['face']
        x,y = f['x'],f['y']
        accepted[x,y,above(x,y,accepted)] = f['kind']
    assert accepted == out[174]
    return out


def read_recent():
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    def read(path):
        return subprocess.check_output(['git','show',PREFIX+path],cwd=ROOT)
    manifest = json.loads(read('manifest.json'))
    games = {}
    for segment in manifest['segments']:
        if segment['level'] != 2:
            continue
        name = 'runs/'+segment['folder']+'/对局.jsonl'
        raw = read(name)
        assert sha256(raw).hexdigest()==manifest['files'][name]['sha256']
        games.setdefault(int(segment['game']),[]).extend(map(json.loads,raw.splitlines()))
    assert sorted(games)==[1,2,3,4]
    return games


def before_change(events):
    prior = 0
    for e in events:
        if e['event']=='rescue' and e['action']=='applied' and e['item']=='洗牌':
            break
        if e['event']!='plan':
            continue
        s = e['situation']
        if s['mixed'] or len(s['past'])+1<prior:
            break  # stop on relabelling/reset; ordinary single undo may reduce length by one
        prior = len(s['past'])
        yield e


def read_state(s):
    old = {}
    for x,y,z,k in s['past']:
        d = 3000-z
        assert x<1000 and k>=0 and d==above(x,y,old)
        old[x,y,d] = k
    lit = {}
    for t in s['tiles']:
        if not t['lit'] or t['x']>=1000:
            continue
        x,y = t['x'], t['y']
        key = x,y,above(x,y,old)
        assert key not in lit and key not in old and t['kind']>=0
        lit[key] = t['kind']
    return old,lit


def partial(games):
    maps, info = {}, {}
    for i, events in games.items():
        plans = list(before_change(events))
        s = plans[0]['situation']
        assert not s['past'] and not s['bar'] and plans[0]['step']==0
        assert all(f['sure'] for f in plans[0]['faces'])
        assert Counter(f['kind'] for f in plans[0]['faces'])==Counter(
            t['kind'] for t in s['tiles'] if t['lit'])
        a = {}
        for p in plans:
            old, lit = read_state(p['situation'])
            for xy,k in (old | lit).items():
                assert a.setdefault(xy,k)==k, 'inconsistent visible label'
        opening = {p:k for p,k in a.items() if p[2]==1}
        assert opening==read_state(s)[1]
        maps[i] = a
        info[i] = {'plans':len(plans),'last_step':plans[-1]['step'],
                   'opening_tiles':len(s['tiles']),
                   'opening_unknown':sum(t['kind']<0 for t in s['tiles']),
                   'stacks':sorted(t['pile'] for t in s['tiles'] if t['lit'] and t['pile'])}
    return maps, info


def prefix(a,d):
    return {p:k for p,k in a.items() if p[2]<=d}


def stats(a):
    c = Counter(a.values())
    return {'n':len(a), 'kinds':len(c), 'counts':sorted(c.values(),reverse=True),
            'pairs':sum(x*(x-1)//2 for x in c.values()), 'residue':sum(x%3 for x in c.values()),
            'min_deck_if_triples':sum((x+2)//3*3 for x in c.values())}


def shared(a,b):
    positions = sorted(a.keys() & b.keys())
    pa,pb = [{(p,q) for p,q in combinations(positions,2) if s[p]==s[q]} for s in (a,b)]
    return dict(positions=len(positions), pairs_a=len(pa), pairs_b=len(pb),
                common_pairs=len(pa&pb), up_to_renaming=pa==pb)


def describe(old,recent,info):
    def report(a):
        return {'opening':stats(prefix(a,1)), 'all_observed':stats(a),
                'layer_sizes':dict(sorted(Counter(k[2] for k in a).items())),
                'prefix_residue':[stats(prefix(a,i))['residue'] for i in range(1,1+max(p[2] for p in a))]}
    return {'earlier':{i:report(a) for i,a in old.items()},
            'evidence':{'live174_capture_conflicts':1, 'live174_no_item_witness':True,
                        'round234_no_item_witness':True, 'round234_original_157_cap':204,
                        'round234_states_exhausted':25286},
            'earlier_shared':shared(old[174],old[234]),
            'recent':{i:info[i]|report(a) for i,a in recent.items()},
            'recent_overlap':{f'{i}-{j}':{'opening':shared(prefix(a,1),prefix(b,1)),
                                           'all_observed':len(a.keys()&b.keys())}
                              for (i,a),(j,b) in combinations(recent.items(),2)},
            'recent_union':len(set.union(*(set(a) for a in recent.values()))),
            'recent_intersection':len(set.intersection(*(set(a) for a in recent.values()))),
            'earlier_recent_opening_overlap':len(prefix(old[174],1).keys()&prefix(recent[1],1).keys())}


def save(name,obj):
    WORK.mkdir(exist_ok=True,parents=True)
    path = WORK/(name+'.json')
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(name,digest(path),flush=True)


if __name__=='__main__':
    report = describe(complete(),*partial(read_recent()))
    for key in ['earlier','recent']:
        for i,row in report[key].items():
            print(i,row['opening'],row['all_observed']['n'])
    save('evidence',report)
