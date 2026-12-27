"""Replay the public, anonymous 234-card reconstruction. Diagnostic only.

The historical 156-tap prefix is fed verbatim only for the corrected task.
For the full task all visible records are regenerated, including the opening.
Never send the identifiers, total size, or chosen completion to the child.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from prefix import Replay, load_start, solver
from device import Session
from decider import parameters
from run import sha


def start_at(offset, threshold, permute=None):
    if offset not in (0, 156):
        raise ValueError(offset)
    v = load_start('corrected')
    if not offset:
        v = solver.Situation([], [], v.kinds, [0] * v.kinds, [0] * v.kinds, hidden=-1)
    game = Replay(v, threshold)
    if permute is not None:
        # Only the order of the simulator's private records changes.
        random.Random(permute).shuffle(game.left)
    if not offset:
        v = game.observe()
    assert v.hidden == -1 and len(v.past) == offset
    return game, v


def check_record():
    game, _ = start_at(0, .4)
    checkpoint = load_start('corrected')
    for i in range(156):
        _, x, y, kind, _ = game.left[0]
        assert game.take(solver.Tile(x, y, 1000, kind, 0)) == i + 1
    assert game.cleared == checkpoint.cleared and game.bar == checkpoint.bar
    assert len(game.left) == 78


def play(pipe, offset, threshold, seed=1, most=12, permute=None, actions=None):
    game, v = start_at(offset, threshold, permute)
    trace = []
    first = None
    requests = 0
    while game.left:
        a = solver.decide(v, seconds=0, threads=1, rollouts=240, most=most,
                          seed=seed+len(v.past), session=pipe)
        requests += 1
        if not a.line:
            assert len(v.bar) == 6
            assert all(not t.lit or v.bar.count(t.kind) < 2 for t in v.tiles)
            break
        if first is None:
            first = v.tiles[a.line[0]]
        game.mind = list(a.mind)
        plan = v.tiles
        begin = len(trace)
        for i in a.line:
            assert 0 <= i < len(plan)
            t = plan[i]
            actual = next((p for p in v.tiles if p.lit and
                           (p.x,p.y,p.kind) == (t.x,t.y,t.kind)), None)
            if actual is None:
                break
            trace.append(game.take(actual))
            if actions is not None:
                actions.append((offset+begin,offset+len(trace),i,trace[-1]))
            v = game.observe()
        assert len(trace) > begin
    assert not game.left or len(game.bar) == 6
    path = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
    return dict(offset=offset, threshold=threshold, seed=seed, most=most, requests=requests,
                first_x=first.x, first_y=first.y, first_kind=first.kind,
                steps=len(game.past), win=int(not game.left and not game.bar), path=path)


def evaluate(a):
    check_record()
    metadata = dict(exe=sha(a.exe), repeat=a.repeat, start=a.start, permuted=a.permute, params={})
    with a.output.open('x', newline='', encoding='utf8') as fp:
        writer = None
        for arm in a.arms:
            cfg = parameters(arm)
            metadata['params'][arm] = dict(cfg=cfg, checksums={k:sha(Path(path))
                for k,path in cfg.items() if path.endswith('.bin')})
            with Session(a.exe,solver.NET,cfg) as pipe:
                for offset in a.offsets:
                    for threshold in a.thresholds:
                        for repeat in range(a.start,a.start+a.repeat):
                            seed=1+104729*repeat
                            before=pipe.search
                            r = play(pipe,offset,threshold,seed=seed,most=a.most)
                            searches=pipe.search-before
                            if a.permute:
                                assert r == play(pipe,offset,threshold,seed=seed,most=a.most,permute=324811)
                            r['searches']=searches
                            if not writer:
                                writer = csv.DictWriter(fp, fieldnames=['arm', *r])
                                writer.writeheader()
                            writer.writerow(dict(arm=arm, **r))
                            fp.flush()
                            print(arm, offset, threshold, seed, r['first_kind'], r['steps'], r['win'])
                            pipe.records.clear()
    metadata['csv'] = sha(a.output)
    a.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('exe', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('arms', nargs='+')
    p.add_argument('--thresholds', type=float, nargs='+', default=[.4])
    p.add_argument('--offsets', type=int, nargs='+', default=[0,156])
    p.add_argument('--most', type=int, default=12)
    p.add_argument('--permute', action='store_true')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--start', type=int, default=0)
    evaluate(p.parse_args())
