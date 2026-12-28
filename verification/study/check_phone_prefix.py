"""Validate the recorded dead prefixes using the exchange-pruned judge.

A lower bound needs an independently replayable winning continuation.
For an exact boundary also reprove its next state with a new memo table.
"""
import argparse
import json
import subprocess
from compare_phone import CASES, BASE, Audit, rows, sha, write


def check(source, cache):
    out = BASE / ('phone-audit-' + source)
    game, decks, candidate, size = CASES[source]
    judge = BASE / 'exchange.exe'
    refined = out/'deeper/comparison.csv'
    path = refined if refined.is_file() else out/'comparison.csv'
    entries = rows(path)
    assert len(entries) == size
    proofs = []
    for r in entries:
        if r['status'] != 'exact':
            continue
        winner, loser = ('stock',candidate) if r['outcome']=='loss' else (candidate,'stock')
        i = r['case']
        files = [BASE/game/t/f'{i}.local' for t in (winner,loser)]
        good, bad = [json.loads(f.read_text()) for f in files]
        k = int(r['last_live'])
        assert k + 1 == int(r['first_dead']) == int(r['fatal'])
        deck = BASE/decks/f'{i}.txt'
        taps = out/f'{i}.taps.csv'
        assert [int(v['judge']) for v in rows(taps)] == bad
        audit = Audit(deck)
        assert audit.scan(good) == (0,0,0)
        assert audit.scan(bad) == (audit.n-len(bad),6,0)
        prefix = int(r['common'])
        assert good[:prefix] == bad[:prefix] and good[prefix] != bad[prefix]
        assert audit.extend(bad,good,prefix) == int(r['lower'])
        proved = False
        candidates = [p for p in (out/'proof1'/f'{i}.witness',out/'proof2'/f'{i}.witness') if p.exists()]
        candidates.extend((out/'deeper').glob(f'{i}-*.witness'))
        for p in candidates:
            trace = [int(t) for t in p.read_text().split()]
            assert audit.scan(trace) == (0,0,0)
            if bad[:k] == trace[:k] or audit.extend(bad,trace,prefix) == k:
                proved = True
                break
        if not proved:
            assert int(r['lower']) == k
        temp = out / f'inconsistent-{i}.witness'
        assert not temp.exists()
        cmd = [judge, deck, taps, str(k+1), str(cache), str(cache), '1', temp]
        a,b,n,m,x,y,z = map(int,subprocess.check_output(cmd,text=True).strip().split(','))
        assert a == k+1 and b in (-1,0)
        proofs.append(dict(case=i, live=k, tested=a, status=b, nodes=n,
                           memo=m, offers=x, removed=y, hidden=z))
    print('verified live', len(proofs), 'reproved dead',sum(p['status']==0 for p in proofs),
          'nodes',sum(p['nodes'] for p in proofs),flush=True)
    write(out/'fresh.csv',proofs)
    meta = dict(exe=sha(judge),code=sha(__file__),input=sha(path),output=sha(out/'fresh.csv'),budget=cache)
    (out/'fresh.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('study',choices=CASES)
    p.add_argument('--cache',type=int,default=2000000)
    a=p.parse_args()
    check(a.study,a.cache)
