"""Can rejecting unsolvable uniform permutations alone account for the two diagnostics?

Pure null experiment. The witness checker receives generated assignments, not the
historical route, game labels, observed order, policy or any previous outcomes.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import log,sqrt
from random import Random
import json
import sys
from evidence import complete, digest, HERE, WORK, save
from certificates import EXE
from pilots import many, RANGES

N = 4096
BUDGET = 80000
BITS = 17
SEED = 1907122800


def task(spec):
    coord,bag,first,count = spec
    maps = []
    for i in range(first,first+count):
        names = bag.copy()
        Random(SEED+100000*len(coord)+i).shuffle(names)
        maps.append(dict(zip(coord,names)))
    return len(coord),Counter(many(maps,6,BUDGET,BITS))


def main():
    assert sys.platform=='win32' and __debug__
    build = json.loads(EXE.with_suffix('.json').read_bytes())
    assert digest(EXE)==build['exe'] and digest(HERE/build['source'])==build['sha256']
    # Only a shape and sorted multiplicities. Never reuse any original positional labels.
    tasks = []
    for n,a in complete().items():
        bag = [j for j,c in enumerate(sorted(Counter(a.values()).values())) for _ in range(c)]
        assert len(bag)==n
        tasks.extend((sorted(a),bag,i,16) for i in range(0,N,16))
    stats = {174:Counter(),234:Counter()}
    with ProcessPoolExecutor(16) as pool:
        for i,(n,counts) in enumerate(pool.map(task,tasks),1):
            stats[n].update(counts)
            if not i%64:print(n,sum(stats[n].values()),stats[n],flush=True)
    out = dict(seed=SEED,trials_per_shape=N,limit=BUDGET,bits=BITS,variants=RANGES,
               jobs=16,build=build,confidence=0.99,procedure='one-sided Hoeffding union over 2 shapes')
    bounds = json.loads((WORK/'bounds.json').read_bytes())
    for n,c in stats.items():
        assert sum(c.values())==N
        # For a uniform placement, probability of a certificate <= probability of solvability.
        # Union bound over the two one-sided lower confidence limits. Works with unknowns.
        lower = max(0.,c['found']/N-sqrt(log(2/.01)/(2*N)))
        assert lower>0
        # Illustrate two pre-existing anomalies, corrected for the 4 depth scans within each
        # deck, then across both decks. This does not adjust for discovering a new statistic.
        metric = 'exhausted' if n==174 else 'residue'
        p = bounds[str(n)][metric]['bonferroni_board']
        out[n] = dict(result=c,lower=lower,statistic=metric,conditional_ceiling=min(1.,2*p/lower))
    print({i:out[i] for i in stats})
    save('selection_bias',out)


if __name__=='__main__':
    main()
