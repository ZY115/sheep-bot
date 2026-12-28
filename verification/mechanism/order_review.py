"""Check recognition, accounting and timing of the change found by the order test."""
from collections import Counter
from math import comb
import json
from evidence import digest, HERE, WORK, read_recent, before_change, save
from prequential import frame
from order_test import sequence,stat


def audit(events):
    seen,confirmed,at = {},set(),{}
    plans = list(before_change(events))
    for e in plans:
        s = e['situation']
        past,tiles = frame(s)
        # The tray, cleared groups and removed rack must account for every earlier tap.
        stock = Counter(s['bar'])+Counter({j:n for j,n in enumerate(s['cleared'])})
        stock+=Counter({j:n for j,n in enumerate(s['out'])})
        stock+=Counter(t['kind'] for t in s['tiles'] if t['x']>=1000 and t['kind']>=0)
        assert stock==Counter(past.values())
        assert all(seen[p]==k for p,k in past.items())
        confirmed.update(past)
        for p in sorted(tiles,key=lambda p:(p[1],p[0],p[2])):
            t,lit = tiles[p]
            assert seen.setdefault(p,t.k)==t.k
            at.setdefault(p,e['step'])
            if lit:confirmed.add(p)
    word,initial = sequence(events)
    assert list(seen.values())==word
    assert len(confirmed)<=len(word)
    totals = Counter(word)
    known = Counter(seen[p] for p in confirmed)
    def budget(c):
        # Assume exactly 15 types, with each represented by at least 3 cards.
        least = [3*max(1,(c[i]+2)//3) for i in range(15)]
        assert c.keys()<=set(range(15))
        return dict(observed=sum(c.values()),distinct=len(c),minimum=sum(least),
                    minimum_balanced=sum(max(n,max(least)-3) for n in least))
    return dict(plans=len(plans),opening=initial,all=budget(totals),confirmed=budget(known)),(seen,at,confirmed)


def main():
    raw = WORK/'order_test.json'
    source = json.loads(raw.read_bytes())
    reference = HERE/'results'/'audit'/'order_test.json'
    assert digest(reference)=='50b75396eb45ee578ce24c5d9bdb4eef57161fc7ed01a4bb4647629e148cee88'
    previous = json.loads(reference.read_bytes())
    # Fresh builds can have a different Git commit or executable digest.
    assert source | {'build':previous['build']} == previous
    assert source['build']['sha256']==previous['build']['sha256']
    assert all(digest(HERE/k)==v for k,v in source['source'].items())
    p,g,n = min((x['p'],int(i),int(j)) for i,d in source['games'].items()
                for j,x in d['tests'].items())
    all_games = read_recent()
    report = dict(input=digest(raw),code=digest(HERE/'order_review.py'),games={})
    for i,events in all_games.items():
        report['games'][i],detail = audit(events)
        if i==g:target = detail
    seen,at,confirmed = target
    selected = list(seen)[:n]
    assert all(p in confirmed for p in selected)
    word = [seen[p] for p in selected]
    best,m,unit = stat(word,16)
    trial = source['games'][str(g)]['tests'][str(n)]
    assert trial['cut']==m and float(best)==trial['max_pearson']
    a,b = Counter(word[:m]),Counter(word[m:])
    j = max(b.keys()-a.keys(),key=b.get)
    run = at[selected[m]]
    first = min(e['step'] for e in all_games[g] if e['event'] in ('resume','rescue'))
    assert at[selected[m-1]]<run<first and at[selected[-1]]<first
    report['detail'] = dict(game=g,n=n,cut=m,confirmed=len(selected),end_step=at[selected[-1]],
                         last_before=at[selected[m-1]],first_after=run,first_resume_or_item=first,
                         fresh_occurrences=b[j],first_batch=sum(at[q]==run for q in selected),
                         fresh_in_first_batch=sum(at[q]==run and seen[q]==j for q in selected),
                         fixed_event_only=comb(n-m,b[j])/comb(n,b[j]))
    print(report)
    save('order_review',report)


if __name__=='__main__':
    main()
