"""When neither player won, did either keep a valid continuation longer?

This is post-game analysis. A failure to construct a witness within the
allowance is never coded as an impossible deal. No trajectories leave out/.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from compare_phone import Audit, CASES, JUDGE, BASE, indexed, rows, sha, write


def count(information, deck, k):
    audit = Audit(deck)
    moves = [int(r['judge']) for r in rows(information/f'{k}.taps.csv')]
    proof = indexed(information/'proof/cases.csv')[k]
    lo, hi = int(proof['lo']), int(proof['hi'])
    assert int(proof['steps']) == len(moves)
    assert -1 <= lo < hi <= len(moves)
    if lo >= 0:
        actions = list(map(int, (information/f'proof/{k}.witness').read_text().split()))
        assert actions[:lo] == moves[:lo] and audit.scan(actions) == (0,0,0)
    info = dict(last_live=lo, first_dead=hi, held=None, hit=None, delay=None, status=proof['status'])
    if lo >= 0 and hi == lo + 1:
        assert int(proof['boundary']) == hi
        kind = audit.suit[moves[lo]]
        info.update(held=audit.scan(moves[:lo])[1],
                    hit=int(sum(audit.suit[j] == kind for j in moves[:lo]) % 3 == 2),
                    delay=len(moves)-hi)
    return info


def analyze(which, jobs, out, collect):
    source, inputs, second, size = CASES[which]
    data, root = BASE/source, BASE/inputs
    judge = BASE/'judge52.exe'
    assert sha(judge) == JUDGE
    assert 1 <= jobs <= 16
    entries = {(int(r['case']),r['arm']):r for r in rows(data/'trials.csv')}
    manifest = indexed(root/'manifest.csv')
    pair = ('stock',second)
    common = [i for i in range(size) if all(entries[i,t]['win']=='0' for t in pair)]
    usable = [i for i in common if all(entries[i,t]['synchronized']=='1' and
              entries[i,t]['overflow']=='0' and entries[i,t]['legal']=='0' and
              entries[i,t]['bar']=='6' for t in pair)]
    params = dict(code=sha(__file__), tool=JUDGE, study=which, pairs=len(common), used=len(usable),
                  prefix=24000, beam=48, jobs=jobs, trials=sha(data/'trials.csv'),
                  manifest=sha(root/'manifest.csv'))
    if not collect:
        out.mkdir()
        with (out/'parameters.json').open('x') as f:
            json.dump(params, f, indent=2)
        (out/'ids').write_text(''.join(f'{i}\n' for i in usable))
        print('paired losses',len(usable),len(common),flush=True)
        for t in pair:
            p=out/t
            p.mkdir()
            for i in usable:
                path = data/t/f'{i}.local'
                assert sha(path) == entries[i,t]['path']
                raw = root/f'{i}.txt'
                assert sha(raw) == manifest[i]['sha256']
                audit = Audit(raw)
                moves = json.loads(path.read_text())
                assert audit.scan(moves) == (audit.n-len(moves),6,0)
                write(p/f'{i}.taps.csv', [dict(case=i,after=0,step=q+1,tile=0,judge=x)
                                         for q,x in enumerate(moves)])
            subprocess.run([judge,root,out/'ids',p,p/'proof',str(jobs),'24000','0','48'],check=True)
    else:
        assert params == json.loads((out/'parameters.json').read_text())
    results = []
    for k in common:
        r = dict(case=k, group=manifest[k]['group'], condition=entries[k,'stock'].get('condition','normal'),
                 stock_taps=int(entries[k,'stock']['accepted']), new_taps=int(entries[k,second]['accepted']),
                 relative='nonterminal')
        for key in ['stock','new']:
            for column in ('last_live','first_dead','held','hit','delay','status'):
                r[key+'_'+column] = None
        if k in usable:
            a,b = [count(out/t,root/f'{k}.txt',k) for t in pair]
            for label,m in zip(['stock','new'],(a,b)):
                r.update({label+'_'+key:v for key,v in m.items()})
            if min(a['first_dead'],b['first_dead']) == 0:
                assert max(a['last_live'],b['last_live']) == -1
                r['relative']='unsolvable'
            elif a['first_dead'] <= b['last_live']:
                r['relative']='longer'
            elif b['first_dead'] <= a['last_live']:
                r['relative']='shorter'
            elif a==b or (a['last_live']==b['last_live'] and
                     a['first_dead']==b['first_dead']==a['last_live']+1):
                r['relative']='equal' if a['first_dead']==a['last_live']+1 else 'unknown'
            else:
                r['relative']='unknown'
        results.append(r)
    print(Counter(r['relative'] for r in results),flush=True)
    write(out/'paired.csv',results)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('study', choices=CASES)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--check',action='store_true')
    cfg=parser.parse_args()
    analyze(cfg.study, cfg.jobs, BASE/('both-lost-'+cfg.study), cfg.check)
