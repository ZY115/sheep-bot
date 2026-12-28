"""Post hoc diagnosis only. Replay both arms and locate their first differing action."""
from concurrent.futures import ProcessPoolExecutor
import csv
from unittest.mock import patch

import paired
from plan48 import inventory


def replay(args):
    row,suffix,baseline,candidate=args
    boards=[]
    reasons={}
    class Traced(paired.Board):
        def __init__(self,*args):
            super().__init__(*args)
            boards.append(self)
    def trace(fn):
        def mark(s,*args):
            a,why=fn(s,*args)
            b=boards[-1]
            reasons[len(b.path)]=(why or 'solver',len(s.bar),b.steps)
            return a,why
        return mark
    case=int(row['case'])
    deck=paired.BASE/'fresh'/(row['case']+'.txt')
    with patch.object(paired,'Board',Traced),patch.object(inventory,'arrange',trace(inventory.arrange)), \
            patch.object(inventory,'recommend',trace(inventory.recommend)):
        for arm,expected in (('base',baseline),('plan',candidate)):
            r=paired.run_one((case,row['group'],deck,row['sha256'],arm,suffix=='R'))
            assert r['path']==expected['path'] and str(r['win'])==expected['win']
    x,y=[b.path for b in boards]
    at=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
    last=max(i for i in reasons if i<=at)
    why,slots,steps=reasons[last]
    def code(path):
        if len(path)<=at:
            return 'end'
        return {'洗牌':'S','撤回':'U','移出':'M','复活':'R'}.get(path[at],'pick')
    return dict(set=suffix,case=case,delta=int(candidate['win'])-int(baseline['win']),
                steps=steps,slots=slots,why=why,offset=at-last,before=code(x),after=code(y))


def main():
    assert __debug__ and paired.sys.platform=='win32' and paired.sha(paired.EXE)==paired.MODEL
    def read(file):
        return list(csv.DictReader((paired.BASE/file).read_text().splitlines()))
    inputs=read('fresh/manifest.csv')
    jobs=[]
    for suffix in ('A','R'):
        for m,b,p in zip(inputs,read('base'+suffix+'/games.csv'),read('plan'+suffix+'/games.csv'),strict=True):
            assert m['case']==b['case']==p['case']
            if b['win']!=p['win']:
                jobs.append((m,suffix,b,p))
    with ProcessPoolExecutor(16,initializer=paired.initialize) as pool:
        out=list(pool.map(replay,jobs))
    with (paired.BASE/'swings.csv').open('x',newline='') as dest:
        w=csv.DictWriter(dest,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('verified replays',len(out)*2)


if __name__=='__main__':
    main()
