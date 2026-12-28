"""Post hoc paired replay of a deterministic last-item guard, no parameter search."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import json
from unittest.mock import patch

import paired
from plan48 import inventory, terminal
from report import rows


def check(args):
    m,baseline=args
    used=[]
    refused=[]
    class Judge(paired.Board):
        def item(self,name):
            super().item(name)
            used.append(name)
    ordinary=inventory.recommend
    def advise(s,a,available):
        item=terminal.pointless(s,used,available,allow_revive=False)
        if item:
            refused.append(item)
            return replace(a,undo=-1,move_out=-1,shuffle=-1),'terminal'
        return ordinary(s,a,available)
    case=int(m['case'])
    deck=paired.BASE/'fresh'/(m['case']+'.txt')
    with patch.object(paired,'Board',Judge),patch.object(inventory,'recommend',advise):
        r=paired.run_one((case,m['group'],deck,m['sha256'],'plan',False))
    assert str(r['win'])==baseline['win'] and str(r['left'])==baseline['left']
    if not refused:
        assert r['path']==baseline['path']
        return None
    code={'撤回':'U','洗牌':'S'}[refused[0]]
    assert len(refused)==1 and not r['win']
    assert baseline['order']==r['order']+code and code in baseline['dry']
    return dict(case=case,saved=code,remaining=r['left'],steps=r['steps'],path=r['path'])


if __name__=='__main__':
    assert paired.sys.platform=='win32' and __debug__ and paired.sha(paired.EXE)==paired.MODEL
    jobs=list(zip(rows('manifest'),rows('planA'),strict=True))
    assert len(jobs)==1600
    hashes={k:paired.sha(paired.ROOT/k) for k in ('plan48/terminal.py','verification/items/guard.py')}
    with ProcessPoolExecutor(16,initializer=paired.initialize) as pool:
        saved=[r for r in pool.map(check,jobs) if r]
    assert all(paired.sha(paired.ROOT/k)==v for k,v in hashes.items())
    print('compared',len(jobs),'saved',len(saved),hashes)
    dest=paired.BASE/'terminal'
    dest.mkdir()
    with (dest/'guard.csv').open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=['case','saved','remaining','steps','path'])
        w.writeheader()
        w.writerows(saved)
    details=dict(parent='planA.json',extra_sources=hashes,count=len(jobs),jobs=16,
                 base_commit=paired.subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (dest/'guard.json').write_text(json.dumps(details,indent=2)+'\n')
