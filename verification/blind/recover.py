"""从同一局的两个对局日志还原棋盘。只读已确认的点击，移出后取回的牌不重复计。"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def extract(first, second):
    cards, aside, tray = [], [], []
    session, hashes = None, []
    for folder in (first, second):
        raw = (folder / '对局.jsonl').read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        rows = [json.loads(line) for line in raw.splitlines()]
        if not session:
            session = rows[0]['run_id']
        assert rows[0]['run_id'] == session
        grid = None
        for r in rows:
            if r['event'] == 'plan':
                grid = r['grid']
            if r['event'] == 'rescue' and r['action'] == 'applied':
                assert r['item'] == '移出' and not aside and len(tray) == 6
                aside, tray = tray[:3], tray[3:]
                assert r['bar'] == tray and sorted(aside) == sorted(r['loose'])
            if r['event'] != 'accepted':
                continue
            f = r['face']
            k = f['kind']
            if r['loose']:
                aside.remove(k)
            else:
                x, y = (round((f[d] - grid[d + '0']) / grid['unit']) for d in 'xy')
                cards.append([r['step'], x, y, k])
            if k in tray:
                tray.insert(tray.index(k), k)
            else:
                tray.append(k)
            if tray.count(k) == 3:
                tray = [u for u in tray if u != k]
            assert len(tray) <= 6 and tray == r['bar'], (r['step'], tray, r['bar'])
        end = rows[-1]
        assert end['event'] == 'end' and not end['conflicts'] and not end['log_errors']
    assert end['result'] == 'won' and not aside and not tray and end['used'] == ['移出']
    assert end['layout']['complete'] and len(cards) + 3 == end['step']
    spots = end['layout']['spots']
    assert Counter((x,y,k) for _,x,y,k in cards) == Counter((q['x'],q['y'],q['kind']) for q in spots if q['gone'])
    left = list(spots)
    for i, (step,x,y,k) in enumerate(cards):
        q = min((p for p in left if p['x']==x and p['y']==y), key=lambda p:p['level'])
        assert q['kind']==k, (step,q,k)
        assert all(p['level'] > q['level'] for p in left if p is not q and abs(p['x']-x)<8 and abs(p['y']-y)<8), (step,q)
        cards[i].append(q['level'])
        left.remove(q)
    assert not left
    return dict(sha256=hashes, cards=cards)


if __name__ == '__main__':
    print(json.dumps(extract(*map(Path, sys.argv[1:]))))

