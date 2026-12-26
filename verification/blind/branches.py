"""在给定可见前缀下，按真实局面的遮挡逐一验证首张牌的后果。"""
from pathlib import Path
import argparse
import json
from witness import replay, search


def branches(data, start=156):
    cards = data['cards']
    for j, x, y, kind, level in cards[start:]:
        if any(z < level and abs(x-u)<8 and abs(y-v)<8 for _,u,v,_,z in cards[start:]):
            continue
        try:
            n, order = search(cards,start,force=(j,))
        except TimeoutError:
            yield j,x,y,kind,'unknown',None
            continue
        if order:
            assert order[start] == j and replay(cards,order)[0] <= 6
        yield j,x,y,kind,('path' if order else 'exhausted'),n


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',nargs='?',type=Path,default=Path(__file__).with_name('round234.json'))
    args=p.parse_args()
    rows=list(branches(json.loads(args.file.read_text())))
    print('card x y kind status states')
    for row in rows:
        print(*row)
    print('可行',sum(r[4]=='path' for r in rows),'/',len(rows))
