"""从头遮牌重放。仅用两份已经打完、没有发生洗牌和撤回的实机完整布局。"""
from pathlib import Path
import argparse
import json

HERE=Path(__file__).resolve().parent


def extract(folder):
    last=json.loads((folder/'对局.jsonl').read_text().splitlines()[-1])
    assert last['won'] and last['layout']['complete'] and not last['conflicts']
    assert not last['used'] or last['used']==['移出']
    cards=[(r['x'],r['y'],-r['level'],r['kind']) for r in last['layout']['spots'] if r['gone']]
    assert len(cards)==last['step']-3*len(last['used'])
    assert all(k>=0 for x,y,z,k in cards)
    return cards


def make(out, case1, case2, repeats=12):
    out.mkdir(parents=True,exist_ok=False)
    boards=[extract(case1), extract(case2)]
    assert sorted(map(len,boards))==[234,246]
    for i in range(2*repeats):
        # 用坐标确定展开顺序。避免把实战出牌先后顺序带入候选排序。
        cards=sorted(boards[i%2],key=lambda c:(c[1],c[0],-c[2]))
        text=''.join(f'{x} {y} {z} {t}\n' for x,y,z,t in cards)
        (out/f'{i}.txt').write_text(text)
    (out/'ids').write_text(''.join(f'{i}\n' for i in range(2*repeats)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    args=p.parse_args()
    make(args.out,args.first,args.second)

