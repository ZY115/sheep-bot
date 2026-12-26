"""比较原始截图的两版暗牌识别。只读本机归档，输出仅含网格数字和识别结果。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def make(folder, Eye, Grid, Face):
    rows = list(map(json.loads, (folder/'对局.jsonl').read_text(encoding='utf8').splitlines()))
    s = next(r for r in rows if r['event']=='calibration')
    e = Eye()
    for k in ('size','cut','rail'):
        setattr(e, k, tuple(s[k]))
    e.bar = Face(**s['bar'])
    e.grid = Grid(**s['grid'])
    with np.load(folder/'图案模板.npz', allow_pickle=False) as a:
        for k,key in [('kinds','rgb'),('count','count'),('whole','whole')]:
            setattr(e.album, k, list(a[key]))
    return e, rows


def truth(tag,rows):
    if tag in ('124450','125411'):
        d=json.loads((HERE/'round234.json').read_text())
        return [c[:4] for c in d['cards']]
    cards=[]
    for r in rows:
        if r['event']=='plan':
            g=r['grid']
        if r['event']=='accepted':
            f=r['face']
            cards.append([r['step'],*[round((f[k]-g[k+'0'])/g['unit']) for k in 'xy'],f['kind']])
    assert rows[-1]['result']=='won' and len(cards)==rows[-1]['step'] and not rows[-1]['used']
    return cards


def scan(folder, tag, wr, frames):
    from vision import Eye, Grid, Face
    eye, rows = make(folder, Eye, Grid, Face)
    cards=truth(tag,rows)
    seen=set()
    for r in rows:
        if r['event']!='plan' or r['step'] in seen:
            continue
        step=r['step']
        seen.add(step)
        f=folder/f'{step:03d}.jpg'
        if not f.exists():
            f=next(folder.glob(f'{step:03d}-*.jpg'),None)
        if f is None:
            continue
        img=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
        eye.grid=Grid(**r['grid'])
        frame=eye.look(img,learn=False)
        real=sorted((*eye.cell(t),t.kind) for t in frame.faces)
        expected=sorted((t['x'],t['y'],t['kind']) for t in r['situation']['tiles'] if t['lit'] and t['x']<1000)
        if real!=expected:
            continue
        dims,_=eye.below(img,frame)
        frames.writerow([tag, step])
        ahead={(x,y):(idx,k) for idx,x,y,k in reversed(cards) if idx>step}
        for d in dims:
            idx,k=ahead.get((d.col,d.row),(-1,-1))
            wr.writerow([tag,step,d.col,d.row,d.kind,d.depth,idx,k,int(d.kind>=0 and d.kind==k)])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path, help='新建 CSV，另写一份包含零暗牌帧的清单')
    cli.add_argument('--runs',type=Path,default=ROOT/'out/runs')
    cli.add_argument('--previous', action='store_true')
    args=cli.parse_args()
    if args.previous:
        before=ROOT/'verification/pre-prediction'
        if not (before/'vision.py').exists():
            cli.error('缺少旧版 vision.py')
        sys.path.insert(0,str(before))
    cv2.setNumThreads(1)
    with args.out.open('x',newline='') as f,args.out.with_suffix('.frames.csv').open('x',newline='') as g:
        w=csv.writer(f)
        w.writerow('tag step x y kind depth index truth correct'.split())
        frames=csv.writer(g)
        frames.writerow(['tag','step'])
        for tag in ('024640','124450','125411'):
            scan(args.runs/('20261226-'+tag),tag,w,frames)
