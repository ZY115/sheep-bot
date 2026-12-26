"""检查随附的对照、预测和逐步通关证据。只读本地数据，不运行手机程序。"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from witness import replay
from check import verify

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def results(path):
    data = read(path)
    m = {int(r['case']): r for r in data}
    assert len(m) == len(data)
    return m


def summarize(rows):
    n = len(rows)
    before = sum(row[0] for row in rows)
    after = sum(row[1] for row in rows)
    changes = [y-x for x,y in rows]
    add, lose = changes.count(1), changes.count(-1)
    swing = add+lose
    p = min(1., 2*sum(math.comb(swing,i) for i in range(min(add,lose)+1))/(1<<swing))
    delta = mean(changes)*100
    ci = 196 * stdev(changes) / math.sqrt(n) if n>1 else 0
    return dict(n=n, before=before, after=after, gained=add, lost=lose, pp=round(delta,3),
                ci=[round(delta-ci,3),round(delta+ci,3)], p=round(p,5))


def compare(before, after, manifest):
    assert before.keys() == after.keys() == manifest.keys()
    for data in [before, after]:
        for k, r in data.items():
            assert int(r['n']) == int(manifest[k]['n']) and r['win'] in ('0','1')
            assert not int(r['invalid'])
            assert 0 <= int(r['steps']) <= int(r['n'])
            assert int(r['win']) == (r['steps'] == r['n'])
    pairs = {k:(int(before[k]['win']),int(after[k]['win'])) for k in before}
    out = {'all':summarize(list(pairs.values()))}
    for label in sorted(set(r['group'] for r in manifest.values())):
        out[label] = summarize([v for k,v in pairs.items() if manifest[k]['group']==label])
    return out


def forecasts(folder):
    data = results(folder/'paired-reveal.csv')
    assert set(data)==set(range(1280))
    total = sum(int(r['reveals']) for r in data.values())
    for name, prefix in [('原抽样','previous_'),('新预测','')]:
        hits = sum(int(r[prefix+'correct']) for r in data.values())
        brier = sum(float(r[prefix+'brier']) for r in data.values()) / total
        loss = sum(float(r[prefix+'log']) for r in data.values()) / total
        assert 0 <= hits <= total and 0 <= brier <= 2 and 0 <= loss
        print(f'{name} {hits}/{total}，命中 {hits/total:.2%}，对数损失 {loss:.6f}，Brier {brier:.6f}')
    for key,field in [('lit','bright'),('pile','pile')]:
        tests=sum(int(r[field]) for r in data.values())
        assert 0 < tests <= total
        for name,prefix in [('原抽样','prev_'),('新预测','')]:
            hits=sum(int(r[prefix+key+'_hit']) for r in data.values())
            assert 0 <= hits <= tests
            print(f'{field} {name} {hits}/{tests}，命中 {hits/tests:.2%}')
    real = read(folder/'real.csv')
    for label, sel in [('全部',real),('亮牌',[r for r in real if r['bright']=='1']),
                       ('暗牌',[r for r in real if r['bright']=='0'])]:
        print('实机',label,len(sel),'次，原版与新版猜中',*[sum(int(x[key+'_hit']) for x in sel) for key in ('previous','new')])


def recognition(folder):
    valid={(r['tag'],int(r['step'])) for r in read(folder/'vision-frames.csv')}
    def get(name):
        found={}
        for r in read(folder/(name+'vision.csv')):
            tag=r['tag']
            step,x,y,k,i,t=[int(r[v]) for v in ('step','x','y','kind','index','truth')]
            assert (tag,step) in valid
            if k<0:
                continue
            key=tag,step,x,y,k
            assert k==t and r['correct']=='1' and i>step and key not in found
            found[key]=(('second' if tag in ('124450','125411') else 'first'),i)
        return found
    before,after=get('old'),get('new')
    assert before.items()<=after.items()
    extra=after.keys()-before.keys()
    print('同帧识别',len(valid),'帧',len(before),'→',len(after),'次，新增',len(extra),'次，涉及',len({after[k] for k in extra}),'张牌')


def real_pairs(folder):
    old=results(folder/'real-before.csv')
    new=results(folder/'real-after.csv')
    assert set(old)==set(new)==set(range(24))
    for n in (246,234):
        pairs=[i for i in old if int(old[i]['n'])==n]
        assert len(pairs)==12
        for i in pairs:
            assert all(int(src[i]['n'])==n and not int(src[i]['invalid']) and
                       int(src[i]['win'])==(int(src[i]['steps'])==n) for src in (old,new))
        print(n,'张，从开局遮牌复算',len(pairs),'次。两版分别通过',
              *[sum(int(src[i]['win']) for i in pairs) for src in (old,new)])


def validate_level(text, moves):
    """和 C++ 搜索相互独立。检查每张牌的物理重叠与所在层、点击合法性和余槽。"""
    cards=[tuple(map(int,row.split())) for row in text.splitlines() if row.strip()]
    assert sorted(moves)==list(range(len(cards)))
    tray=Counter()
    taken=set()
    for i in moves:
        x,y,z,t=cards[i]
        for j,(u,v,h,_) in enumerate(cards):
            if h>z and abs(u-x)<8 and abs(v-y)<8:
                assert j in taken, (i,j)
        taken.add(i)
        tray[t]=(tray[t]+1)%3
        assert sum(tray.values())<=6
    assert not any(tray.values())


def certificates(results_dir, levels, before, manifest):
    with gzip.open(results_dir/'paths.json.gz','rt',encoding='utf-8') as f:
        solved = {int(k):v for k,v in json.load(f).items()}
    assert set(solved)<=set(manifest)
    old={i for i,r in before.items() if int(r['win'])}
    print('全明牌找到',len(solved),'条路线，覆盖旧版未过的',len(set(solved)-old),'局。合并旧版实测通关，至少', len(old|set(solved)),'局可解。')
    if levels:
        for i,r in manifest.items():
            raw=(levels/f'{i}.txt').read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            if i in solved:
                validate_level(raw.decode(),solved[i])
        print('全部牌局摘要和逐步通关证据核验通过。')


def check_real(folder):
    source = json.loads((ROOT/'round234.json').read_text())
    assert verify(source)==(156,48,25286)
    peak,trays=replay(source['cards'],source['order'])
    assert peak==6
    index={q[0]:q for q in source['cards']}
    route=read(folder/'route234.csv')
    assert len(route)==len(source['cards'])
    for j,line in enumerate(route):
        card=int(line['card'])
        assert int(line['turn'])==j+1 and card==source['order'][j]
        assert [int(line[f]) for f in ['x','y','kind']]==index[card][1:4]
        assert list(map(int,line['tray'].split()))==trays[j]
    print('完整无道具路线',len(route),'步，峰值',peak)
    for file in ['final_most1','final_most12','cap1200','cap10000']:
        rows=list(map(json.loads,(folder/(file+'.log')).read_text().splitlines()))
        assert len({r['seed'] for r in rows})==len(rows)
        for r in rows:
            assert r['step']==156+len(r['order'])
            if r['won']:
                assert replay(source['cards'],list(range(1,157))+r['order'])[0]<=6
        print(file, sum(r['won'] for r in rows),'/',len(rows))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--levels',type=Path,help='重建后的 1280 副牌，可逐张复核所有找到的全明牌路线')
    cli.add_argument('--results',type=Path,default=RESULTS)
    cli.add_argument('--paired',action='store_true',help='同时核对完整的 1280 局配对表和两种隐藏牌预测')
    folder=(args:=cli.parse_args()).results
    check_real(folder)
    recognition(folder)
    real_pairs(folder)
    manifest=results(folder/'manifest.csv')
    before=results(folder/'current.hold.csv')
    certificates(folder,args.levels,before,manifest)
    if args.paired:
        forecasts(folder)
        report=compare(before,results(folder/'ordered.hold.csv'),manifest)
        for group, row in report.items():
            print(group, row)

