"""Offline only. Turn frame-local indices into public click identities after play."""
from pathlib import Path
import csv
from run import BASE, CASES, VARIANTS, rows, indexed, trace_diff


def geometry(f):
    pos=[tuple(map(int,s.split()[:3])) for s in f.read_text().splitlines()]
    covers=[]
    for x,y,z in pos:
        above={}
        for i,(a,b,c) in enumerate(pos):
            if z>=c or abs(x-a)>=8 or abs(y-b)>=8:
                continue
            mask=0
            for v in range(max(0,b-y),min(8,b-y+8)):
                for u in range(max(0,a-x),min(8,a-x+8)):
                    mask |= 1<<(8*v+u)
            above[i]=mask
        covers.append(above)
    return covers


def reconstruct(board,trace,game):
    gone=set()
    ids=[]
    h=0
    for r in rows(trace):
        if not r['action'].strip():
            continue
        assert int(r['after'])==len(ids)
        visible=[]
        for i,above in enumerate(board):
            if i in gone:
                continue
            mask=0
            for j,bits in above.items():
                if j not in gone:
                    mask|=bits
            if mask.bit_count()<=38:
                visible.append(i)
        assert len(visible)==len(r['tiles'].split())
        for k in map(int,r['action'].split()):
            i=visible[k]
            if not board[i].keys()<=gone:
                break
            assert i not in gone
            gone.add(i)
            ids.append(i)
            h=(h*0x9E3779B97F4A7C15+i+1)&((1<<64)-1)
    assert h==int(game['path']) and len(ids)==int(game['steps'])
    return ids


def compare(folder,source):
    result=[]
    for i in CASES:
        board=geometry(source/f'{i}.txt')
        for variant in VARIANTS:
            f=folder/variant
            game=indexed(f/'games.csv')[i]
            clicks=reconstruct(board,f/f'{i}.csv',game)
            if variant=='base':
                base=clicks
            step=next((k+1 for k,(a,b) in enumerate(zip(base,clicks)) if a!=b),None)
            if not step and len(base)!=len(clicks):
                step=min(len(base),len(clicks))+1
            diff=trace_diff(folder/'base'/f'{i}.csv',f/f'{i}.csv')
            result.append(dict(case=i,variant=variant,steps=len(clicks),win=game['win'],
                           first_click=step or 'equal',path=game['path'],**diff))
    with (folder/'divergence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__=='__main__':
    compare(BASE/'p0',BASE/'hold')
