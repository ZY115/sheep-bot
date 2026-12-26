"""给定前 156 步相同的公开局面，逐张重放。只向求解器传可见部分，图案露出阈值按面积算。
原局的第 157 步之后没有替代走法的真机截图，投影不能替代实机成绩。
"""
from pathlib import Path
import argparse
import json
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import solver
from solver import Situation, Tile, push


def load_start(version):
    data = json.loads((HERE / 'positions/new156.json').read_text())[version]
    data['tiles'] = [Tile(**x) for x in data['tiles']]
    return Situation(**data)


class Replay:
    def __init__(self, start, threshold=.4):
        # 真值从不进入 Situation。牌序仅供模拟屏幕和验收，公开牌按画面坐标排序。
        self.threshold = threshold
        self.left = json.loads((HERE / 'round234.json').read_text())['cards'][len(start.past):]
        self.bar, self.past = list(start.bar), list(start.past)
        self.cleared, self.mind = list(start.cleared), list(start.mind)
        self.last = start.last

    def observe(self):
        known, fog = [], set()
        for _, x, y, k, z in self.left:
            mask = 0
            for _, a, b, _, h in self.left:
                if h >= z or abs(x-a) >= 8 or abs(y-b) >= 8:
                    continue
                cover = ((1 << min(8, a-x+8)) - 1) & ~((1 << max(0, a-x)) - 1)
                for i in range(max(0, b-y), min(8, b-y+8)):
                    mask |= cover << (8*i)
            if 64-mask.bit_count() < 64*self.threshold:
                for dx in (0,4):
                    for dy in (0,4):
                        if not mask & (0x0f0f0f0f << (dx+8*dy)):
                            fog.add((x+dx,y+dy))
                continue
            known.append((x,y,k,z,bool(mask)))
        tiles = []
        dim_depth = {}
        for x, y, _, z, blocked in sorted(known, key=lambda item: item[3]):
            if blocked:
                dim_depth[(x,y,z)] = 1 + max((h for (u,v,d),h in dim_depth.items()
                    if d<z and abs(x-u)<8 and abs(y-v)<8), default=-1)
        # 不输出真值层号，只比较已知牌间的遮挡。条状堆按能看到的轮廓数边。
        for x,y,k,z,blocked in sorted(known, key=lambda t:(t[4], t[1], t[0])):
            if not blocked:
                pile = 0
                for dx,dy in ((0,-1),(0,1),(-1,0),(1,0)):
                    n=1
                    while any((u,v)==(x+n*dx,y+n*dy) and d>z for _,u,v,_,d in self.left):
                        n+=1
                    pile=max(pile,n-1)
                tiles.append(Tile(x,y,1000,k,pile))
            else:
                tiles.append(Tile(x,y,900-dim_depth[x,y,z],k,0,False))
        return Situation(tiles,list(self.bar),len(self.cleared),list(self.cleared),[0]*len(self.cleared),
                         hidden=-1,past=list(self.past),last=self.last,last_kind=self.past[-1][-1] if self.last>=0 else -1,
                         mind=list(self.mind),fog=sorted(fog))

    def take(self, t):
        assert t.lit
        card = min((c for c in self.left if c[1:3]==[t.x,t.y]), key=lambda c:c[-1])
        _, x,y,k,z = card
        assert t.kind == k
        assert all(d>=z or abs(x-a)>=8 or abs(y-b)>=8 for _,a,b,_,d in self.left)
        self.left.remove(card)
        prev = len(self.bar)
        self.bar = push(self.bar, k)
        assert len(self.bar) <= 6
        # 过去牌的相对深度可以从点击先后和重叠关系推出。
        above = [d for a,b,d,_ in self.past if abs(x-a)<8 and abs(y-b)<8]
        self.past.append([x,y,min(above,default=3000)-1,k])
        self.last = len(self.past)-1
        if prev>len(self.bar):
            self.cleared[k]+=3
            self.last = -1
        return card[0]


def run(session, n, seed, version='corrected', trace=False, threshold=.4, cap=234, most=1):
    v=load_start(version)
    game=Replay(v,threshold)
    moves=[]
    while game.left and len(v.past)<cap:
        a=solver.decide(v,seconds=0,rollouts=n,threads=1,most=most,seed=len(v.past)+seed,session=session)
        if not a.line:
            assert len(v.bar)==6
            break
        o=a.options[0]
        t=v.tiles[a.line[0]]
        if trace:
            print(len(v.past),v.bar,(t.x,t.y,t.kind),f'{o.win:.3f} {o.value:.3f}',[(i,v.tiles[i].kind,z.pile) for i,z in enumerate(v.tiles) if z.lit and z.pile>0],flush=True)
        game.mind=list(a.mind)
        plan=v.tiles
        before=len(moves)
        for index in a.line:
            assert index>=0
            wanted=plan[index]
            real=next((q for q in v.tiles if q.lit and (q.x,q.y,q.kind)==(wanted.x,wanted.y,wanted.kind)),None)
            if real is None or len(v.past)>=cap:break
            moves.append(game.take(real))
            v=game.observe()
        assert len(moves)>before
    return dict(rollouts=n,seed=seed,start=version,threshold=threshold,most=most,step=len(game.past),won=not game.left and not game.bar,order=moves)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollouts',type=int,default=240)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--start',choices=['corrected','situation'],default='corrected')
    p.add_argument('--threshold',type=float,default=.4)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--cap',type=int,default=234)
    p.add_argument('--most',type=int,default=1)
    opt=p.parse_args()
    with solver.Session() as session:
        for i in range(opt.repeat):
            print(json.dumps(run(session,opt.rollouts,opt.seed+i*104729,opt.start,opt.trace,opt.threshold,opt.cap,opt.most)),flush=True)

