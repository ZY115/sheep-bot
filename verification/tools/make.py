"""离线生成配对测试牌，求解器只会收到投影后的可见信息。"""
from pathlib import Path
from collections import Counter
import random,sys,subprocess,csv,hashlib,math
root=Path(__file__).resolve().parent.parent
def make_set(folder,src,start,n,groups,program=None):
    folder.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(src))
    from fakegame import daily_shape,deal
    order=[(i,g,start+len(groups)*j+i) for j in range(n) for i,g in enumerate(groups)]
    rng=random.Random(start+225)
    rng.shuffle(order)
    expr=[]
    for i,g,seed in order:
        if g!="split":
            types=(12+random.Random(seed+48262).randrange(6) if g.startswith('other') else 15)
            expr.append(f"{seed} {types} {g}\n")
    code=subprocess.check_output([program or root/'bin/levels'],input="".join(expr),text=True)
    levels={}
    for s in code.splitlines():
        seed,m,*lst=map(int,s.split())
        assert m*5==len(lst)
        levels[seed]=[tuple(lst[j:j+5]) for j in range(0,len(lst),5)]
    with (folder/"manifest.csv").open('w',newline='') as log:
        w=csv.writer(log); w.writerow(['case','group','seed','n','sha256'])
        for case,(_,g,seed) in enumerate(order):
            rng=random.Random(seed+31678903)
            if g=='split':
                board=deal(daily_shape(random.Random(seed)),seed=seed,neat=True)
            else:
                raw=levels[seed]
                if g in ('regular','mixed','random','othermixed','otherrandom'):
                    board=[t[:4] for t in raw]
                else:
                    T=15
                    n=len(raw)
                    grouped=[i%T for i in range(n//3)]
                    colors=list(range(T));rng.shuffle(colors)
                    if g=='zones':
                        # 两区各自随机。上层图案种数和发牌比例分别抽，不再固定在 6 种与半局。
                        top=rng.randint(5,8)
                        frac=rng.uniform(0.36,0.56)
                        boundary=round(n/3*frac)
                        up=[colors[j%top] for j in range(boundary) for z in range(3)]
                        low=[colors[top+j%(T-top)] for j in range(n//3-boundary) for z in range(3)]
                        rng.shuffle(up);rng.shuffle(low);bag=up+low
                        ids=sorted(range(n),key=lambda i:-raw[i][4]+rng.random())
                    elif g=='patch':
                        # 同图案三张在空间和层高的混合排序中成组，局部打乱。
                        ax,ay=rng.uniform(-1,1),rng.uniform(-1,1)
                        pos=lambda t: -t[4]+(ax*t[0]+ay*t[1])/6
                        ids=sorted(range(n),key=lambda i:pos(raw[i])+rng.random())
                        rng.shuffle(grouped)
                        sigma=rng.uniform(4,15)
                        bag=[t for _,t in sorted((3*j+z+sigma*rng.gauss(0,1),colors[c]) for j,c in enumerate(grouped) for z in range(3))]
                    elif g=='islands':
                        # 以多个局部中心的距离排序，组内沿非线性方向聚集。
                        sites=[(rng.uniform(4,52),rng.uniform(6,66)) for _ in range(rng.randint(2,4))]
                        def radial(i):
                            x,y,_,_,h=raw[i]
                            d=min(math.hypot(x-a,y-b) for a,b in sites)
                            return .75*h-.19*d+rng.random()
                        ids=sorted(range(n),key=radial)
                        rng.shuffle(grouped)
                        sigma=rng.uniform(3,12)
                        bag=[t for _,t in sorted((3*j+z+sigma*rng.gauss(0,1),colors[c]) for j,c in enumerate(grouped) for z in range(3))]
                    elif g=='drift':
                        # 三段不同的图案池，各有相交的图案，另有跨段交换。
                        ids=sorted(range(n),key=lambda i:-raw[i][4]+rng.random())
                        bag=[]
                        for phase in range(3):
                            k=(phase+1)*n//9-phase*n//9
                            span=rng.randint(7,10)
                            chunk=[colors[(j%span + phase*5)%T] for j in range(k) for _ in range(3)]
                            rng.shuffle(chunk);bag.extend(chunk)
                        for _ in range(rng.randint(3,13)):
                            a,b=rng.sample(range(n),2)
                            bag[a],bag[b]=bag[b],bag[a]
                    else: raise ValueError(g)
                    board=[(*raw[i][:3],t) for i,t in zip(ids,bag)]
            # 按与发牌内容独立的顺序登记，再由观察端按首次识别重编号，消除原始数组顺序中的提示。
            random.Random(seed+67030013).shuffle(board)
            assert len(board)%3==0 and all(v%3==0 for v in Counter(t[3] for t in board).values())
            body="".join("%d %d %d %d\n"%tuple(t) for t in board).encode()
            (folder/(str(case)+'.txt')).write_bytes(body)
            w.writerow([case,g,seed,len(board),hashlib.sha256(body).hexdigest()])
if __name__=='__main__':
    args=sys.argv
    make_set(Path(args[1]),Path(args[2]).resolve(),int(args[3]),int(args[4]),args[5:] or ['regular','mixed','random','split','zones','patch'])
