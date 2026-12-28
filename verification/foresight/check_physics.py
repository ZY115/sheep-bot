"""Cross-check the fast training simulator against the independent Python judge."""
import argparse
from collections import Counter
import random
from foundation import WORK,rows,board,public,subprocess
from match import apply_item
from control import M,U,S,R

CODES={M:-101,U:-102,S:-103,R:1000}
BIT={M:1,U:2,S:4,R:8}


def check(label,count):
    path=WORK/(label+'.exe')
    checks=Counter()
    with subprocess.Popen([path,'replay'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        def send(*values):
            print(*values,file=proc.stdin,flush=True)
        for trial,row in enumerate(rows(WORK/'pilot')[:count]):
            rng=random.Random(trial+90116)
            b=board(row,'pilot')
            mask=15
            send(b.n,mask,trial,0,*(x for t in b.cards for x in t))
            while b.remaining():
                b.check()
                s,ids=b.observe()
                state=public(s,mask)
                inp=list(map(int,proc.stdout.readline().split()))
                expected=[len(state),*state,*(u[2] for u in s.past)]
                if inp!=expected:
                    j=next((i for i,(x,y) in enumerate(zip(inp,expected)) if x!=y),min(len(inp),len(expected)))
                    raise ValueError((trial,b.steps,j,inp[j:j+8],expected[j:j+8],s.bar,b.used))
                checks['observations']+=1
                p=list(range(len(ids)))+[-1-k for k,n in enumerate(s.out) if n]
                p=[i for i in p if i<0 or i!=s.held]
                k=lambda i:s.tiles[i].kind if i>=0 else -1-i
                legal=[i for i in p if len(s.bar)<6 or s.bar.count(k(i))==2]
                choices=[x for x in (M,U,S) if mask&BIT[x] and (x!=U or s.last>=0) and (x!=M or len(s.bar)>=3)]
                if choices and (not legal or len(s.bar)>2 and rng.random()<.09):
                    x=rng.choice(choices)
                    if x==S:
                        perm=list(range(b.live.bit_count()))
                        random.Random(b.salt).shuffle(perm)
                        send(CODES[x],*perm)
                    else:
                        if x==M and len(s.bar)<6:checks['earlyM']+=1
                        send(CODES[x])
                    mask-=BIT[x]
                    apply_item(b,x);checks[x]+=1
                    continue
                if not legal:
                    main=[i for i in p if i>=0 and s.tiles[i].x<1000]
                    if mask&8 and len(s.bar)==6 and main:
                        i=rng.choice(main)
                        send(1000+i);b.take(b.resolve(i,ids),seventh=True)
                        mask-=8;apply_item(b,R);checks[R]+=1
                        continue
                    send(-999);break
                rng.shuffle(legal)
                i=max(legal,key=lambda j:(s.bar.count(k(j)),sum(k(j)==k(v) for v in p),j>=0 and s.tiles[j].pile>0))
                if i<0:checks['loose']+=1
                if i>=0 and s.tiles[i].x>=1000:checks['cover']+=1
                send(i);b.take(b.resolve(i,ids))
            assert proc.stdout.readline().split()==['end',str(b.remaining()),str(b.steps),str(mask)]
        proc.stdin.close()
        assert proc.wait()==0
    print('Python vs native, identical states',dict(checks))
    if count>=60:assert all(checks[k] for k in [M,U,S,R,'earlyM','loose','cover'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--count',type=int,default=100)
    a=p.parse_args()
    check(a.label,a.count)
