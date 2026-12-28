"""Audit the training-only privileged information boundary and CUDA labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from coach import Coach
from ppo import Simulator,Player,Arena
from paired_returns import lift
from check_space import digest


def parents(game):
    cells=game[2:].reshape(-1,19)
    result=[]
    for row in cells[:game[0]]:
        stack=list(row[5:5+row[3]])
        seen=set()
        while stack:
            j=int(stack.pop())
            if j in seen:continue
            seen.add(j)
            p=cells[j]
            stack.extend(p[5:5+p[3]])
        result.append(seen)
    assert all(i not in s for i,s in enumerate(result))
    return result


def labels(game,prior,state):
    n=game[0]
    types=game[2:].reshape(-1,19)[:n,0]
    bar=state[8:28]%3
    removed=set(np.flatnonzero(state[32:320]))
    count={j:len(row-removed) for j,row in enumerate(prior) if j not in removed}
    assert len(count)==state[1]
    suits=[[] for _ in range(20)]
    out=np.zeros((20,16),dtype=np.float32)
    for j,d in count.items():suits[types[j]].append(d)
    for k,s in enumerate(suits):
        s.sort()
        for z in s:
            b=sum(z>w for w in (0,1,2,3,5,8,13,21,34))
            out[k,b]+=.5 if b<=3 else .25
        out[k,10:13]=bar[k]==1,bar[k]==2,len(s)/16
        for j,v in enumerate(s[:3]):out[k,13+j]=min(64,v)/32
    code=np.zeros(64,dtype=np.int32)
    for a,i in enumerate(state[320:]):
        if i<0:continue
        assert count[i]==0
        t=types[i]
        idx=2-int(bar[t])
        dist=suits[t][idx] if idx<len(suits[t]) else 64
        behind=[j for j in count if i in prior[j]]
        flips=[types[j] for j in behind if count[j]==1]
        in_tray=[(bar[u]+int(u==t))%3 for u in flips]
        hit=[(suits[u].count(0)-int(u==t)+v)%3==2 for u,v in zip(flips,in_tray)]
        bits=[dist<=1,dist<=3,dist<=6,dist<=12,len(flips)>0,len(flips)>1,t in flips,
              any(count[j]<=4 and types[j]==t for j in behind),any(in_tray),2 in in_tray,any(hit),
              sum(count[j]<=3 for j in behind)>=2,sum(count[j]<=12 for j in behind)>=4,
              len(behind)>=8,len(behind)>=24,len(behind)>=48]
        code[a]=sum(1<<b for b,v in enumerate(bits) if v)
    return out,code


def rotate_hidden(deck,states):
    """Permute only still concealed suits. Preserve the per-deal inventory."""
    alt=deck.copy()
    for row,state in zip(alt,states):
        c=row[2:].reshape(-1,19)[:row[0]]
        alive=state[32:32+len(c)]==0
        x,y=c[:,2]&127,(c[:,2]>>7)&127
        covered=np.zeros(len(c),bool)
        for j in range(6):
            p=c[:,5+j]
            covered|=(j<c[:,3])&alive[p]&((abs(x-x[p])+abs(y-y[p]))<=1)
        change=alive&covered
        c[change,0]=np.roll(c[change,0],1)
    return alt


@torch.no_grad()
def check(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    p=torch.load(a.player,map_location='cuda',weights_only=True)
    flavor=dict(capacity='shield' in p,supply='supply' in p)
    assert sum(flavor.values())==1
    sim=Simulator(a.decks,a.games,limit=a.games,relaxed=True,sky=True,tactical=True,
                  **flavor,quadrants=a.quadrants)
    lift(sim,a.height)
    net=Player(side=True,tactical=True,**flavor,context='fuse.weight' in p).cuda().eval()
    net.load_state_dict(p,strict=True)
    coach=Coach(sim).cuda().eval()
    cases=torch.arange(a.games,device='cuda',dtype=torch.int32)
    arena=Arena(sim,net)
    pool=sim.pool.cpu().numpy()
    prior=[parents(g) for g in pool]
    mat=coach.matrix.cpu().numpy().astype('<u4')
    assert len(pool)==a.games
    for rows,matrix in zip(prior,mat):
        for row,m in zip(rows,matrix):
            value=int.from_bytes(m.tobytes(),'little')
            assert sum(1<<p for p in row)==value
    def step():
        sim.step(arena.prev,cases,arena.obs,arena.mask,arena.status)
        legal=arena.mask.bool()
        sim.restore(arena.obs,legal)
        logits,v=net(arena.obs,legal)
        return legal,logits,v

    states=actions=edits=changed=diffsum=difflabel=resets=0
    assert a.stride>0
    err=torch.zeros((),device='cuda')
    for t in range(a.steps):
        if t%a.stride==0:before=sim.states.clone()
        legal,logits,v=step()
        err+=(arena.status[:,3]!=0).sum()+(arena.status[:,2]>64).sum()
        if t%a.stride==0:
            obs=arena.obs.clone()
            status=arena.status.clone()
            _,s,y=coach.observe(v)
            state=sim.states.cpu().numpy()
            assert (state[:,0]==np.arange(a.games)).all()
            ours=s.float().cpu().numpy()
            hints=y.cpu().numpy()
            for b in range(a.games):
                features,truth=labels(pool[b],prior[b],state[b])
                np.testing.assert_array_equal(ours[b],features)
                np.testing.assert_array_equal(hints[b],truth)
            states+=a.games
            actions+=int(legal.sum())
            alt=rotate_hidden(pool,state)
            # On reset the new deal reuses the same physical deck as the
            # previous one. It may be hidden *now*, but it could have been
            # the last legal tap of that preceding game. Leave those rows
            # untouched instead of changing the transition under test.
            restart=status[:,0].cpu().numpy()!=0
            resets+=int(restart.sum())
            alt[restart]=pool[restart]
            edits+=int((alt!=pool).sum())
            changed+=int((alt!=pool).any(1).sum())
            sim.pool.copy_(torch.from_numpy(alt))
            sim.states.copy_(before)
            mask,scores,pub=step()
            if not torch.equal(obs,arena.obs) or not torch.equal(status,arena.status):
                bad=(obs!=arena.obs).any(2).any(1)|(status!=arena.status).any(1)
                raise AssertionError(dict(t=t,ids=cases[bad].tolist()[:12],before=status[bad].tolist()[:4],
                         after=arena.status[bad].tolist()[:4],rows=(obs!=arena.obs).nonzero()[:12].tolist(),
                         maximum=float((obs-arena.obs).abs().max())))
            assert torch.equal(legal,mask) and torch.equal(logits,scores) and torch.equal(v,pub)
            _,other,tip=coach.observe(pub)
            diffsum+=int((other!=s).any(2).any(1).sum())
            difflabel+=int((tip.cpu().numpy()!=hints).sum())
            sim.pool.copy_(torch.from_numpy(pool))
        arena.prev.copy_(logits.argmax(1))
    assert diffsum and difflabel and not err.item()
    result=dict(games=a.games,frames=states,actions=actions,quadrants=a.quadrants,
                nodes=sum(map(len,prior)),hidden_faces_changed=edits,modified_frames=changed,resets=resets,
                changed_summaries=diffsum,changed_action_targets=difflabel,
                public_mismatches=0,oracle_mismatches=0,player=digest(a.player),
                height=digest(a.height),decks=digest(a.decks),steps=a.steps,stride=a.stride)
    print(json.dumps(result),flush=True)
    if a.output:
        with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('player',type=Path)
    p.add_argument('--height',type=Path,default=Path('out/study/hs1/height-24.pt'))
    p.add_argument('--decks',type=Path,default=Path('out/study/scope-data.bin'))
    p.add_argument('--games',type=int,default=128)
    p.add_argument('--steps',type=int,default=256)
    p.add_argument('--stride',type=int,default=32)
    p.add_argument('--quadrants',type=int,default=0)
    p.add_argument('--output',type=Path)
    check(p.parse_args())
