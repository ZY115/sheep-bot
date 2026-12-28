"""Branch once at a close call; follow exactly the same frozen policy thereafter.

Both labels use the same synthetic deal. The alternate is the runner-up under
the mixed policy, even if both individual scorers agree on their top choice.
Only the two public feature rows are available to the subsequent learner.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ppo import Arena,Simulator
from mirror import sha,read
from paired_returns import graph,lift
from partnership import Partnership

D='cuda'
T=286


def first_common(inverse,alternative):
    """For tests only. inverse maps tile -> one-based time, or +infinity."""
    latest=0
    for when,item in enumerate(alternative,1):
        latest=max(latest,inverse[item])
        if latest==when:return when
    return None


def verify_prefix():
    from itertools import permutations
    checked=0
    for n in range(1,9):
        for k in range(1,n+1):
            ref=list(range(k))
            inv=[j+1 if j<k else 1000 for j in range(n)]
            for order in permutations(range(n)):
                actual=next((j for j in range(1,k+1)if set(ref[:j])==set(order[:j])),None)
                assert first_common(inv,order)==actual
                checked+=1
    print(checked,'exact prefix comparisons',flush=True)


class Alternatives:
    def __init__(self,a):
        self.a=a
        self.sim=sim=Simulator(a.decks,a.batch,limit=a.start+a.count,relaxed=True,sky=True,
                               tactical=True,capacity=True)
        if len(sim.pool)<a.start+a.count:raise ValueError('Need more training decks')
        lift(sim,a.height)
        self.net=Partnership(read(a.primary,True),read(a.partner,False),'both',0.).cuda().eval()
        self.net.requires_grad_(False)
        self.env=Arena(sim,self.net)
        b=a.batch
        self.ids=torch.arange(b,device=D)
        self.reset=self.ids.int()
        self.templates=torch.empty((T,b,384),device=D,dtype=torch.int32)
        self.inputs=torch.empty((T,b,2,224),device=D,dtype=torch.float16)
        self.choices=torch.empty((T,b,2),device=D,dtype=torch.int32)
        self.gaps=torch.empty((T,b),device=D)
        self.length=torch.zeros_like(self.reset)
        self.error=torch.zeros((),device=D,dtype=torch.long)
        sim.states[:,0]=-1
        self.forward,self.rows=graph(self.visit)

    def logits(self):
        sim,e=self.sim,self.env
        sim.step(e.prev,self.reset,e.obs,e.mask,e.status)
        legal=e.mask.bool()
        sim.restore(e.obs,legal)
        self.error.add_(e.status[:,3].long().sum()+(e.status[:,2]>64).sum())
        return self.net(e.obs,legal)[0]

    def visit(self):
        z=self.logits()
        first=z.argmax(1,keepdim=True)
        other=z.scatter(1,first,-1.e9).argmax(1,keepdim=True)
        pair=torch.cat((first,other),1)
        score=z.gather(1,pair)
        gap=score[:,0]-score[:,1]
        gap=gap.masked_fill(self.env.status[:,2]<2,1.e8)
        self.env.prev.copy_(first[:,0])
        features=self.env.obs.gather(1,pair[:,:,None].expand(-1,-1,224)).half()
        return features,self.sim.states[:,320:].gather(1,pair),gap

    def record(self,start):
        self.reset.copy_(self.ids+start)
        self.error.zero_()
        self.sim.states[:,0]=-1
        self.env.prev.zero_()
        self.length.fill_(-1)
        for step in range(T):
            self.forward.replay()
            end=self.env.status[:,0]!=0
            self.length.masked_fill_((self.length<0)&end,step)
            x,p,gap=self.rows
            self.inputs[step].copy_(x)
            self.choices[step].copy_(p)
            self.gaps[step].copy_(gap)
            self.templates[step].copy_(self.sim.states)
            # The next simulator call will apply the alternative tap.
            self.templates[step,:,320].copy_(p[:,1])
        self.sizes=self.sim.pool[self.reset.long(),0]
        if int(self.error) or (self.length<=0).any() or (self.length>self.sizes).any():
            raise RuntimeError('invalid reference path')
        b=self.a.batch
        times=torch.arange(1,T+1,device=D,dtype=torch.int32)[:,None].expand(-1,b)
        live=times<=self.length
        self.inverse=torch.full((b,288),1000,device=D,dtype=torch.int32)
        self.inverse.scatter_reduce_(1,self.choices[:,:,0].T.long(),times.masked_fill(~live,1000).T,
                                     reduce='amin',include_self=True)
        assert torch.equal((self.inverse<1000).sum(1),self.length.long())
        assert (self.gaps[live]>=0).all()
        eligible=live&(self.gaps<=self.a.margin)
        jobs=eligible.flatten().nonzero().flatten()
        if not len(jobs):raise RuntimeError('no close choices')
        pair=self.choices.flatten(0,1)[jobs]
        assert (pair[:,0]!=pair[:,1]).all() and (pair>=0).all()
        return jobs

    def follow(self,jobs,rejoin=True,primary=False):
        """Persistent lanes take their next job immediately upon completion.
        Job ids, index of rejoining and teacher timestamps are confined to
        the evaluator and never appended to observations.
        """
        sim,e,b=self.sim,self.env,self.a.batch
        n=len(jobs)
        template=self.templates.flatten(0,1)
        choice=self.choices.flatten(0,1)
        row=jobs%b
        after=(jobs//b).int()
        entry=choice[jobs,int(not primary)]
        opening=self.inverse[row,entry.long()]
        length=self.length[row]
        result=torch.full((n+b,2),-1,device=D,dtype=torch.int32)
        dummy=n+self.ids
        task=self.ids.clone()
        next_id=torch.full((),b,device=D,dtype=torch.long)
        when=torch.zeros_like(self.reset)
        high=torch.zeros_like(self.reset)

        def initialize():
            next_id.fill_(b)
            task.copy_(self.ids)
            q=task.clamp_max(n-1)
            sim.states.copy_(template[jobs[q]])
            sim.states[:,320].copy_(entry[q])
            e.prev.zero_()
            when.copy_(after[q])
            high.copy_(opening[q])
            result.fill_(-1)
            self.error.zero_()

        def step():
            z=self.logits()
            end=e.status[:,0]!=0
            when.add_(1)
            valid=task<n
            q=task.clamp_max(n-1)
            same=(high==when)&~end if rejoin else torch.zeros_like(end)
            done=valid&(end|same)
            # Each live input and each inactive scratch cell has one writer.
            dest=torch.where(done,task,dummy)
            result[dest,0]=torch.where(same,length[q],when)
            result[dest,1]=torch.where(same,when,0)
            self.error.add_((valid&((when>self.sizes[row[q]])|
                           (same&(when>=length[q]))|
                           (end&(e.status[:,1].int()!=self.sizes[row[q]]-when)))).sum())
            chosen=z.argmax(1)
            physical=sim.states[:,320:].gather(1,chosen[:,None]).squeeze(1)
            latest=torch.maximum(high,self.inverse[row[q],physical.long()])
            # Queue assignment is deterministic and independent of outcomes
            # within the public scorer. Only finished lanes get new jobs.
            taken=done.long().cumsum(0)
            fresh=next_id+taken-1
            next_id.add_(taken[-1])
            task.copy_(torch.where(done,fresh,task))
            new=task.clamp_max(n-1)
            high.copy_(torch.where(done,opening[new],latest))
            when.copy_(torch.where(done,after[new],when))
            e.prev.copy_(torch.where(done,0,chosen).int())
            sim.states.copy_(torch.where(done[:,None],template[jobs[new]],sim.states))
            sim.states[:,320].copy_(torch.where(done,entry[new],sim.states[:,320]))

        initialize()
        advance,_=graph(step)
        initialize()
        for k in range(0,((n+b-1)//b+2)*T,128):
            for _ in range(128):advance.replay()
            if int(next_id)>=n+b:break
        if int(next_id)!=n+b or self.error.item():
            raise RuntimeError(('continuation failed',int(next_id),n+b,int(self.error)))
        out=result[:n]
        assert (out[:,0]>after).all() and (out[:,0]<=self.sizes[row]).all()
        assert (out[:,1]>=0).all()
        return out.clone()

    @torch.no_grad()
    def evaluate(self,start,path):
        jobs=self.record(start)
        values=self.follow(jobs)
        index=jobs%self.a.batch
        steps=self.length[index]
        size=self.sizes[index]
        alt=values[:,0]
        alt_wins=alt==size
        old_wins=steps==size
        joined=values[:,1]>0
        assert torch.equal(steps[joined],alt[joined])
        # Audit against two independently simulated branches on the same
        # prefixes. Neither the audit nor teacher timestamps inform choices.
        checked=min(self.a.audit,len(jobs)) if start==self.a.start else 0
        if checked:
            rng=torch.Generator(device=D).manual_seed(self.a.seed)
            sel=torch.randperm(len(jobs),generator=rng,device=D)[:checked]
            for primary,target in [(True,steps),(False,alt)]:
                whole=self.follow(jobs[sel],False,primary)
                if not torch.equal(whole[:,0],target[sel]):
                    raise RuntimeError(('audit mismatch',primary,int((whole[:,0]!=target[sel]).sum())))
        # Public matrix file and simulation targets are intentionally separate.
        x=self.inputs.flatten(0,1)[jobs]
        assert torch.isfinite(x).all()
        pos=jobs//self.a.batch
        gap=self.gaps.flatten()[jobs]
        labels=torch.stack([index+start,pos,size,steps,alt,values[:,1]],1)
        name=f'{start:06d}'
        with (path/(name+'.x')).open('xb')as f:x.cpu().numpy().tofile(f)
        with (path/(name+'.npz')).open('xb')as f:
            np.savez(f,labels=labels.cpu().numpy().astype(np.int32),margin=gap.cpu().numpy())
        return dict(start=start,games=self.a.batch,steps=int(self.length.sum()),
                    wins=int((self.length==self.sizes).sum()),jobs=len(jobs),
                    joined=int(joined.sum()),checked=checked,
                    gained=int((alt_wins&~old_wins).sum()),lost=int((old_wins&~alt_wins).sum()),
                    saved_games=int(torch.unique(index[alt_wins&~old_wins]).numel()),
                    lost_games=int(torch.unique(index[old_wins&~alt_wins]).numel()),
                    x=sha(path/(name+'.x')),targets=sha(path/(name+'.npz')))


@torch.no_grad()
def main(a):
    if not __debug__:raise ValueError('Assertions required')
    if a.test:verify_prefix();return
    if a.out is None or a.out.exists():raise ValueError('Specify a fresh output folder')
    assert 0<a.batch<=1024 and a.count>0 and a.count%a.batch==0 and a.start>=0
    assert 0<a.margin<=100 and a.audit>=0
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parent
    info=dict(args=vars(a),torch=torch.__version__,
              files={str(p):sha(p)for p in (a.primary,a.partner,a.height,a.decks)},
              implementation={f:sha(source/f) for f in ('rival.py','ppo.py','cuda.py','lanes.cu',
                 'space.cu','sky.cu','capacity.h','topology.h','surface.h','features.h','outlook.h',
                 'partnership.py','paired_returns.py','mirror.py','height.py')})
    (a.out/'args.json').write_text(json.dumps(info,default=str,indent=2)+'\n')
    print('begin',a.out,a.count,a.batch,flush=True)
    producer=Alternatives(a)
    blocks=[]
    with (a.out/'chunks.jsonl').open('x')as log:
        for first in range(a.start,a.start+a.count,a.batch):
            record=producer.evaluate(first,a.out)
            blocks.append(record)
            print(json.dumps(record),file=log,flush=True)
            print(first+a.batch,'jobs',record['jobs'],'joined',record['joined'],
                  'plus',record['gained'],'minus',record['lost'],'checked',record['checked'],
                  'peak_MB',torch.cuda.max_memory_allocated()//1048576,flush=True)
    report={k:sum(r[k]for r in blocks) for k in blocks[0] if k not in ('start','x','targets')}
    report.update(chunks=sha(a.out/'chunks.jsonl'),args=sha(a.out/'args.json'))
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--test',action='store_true')
    p.add_argument('--primary',type=Path,default=Path('out/study/room2/player-12500.pt'))
    p.add_argument('--partner',type=Path,default=Path('out/study/vision1/player-16000.pt'))
    p.add_argument('--height',type=Path,default=Path('out/study/hs1/height-24.pt'))
    p.add_argument('--decks',type=Path,default=Path('out/study/surf-train.bin'))
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--count',type=int,default=16384)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--audit',type=int,default=4096)
    p.add_argument('--margin',type=float,default=1.5)
    p.add_argument('--seed',type=int,default=8673103)
    main(p.parse_args())
