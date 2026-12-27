"""Teach an exclusively screen-based policy with paired synthetic trajectories.

Both simulators must agree on every legal move and receive the same clicks.
The teacher sees the simulated geometry. Only the student receives gradients,
and only the public projection is ever supplied to the student.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from ppo import Arena, Simulator, Player, validate, device_empty


def read(path,context=False):
    data=torch.load(path,map_location='cuda',weights_only=True)
    net=Player(context or 'fuse.weight' in data,data['first.weight'].size(1)==128).cuda()
    if context and 'fuse.weight' not in data:data['fuse.weight']=net.fuse.weight.detach().clone()
    net.load_state_dict(data)
    return net


class Match:
    def __init__(self,public,geometry,student,teacher,tau):
        self.a=Arena(public,student)
        self.b=Arena(geometry,teacher)
        self.tau=tau
        self.share=torch.ones((),device='cuda')
        if len(public.pool)!=len(geometry.pool):raise ValueError('length mismatch')
        # Fail before training if the cards differ in any non-geometry field.
        for x,y in zip(public.pool.split(1024),geometry.pool.split(1024)):
            assert torch.equal(x[:,:2],y[:,:2])
            # Leave the two-word header in the batch stride.
            u,v=x[:,2:].view(len(x),-1,19),y[:,2:].view(len(y),-1,19)
            assert torch.equal(u[:,:,0],v[:,:,0]) and torch.equal(u[:,:,3:],v[:,:,3:])
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(5):self.step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result=self.step()
        public.states[:,0]=-1
        geometry.states[:,0]=-1

    @torch.no_grad()
    def step(self):
        a,b=self.a,self.b
        ids=torch.randint(len(a.sim.pool),a.prev.shape,device='cuda',dtype=torch.int32)
        for side in (a,b):side.sim.step(a.prev,ids,side.obs,side.mask,side.status)
        err=(a.mask!=b.mask).sum()+(a.status!=b.status).sum()+a.status[:,3].sum()+(a.status[:,2]>64).sum()
        mask=a.mask.bool()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            logits,_=a.net(a.obs,mask)
            expert,val=b.net(b.obs,mask)
        drive=torch.where((torch.rand_like(val)<self.share)[:,None],expert,logits)
        choice=(drive-.75*torch.empty_like(drive).exponential_().log()).argmax(1)
        a.prev.copy_(choice)
        target=F.softmax(expert/self.tau,1)
        return a.obs.bfloat16(),mask,target,val,err

def main(args):
    start=time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    coach=read(args.teacher).eval()
    student=read(args.student,True)
    assert student.first.in_features==80
    sim=Simulator(args.surface,args.batch,limit=args.limit,surface=True,relaxed=args.relaxed)
    hints=Simulator(args.full,args.batch,limit=args.limit,plus=coach.first.in_features==128,relaxed=args.relaxed)
    validation=sim.load(args.test)
    assert args.check<=len(validation)
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(args=vars(args),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        initial=hashlib.sha256(args.student.read_bytes()).hexdigest(),
        teacher=hashlib.sha256(args.teacher.read_bytes()).hexdigest())
    print(config,flush=True)
    match=Match(sim,hints,student,coach,args.tau)
    fields=[device_empty(args.steps,*v.shape,dtype=v.dtype) for v in match.result]
    x,mask,targets,values,errors=fields
    opt=torch.optim.AdamW(student.parameters(),lr=args.lr,weight_decay=.001,eps=1.e-5,fused=True)
    history=[]
    acc=torch.zeros(4,device='cuda')
    scale=args.steps*args.batch
    assert scale%args.chunk==0
    for it in range(args.iterations+1):
        if it:
            fraction=it/args.iterations
            match.share.fill_(.9-.8*fraction)
            for j in range(args.steps):
                match.graph.replay()
                for dst,src in zip(fields,match.result):dst[j].copy_(src)
            opt.param_groups[0]['lr']=args.lr*min(1.,it/20)*(.1+.9*math.cos(fraction*math.pi*.5))
            acc[3]+=errors.sum()
            for idx in torch.randperm(scale,device='cuda').split(args.chunk):
                obs=x.flatten(0,1)[idx]
                legal=mask.flatten(0,1)[idx]
                y=targets.flatten(0,1)[idx]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits,v=student(obs,legal)
                lp=F.log_softmax(logits/args.tau,1)
                kl=F.kl_div(lp,y,reduction='batchmean')
                mse=(v-values.flatten()[idx]).square().mean()
                loss=kl+args.critic*mse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(),1.)
                opt.step()
                with torch.no_grad():
                    acc[0]+=kl
                    acc[1]+=mse
                    acc[2]+=(logits.argmax(1)==y.argmax(1)).float().mean()
            if it%args.log==0:
                avg=acc*(args.chunk/(args.log*scale))
                k,e,r,bad=avg.tolist()
                assert bad==0 and math.isfinite(k+e+r)
                print('train',it,'KL',round(k,5),'mse',round(e,5),'agreement',round(r,4),
                      'states',it*scale,flush=True)
                acc.zero_()
        if it%args.save==0 or it==args.iterations:
            assert not acc[3].item()
            metrics=validate(sim,student,validation,args.check)
            metrics.update(iteration=it,seconds=round(time.monotonic()-start,2))
            history.append(metrics)
            torch.save(student.state_dict(),args.out/f'player-{it}.pt')
            (args.out/'report.json').write_text(json.dumps(dict(**config,history=history),default=str,indent=2)+'\n')
            print('validation',metrics,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--relaxed',action='store_true')
    for key in ('out','teacher','student'):p.add_argument(key,type=Path)
    p.add_argument('--surface',type=Path,default=Path('out/study/surf-train.bin'))
    p.add_argument('--full',type=Path,default=Path('out/study/teacher.bin'))
    p.add_argument('--test',type=Path,default=Path('out/study/surf-test.bin'))
    p.add_argument('--limit',type=int,default=98304)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--check',type=int,default=4096)
    p.add_argument('--chunk',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=2400)
    p.add_argument('--save',type=int,default=200)
    p.add_argument('--log',type=int,default=50)
    p.add_argument('--seed',type=int,default=315982)
    p.add_argument('--tau',type=float,default=2.)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--critic',type=float,default=.5)
    main(p.parse_args())
