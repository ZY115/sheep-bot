"""Optimize complete deterministic games using paired output perturbations.

Every comparison uses both signs of one random direction on the same deal.
A direction is fixed for the full game. No action is sampled. A small number
of directions are scaled in units of the observed top-two score differences.
The exported result uses the two existing host model formats, without a new
feature or a new search routine. The calibration sample is training-only.
"""
import argparse
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
from ppo import Player,Simulator,Arena
from paired_returns import lift,graph
from partnership import Partnership
from export import export

DEVICE='cuda'
T=286


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def basis(matrix,width,ridge):
    # Whiten only the leading modes of the top-two feature differences.
    size=len(matrix)
    assert matrix.shape==(size,size) and width<=size and 0<ridge<1
    eig,vec=np.linalg.eigh(matrix.astype(np.float64))
    idx=np.argsort(-eig)[:width]
    vals=eig[idx]
    assert vals[-1]>1.e-10 and vals[0]>0
    columns=vec[:,idx]
    # Fix the arbitrary column signs for reproducibility.
    columns*=np.sign(columns[np.argmax(abs(columns),axis=0),np.arange(width)])
    strength=vals+ridge*vals[0]
    scale=np.sqrt(np.sum(vals/strength)*strength)
    result=columns.T/scale[:,None]
    assert abs(np.trace(result@matrix@result.T)-1)<1.e-5
    return result.astype(np.float32),vals


def read(path,capacity):
    m=Player(side=True,tactical=capacity,capacity=capacity)
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval().requires_grad_(False)


def changed(net,adjustment):
    """Fold a single linear correction into the two standard output heads."""
    left={k:v.detach().clone()for k,v in net.primary.state_dict().items()}
    right={k:v.detach().clone()for k,v in net.partner.state_dict().items()}
    assert adjustment.shape in ((128,),(208,))
    left['actor.weight'][0].add_(1.5*adjustment[:64])
    right['actor.weight'][0].add_(3.*adjustment[64:128])
    if adjustment.numel()>128:left['prior'][:80].add_(1.5*adjustment[128:])
    return left,right


class Greedy:
    def __init__(self,sim,net,inputs):
        self.sim=sim
        self.net=net
        self.env=Arena(sim,net)
        self.inputs=inputs
        self.size=128+inputs
        b=sim.batch
        self.reset=torch.arange(b,dtype=torch.int32,device=DEVICE)%len(sim.pool)
        self.delta=torch.zeros(b,self.size,device=DEVICE)
        self.left=torch.full_like(self.reset,-1)
        self.error=torch.zeros((),device=DEVICE)

    def observe(self):
        e=self.env
        self.sim.step(e.prev,self.reset,e.obs,e.mask,e.status)
        m=e.mask.bool()
        self.sim.restore(e.obs,m)
        # Logits and the two actor-head inputs, with the same score corrections
        # as Partnership. Neither observation nor action can use the reset id.
        a,_,u=self.net.primary(e.obs,m,True)
        b,_,v=self.net.partner(e.obs[:,:,:192],m,True)
        out=Partnership.combine(a,b,m)
        self.error.add_(e.status[:,3].sum()+(e.status[:,2]>64).sum())
        end=e.status[:,0]!=0
        self.left.copy_(torch.where((self.left<0)&end,e.status[:,1].int(),self.left))
        return out,u,v

    def step(self):
        score,u,v=self.observe()
        d=self.delta
        add=torch.bmm(u,d[:,:64,None]).squeeze(-1)
        add+=torch.bmm(v,d[:,64:128,None]).squeeze(-1)
        if self.inputs:
            add+=torch.bmm(self.env.obs[:,:,:80],d[:,128:,None]).squeeze(-1)
        self.env.prev.copy_((score+add).masked_fill(~self.env.mask.bool(),-1.e8).argmax(1))

    def start(self,ids):
        self.reset.copy_(ids)
        self.env.prev.zero_()
        self.sim.states[:,0]=-1
        self.left.fill_(-1)
        self.error.zero_()

    def calibrate(self,args):
        gram=torch.zeros(self.size,self.size,device=DEVICE)
        obs=torch.zeros((),device=DEVICE)
        def collect():
            score,u,v=self.observe()
            top,ids=score.topk(2,dim=1)
            self.env.prev.copy_(score.argmax(1))
            gap=top[:,0]-top[:,1]
            ok=(self.left<0)&(gap<=args.margin)&(top[:,1]>-1.e6)
            def diff(z):
                chosen=z.gather(1,ids[:,:,None].expand(-1,-1,z.shape[2]))
                return chosen[:,0]-chosen[:,1]
            parts=[diff(u),diff(v)]
            if self.inputs:parts.append(diff(self.env.obs[:,:,:80]))
            q=torch.cat(parts,dim=1)*ok[:,None]
            gram.addmm_(q.T,q)
            obs.add_(ok.sum())
        call,_=graph(collect)
        gram.zero_();obs.zero_()
        for j in range(args.passes):
            self.start((torch.arange(self.sim.batch,dtype=torch.int32,device=DEVICE)+j*self.sim.batch)%args.limit)
            for _ in range(T):call.replay()
            assert self.error.item()==0 and self.left.min().item()>=0
        return (gram/obs).cpu().numpy(),int(obs.item())

    def play(self,ids,delta):
        self.delta.copy_(delta)
        if not hasattr(self,'execute'):
            self.execute,_=graph(self.step)
        self.start(ids)
        for _ in range(T):self.execute.replay()
        if self.error.item()!=0 or self.left.min().item()<0:
            raise RuntimeError('error, unsupported observation or unfinished deal')
        return self.left.clone()


def update(direction,outcome,scale):
    # Each row is an independent standard-normal perturbation. The difference
    # removes any action-independent difficulty of the deal in that row.
    return direction.T.mv(outcome)/(2.*scale*len(direction))


def delta_score(net,x,mask,delta):
    a,_,u=net.primary(x,mask,True)
    b,_,v=net.partner(x[:,:,:192],mask,True)
    add=u@delta[:64]+v@delta[64:128]
    if delta.numel()>128:add+=x[:,:,:80]@delta[128:]
    return (Partnership.combine(a,b,mask)+add).masked_fill(~mask,-1.e8)

@torch.no_grad()
def main(a):
    assert a.batch>=16 and a.batch%2==0 and 0<a.batch<=a.limit<=196608
    assert a.check%a.batch==0 and 0<a.check<=8192 and a.iterations>0 and a.save>0
    assert 0<a.sigma and 0<a.rate and 0<a.bound and 0<=a.mix<=1 and 0<a.decay<=1
    assert 0<a.passes<=a.limit//a.batch
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    print(torch.cuda.get_device_name(),torch.__version__,vars(a),flush=True)
    sim=Simulator(a.decks,a.batch,sky=True,relaxed=True,capacity=True,tactical=True,limit=a.limit)
    assert len(sim.pool)==a.limit
    test=sim.load(a.test,limit=a.check)
    assert len(test)==a.check
    sim.pool=torch.cat((sim.pool,test))
    del test
    lift(sim,a.height)
    net=Partnership(read(a.primary,True),read(a.partner,False),'both',0.).to(DEVICE).eval().requires_grad_(False)
    controller=Greedy(sim,net,80 if a.prior else 0)
    a.out.mkdir(exist_ok=False,parents=True)
    info=dict(options=vars(a),torch=str(torch.__version__),
              inputs={str(k):sha(k)for k in (a.primary,a.partner,a.height)},
              code={k:sha(Path(__file__).with_name(k))for k in
                    ('mirror.py','ppo.py','height.py','cuda.py','paired_returns.py','partnership.py','export.py')})
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    gram,count=controller.calibrate(a)
    basis_np,values=basis(gram,a.width,a.ridge)
    scaler=torch.from_numpy(basis_np).cuda()
    print('gaps',count,'eigenvalues',values[[0,-1]].tolist(),flush=True)
    np.savez(a.out/'calibration.npz',gram=gram,scaler=basis_np,eigenvalues=values)
    b=a.batch
    n=b//2
    theta=torch.zeros(a.width,device=DEVICE)
    m=torch.zeros_like(theta)
    v=torch.zeros_like(theta)
    sample=torch.arange(n,dtype=torch.int32,device=DEVICE).repeat(2)
    identical=controller.play(sample,theta@scaler)
    assert torch.equal(*identical.chunk(2))
    start=torch.arange(b,dtype=torch.int32,device=DEVICE)
    history=[]
    zero=None

    def checkpoint(k):
        nonlocal zero
        delta=theta@scaler
        results=[]
        for j in range(0,a.check,b):
            results.append(controller.play(start+j+a.limit,delta))
        result=torch.cat(results)
        if zero is None:zero=result.clone()
        wins=result==0
        state_primary,state_partner=changed(net,delta)
        main=Player(side=True,tactical=True,capacity=True).cuda().eval()
        other=Player(side=True).cuda().eval()
        main.load_state_dict(state_primary);other.load_state_dict(state_partner)
        x,mask=controller.env.obs,controller.env.mask.bool()
        expected=delta_score(net,x,mask,delta)
        actual=Partnership.combine(main(x,mask)[0],other(x[:,:,:192],mask)[0],mask)
        difference=expected-actual
        # Remove a constant offset per board, restricted to legal actions.
        center=difference.gather(1,actual.argmax(1,keepdim=True))
        error=float((difference-center).masked_fill(~mask,0.).abs().max().item())
        assert error<.0002 and torch.isfinite(delta).all()
        for name,model in [('player',state_primary),('partner',state_partner)]:
            path=a.out/f'{name}-{k}.pt'
            torch.save({key:data.cpu() for key,data in model.items()},path)
            export(path,path.with_suffix('.bin'))
        row=dict(iteration=k,games=a.check,wins=int(wins.sum()),gained=int((wins&(zero>0)).sum()),
                 lost=int((~wins&(zero==0)).sum()),left=round(float(result.float().mean()),5),
                 rms=round(float(theta.square().mean().sqrt()),6),error=error,
                 flipped=int((actual.argmax(1)!=expected.argmax(1)).sum()))
        history.append(row)
        (a.out/'report.json').write_text(json.dumps(dict(calibration=count,identical=n,checks=history),indent=2)+'\n')
        print('validation',row,flush=True)
    checkpoint(0)
    log=torch.zeros(5,device=DEVICE)
    for k in range(1,a.iterations+1):
        ids=torch.randint(a.limit,(n,),dtype=torch.int32,device=DEVICE).repeat(2)
        noise=torch.randn(n,a.width,device=DEVICE)
        # A separate direction on each matched pair reduces cross-board noise.
        sigma=a.sigma*(a.decay**((k-1)/max(1,a.iterations-1)))
        correction=(theta[None]+torch.cat((noise,-noise))*sigma)@scaler
        high,low=controller.play(ids,correction).chunk(2)
        sign=(high==0).float()-(low==0).float()
        fraction=(low-high).float()/sim.pool[ids[:n].long(),0].float()
        improvement=(1.-a.mix)*sign+a.mix*fraction
        gradient=update(noise,improvement,sigma)
        m.mul_(.9).add_(gradient,alpha=.1)
        v.mul_(.99).addcmul_(gradient,gradient,value=.01)
        change=m/(1.-.9**k)/((v/(1.-.99**k)).sqrt()+1.e-7)
        theta.mul_(1.-a.shrink).add_(change,alpha=a.rate*math.sqrt(sigma/a.sigma))
        theta.div_((theta.square().mean().sqrt()/a.bound).clamp_min(1.))
        log+=torch.stack(((high==0).sum(),(low==0).sum(),(sign!=0).sum(),(high!=low).sum(),gradient.norm()))
        if k%a.log==0:
            stats=log.tolist()
            print('paired',k,'games',a.log*n,'plus',int(stats[0]),'minus',int(stats[1]),
                  'different wins',int(stats[2]),'different remaining',int(stats[3]),
                  'gradient',round(stats[4]/a.log,6),flush=True)
            log.zero_()
        if k%a.save==0 or k==a.iterations:
            checkpoint(k)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--primary',type=Path,default=Path('out/study/room2/player-12500.pt'))
    p.add_argument('--partner',type=Path,default=Path('out/study/vision1/player-16000.pt'))
    p.add_argument('--height',type=Path,default=Path('out/study/hs1/height-24.pt'))
    p.add_argument('--decks',type=Path,default=Path('out/study/surf-train.bin'))
    p.add_argument('--test',type=Path,default=Path('out/study/surf-test.bin'))
    p.add_argument('--prior',action='store_true')
    p.add_argument('--iterations',type=int,default=600)
    p.add_argument('--log',type=int,default=10)
    p.add_argument('--save',type=int,default=100)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--limit',type=int,default=16384)
    p.add_argument('--check',type=int,default=2048)
    p.add_argument('--passes',type=int,default=2)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--margin',type=float,default=3.)
    p.add_argument('--ridge',type=float,default=.003)
    p.add_argument('--sigma',type=float,default=.55)
    p.add_argument('--decay',type=float,default=.65)
    p.add_argument('--rate',type=float,default=.018)
    p.add_argument('--shrink',type=float,default=.002)
    p.add_argument('--bound',type=float,default=.5)
    p.add_argument('--mix',type=float,default=0.)
    p.add_argument('--seed',type=int,default=267122026)
    main(p.parse_args())
