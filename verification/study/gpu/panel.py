"""Greedy paired GPU rollouts of the public model only.

No C++ continuation, observed geometry repair, or phone actions. Each
checkpoint uses an identical immutable sample. Switches in this program
are from one entire policy to another, with no adaptive selection.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import re
import numpy as np
import torch
from mirror import Greedy,read,sha
from paired_returns import lift,graph,T
from partnership import Partnership
from ppo import Simulator

ROOT=Path('out/study')
REF=(ROOT/'room2/player-12500.pt',ROOT/'vision1/player-16000.pt')


class Play(Greedy):
    def __init__(self,sim,net,opening=None,phase=0):
        super().__init__(sim,net,0)
        self.opening=opening
        self.phase=phase
        self.path=torch.zeros(sim.batch,dtype=torch.long,device='cuda')

    def start(self,ids):
        super().start(ids)
        self.path.zero_()

    def step(self):
        score,_,_=self.observe()
        choice=score.argmax(1)
        self.env.prev.copy_(choice)
        # Hash physical taps solely after the choice. No hash, level
        # index, or outcome is visible in the scorer.
        taken=self.sim.states[:,320:].gather(1,choice[:,None])[:,0]
        self.path.copy_(torch.where(self.left<0,self.path*1000003+taken.long()+1,self.path))


    def play(self,ids,delta):
        if self.opening is None:return super().play(ids,delta)
        # Replay both phases, including games lost during the opening.
        # Each graph captures pointers to one fixed pair of scoring layers.
        if not hasattr(self,'early'):
            late=self.net
            self.net=self.opening
            self.early,_=graph(self.step)
            self.net=late
            self.late,_=graph(self.step)
        self.start(ids)
        for _ in range(self.phase):self.early.replay()
        for _ in range(T-self.phase):self.late.replay()
        if self.error.item()!=0 or self.left.min().item()<0:
            raise RuntimeError('Bad transition or unfinished deal')
        return self.left.clone()


def files(label):
    if label=='reference':return REF
    prefix,idx=label.split('/')
    assert re.fullmatch(r'[a-z]+[0-9]+[a-z]?',prefix)and idx.isdigit()
    return tuple(ROOT/prefix/f'{k}-{idx}.pt'for k in ('player','partner'))


def match(a,b):
    u,v=a[:,0]==0,b[:,0]==0
    n=len(u)
    diff=v.astype(np.int32)-u.astype(np.int32)
    gain,loss=int((diff>0).sum()),int((diff<0).sum())
    width=196*float(diff.std(ddof=1))/math.sqrt(n)
    pp=100*float(diff.mean())
    return dict(n=n,wins=int(v.sum()),left=int(b[:,0].sum()),changed=int((a[:,1]!=b[:,1]).sum()),
                changed_count=int((a[:,0]!=b[:,0]).sum()),gain=gain,loss=loss,
                pp=pp,low=pp-width,high=pp+width)


@torch.no_grad()
def run(a):
    if a.out.exists()or not 0<a.batch<=1024 or a.count%a.batch or a.count<a.batch:
        raise ValueError('Check output folder and dimensions')
    names=['reference']+a.checkpoints
    if len(set(names))!=len(names):raise ValueError('Duplicate weight pair')
    sources={n:files(n)for n in names}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(4215692)
    sim=Simulator(a.decks,a.batch,sky=True,relaxed=True,capacity=True,tactical=True,limit=a.count,
                  quadrants=a.quadrants)
    assert len(sim.pool)==a.count
    lift(sim,a.height)
    net=Partnership(read(REF[0],True),read(REF[1],False),'both',0.).cuda().eval()
    net.requires_grad_(False)
    early=None
    if a.phase:
        if not 1<=a.phase<T:raise ValueError('Bad transition step')
        sources['opening']=(ROOT/'room2/player-6500.pt',ROOT/'vision1/player-16000.pt')
        x,y=sources['opening']
        early=Partnership(read(x,True),read(y,False),'both',0.).cuda().eval().requires_grad_(False)
    player=Play(sim,net,early,a.phase)
    zero=torch.zeros_like(player.delta)
    ids=torch.arange(a.batch,device='cuda',dtype=torch.int32)
    info=dict(args=vars(a),sources=sources,torch=torch.__version__,
              hashes={str(x):sha(x)for x in (a.decks,a.height,*[z for pair in sources.values()for z in pair])},
              code={k:sha(Path(__file__).with_name(k))for k in
                    ('panel.py','ppo.py','mirror.py','cuda.py','paired_returns.py','partnership.py',
                     'height.py','lanes.cu','sky.cu','space.cu','capacity.h','topology.h','features.h',
                     'surface.h','outlook.h')})
    a.out.mkdir(parents=True)
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    print('greedy',a.count,a.batch,len(names),flush=True)
    def use(name):
        for layer,f in zip((net.primary,net.partner),sources[name]):
            assert sha(f)==info['hashes'][str(f)]
            layer.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
    def play(offset,rev=False):
        ii=ids+offset
        if rev:ii=ii.flip(0)
        left=player.play(ii,zero)
        both=torch.stack((left.long(),player.path.clone()),dim=1)
        if rev:both=both.flip(0)
        return both.cpu().numpy()
    results={}
    summary=[]
    for label in names:
        use(label)
        rows=np.concatenate([play(i)for i in range(0,a.count,a.batch)])
        assert (rows[:,0]>=0).all()and (rows[:,0]<sim.pool[:,0].cpu().numpy()).all()
        assert np.array_equal(rows[:a.batch],play(0,True))
        results[label]=rows
        report=match(results['reference'],rows)
        summary.append(dict(name=label,**report))
        print(label,report['wins'],report['gain'],report['loss'],report['changed'],flush=True)
    use('reference')
    for offset in [0,a.count-a.batch]:
        assert np.array_equal(results['reference'][offset:offset+a.batch],play(offset))
    assert sha(a.decks)==info['hashes'][str(a.decks)]
    with (a.out/'paired.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,list(summary[0]))
        w.writeheader();w.writerows(summary)
    with (a.out/'games.csv').open('x',newline='')as f:
        w=csv.writer(f)
        w.writerow(['case','n']+[k+'_'+metric for k in names for metric in ['left','hash']])
        for i,size in enumerate(sim.pool[:,0].cpu().tolist()):
            w.writerow([i,int(size)]+[int(v)for k in names for v in results[k][i]])
    checks={name:sha(a.out/name)for name in ('args.json','paired.csv','games.csv')}
    (a.out/'report.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('checkpoints',nargs='+')
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--decks',type=Path,default=ROOT/'rival-general.bin')
    p.add_argument('--height',type=Path,default=ROOT/'hs1/height-24.pt')
    p.add_argument('--count',type=int,default=16384)
    p.add_argument('--phase',type=int,default=0)
    p.add_argument('--quadrants',type=int,choices=range(16),default=0)
    run(p.parse_args())
