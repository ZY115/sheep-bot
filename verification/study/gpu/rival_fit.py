"""Fit a low-dimensional policy adjustment to matched one-move experiments.

Only actor inputs survive export. No case, reference action, counterfactual
result, game length, or teacher timestamps are included in a model file.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from mirror import read,sha,changed
from partnership import Partnership
from export import export


def load(folder):
    cfg=json.loads((folder/'args.json').read_text())
    report=json.loads((folder/'report.json').read_text())
    assert report['args']==sha(folder/'args.json') and report['chunks']==sha(folder/'chunks.jsonl')
    for name,digest in cfg['files'].items():assert sha(name)==digest
    blocks=[json.loads(line)for line in (folder/'chunks.jsonl').read_text().splitlines()]
    a=cfg['args']
    assert report['games']==a['count'] and report['jobs']==sum(r['jobs']for r in blocks)
    assert [b['start']for b in blocks]==list(range(a['start'],a['start']+a['count'],a['batch']))
    return cfg,blocks,report


def batches(folder,blocks):
    for b in blocks:
        stem=f"{b['start']:06d}"
        raw=folder/(stem+'.x')
        file=folder/(stem+'.npz')
        assert b['targets']==sha(file) and b['x']==sha(raw)
        with np.load(file,allow_pickle=False) as d:
            y=d['labels']
            gap=d['margin']
        n=b['jobs']
        x=np.memmap(raw,mode='c',dtype='<f2').reshape(n,2,224)
        assert y.shape==(n,6) and gap.shape==(n,) and np.isfinite(x).all()
        ids,at,num,old,alt,joined=y.T
        assert np.all((b['start']<=ids)&(ids<b['start']+b['games']))
        assert np.all((0<=at)&(at<old)&(old<=num)&(at<alt)&(alt<=num))
        assert np.all((joined==0)|((joined>at)&(old==alt)))
        assert np.all(gap>=0) and np.isfinite(gap).all()
        assert int(((old!=num)&(alt==num)).sum())==b['gained']
        assert int(((old==num)&(alt!=num)).sum())==b['lost']
        assert np.all(np.diff(1000*ids.astype('int64')+at)[np.diff(ids)==0]>0)
        assert len(np.unique(ids*1000+at))==n
        yield x,y,gap


@torch.no_grad()
def encode(net,x,device,width):
    u=torch.as_tensor(x,device=device).float()
    m=torch.ones(u.shape[:2],device=device,dtype=torch.bool)
    _,_,left=net.primary(u,m,True)
    _,_,right=net.partner(u[:,:,:192],m,True)
    z=torch.cat((left,right,u[:,:,:80]),2)
    return z[:,1,:width]-z[:,0,:width]


class Frame:
    def __init__(self,width,device):
        self.cov=torch.zeros((width,width),device=device,dtype=torch.float64)
        self.grad=torch.zeros((width,2),device=device,dtype=torch.float64)
        self.total=0.
        self.width=width

    def add(self,x,y,gap,temp):
        # Curvature of the two-way softmax evaluated at the fixed pair.
        # A constant temperature factor cancels in the RMS normalization.
        p=torch.sigmoid(-gap/temp)
        weight=p*(1-p)
        a=weight[:,None].double()*x.double()
        self.cov+=a.T@x.double()
        self.grad+=a.T@y.double()
        self.total+=weight.double().sum()

    def solve(self,ridge,mix):
        m=(self.cov/self.total).cpu().numpy()
        grad=(self.grad/self.total).cpu().numpy()
        y=(1-mix)*grad[:,0]+mix*grad[:,1]
        floor=ridge*np.trace(m)/self.width
        assert floor>0 and np.isfinite(y).all()
        direction=np.linalg.solve(m+np.eye(self.width)*floor,y)
        rms=float(np.sqrt(direction@m@direction))
        if rms<1.e-10:raise ValueError('No nonzero direction')
        return direction/rms,dict(rms=rms,penalty=floor,alignment=float(y@direction/rms))


def train(folder,blocks,net,args):
    temperatures=(.20,.65)
    frames={t:Frame(args.width,args.device)for t in temperatures}
    for x,labels,gap in batches(folder,blocks):
        diff=encode(net,x,args.device,args.width)
        size,old,alt=torch.tensor(labels[:,2:5].copy(),device=args.device).T
        y=torch.stack(((alt==size).float()-(old==size).float(),(alt-old).float()/size),1)
        for t,frame in frames.items():
            frame.add(diff,y,torch.tensor(gap,device=args.device),t)
    for t in temperatures:
        for ridge in (.03,.6):
            for mix in (0.,.50):
                vec,details=frames[t].solve(ridge,mix)
                for step in (.04,.12,.30):
                    yield step*vec,dict(temperature=t,ridge=ridge,mix=mix,move_rms=step,**details)


def paired_once(ids,at,flip,y,first,benefit):
    # All branch rows in one game are in a single block. A policy using
    # the new scores only to make its *first* change has an observed result.
    # After a change it must follow the original policy for the whole suffix.
    for j in range(flip.shape[1]):
        use=np.flatnonzero(flip[:,j])
        if not len(use):continue
        order=use[np.lexsort((at[use],ids[use]))]
        s=order[np.flatnonzero(np.r_[True,np.diff(ids[order])!=0])]
        assert np.all(first[ids[s],j]<0)
        first[ids[s],j]=at[s]
        benefit[ids[s],j]=y[s]


def evaluate(folder,blocks,net,args,changes):
    w=torch.tensor(changes,device=args.device,dtype=torch.float32)
    k=len(changes)
    n=blocks[-1]['start']+blocks[-1]['games']
    first=np.full((n,k),-1,dtype=np.int16)
    benefit=np.zeros_like(first)
    counts=np.zeros((3,k),dtype=np.int64)
    for x,y,gap in batches(folder,blocks):
        diff=encode(net,x,args.device,args.width)
        predicted=(diff@w.T).cpu().numpy()>gap[:,None]
        ids,at,num,old,alt,_=y.T
        delta=(alt==num).astype(int)-(old==num).astype(int)
        counts+=np.stack((predicted.sum(0),predicted[delta>0].sum(0),predicted[delta<0].sum(0)))
        paired_once(ids,at,predicted,delta,first,benefit)
    return [dict(swaps=int(counts[0,j]),up=int(counts[1,j]),down=int(counts[2,j]),
                 games_changed=int((first[:,j]>=0).sum()),new_wins=int((benefit[:,j]>0).sum()),
                 lost_wins=int((benefit[:,j]<0).sum()),net=int(benefit[:,j].sum())) for j in range(k)]

def save_pair(model,src,number,amount):
    delta=torch.tensor(amount,device=next(model.parameters()).device,dtype=torch.float32)
    first,second=changed(model,delta)
    checks={}
    for name,weights in [('player',first),('partner',second)]:
        path=src/f'{name}-{number}.pt'
        torch.save(weights,path)
        dest=path.with_suffix('.bin')
        export(path,dest)
        checks[name]=sha(dest)
    return checks


def prove_equivalence(net,folder,blocks,changes,device):
    # Check that the extra score difference is already in the standard
    # output matrices, before C++ export and 16-bit training storage error.
    x,_,_=next(batches(folder,blocks[:1]))
    x=x[:2048]
    obs=torch.tensor(x,device=device).float()
    m=torch.ones(obs.shape[:2],device=device,dtype=torch.bool)
    base=net(obs,m)[0]
    expected=encode(net,x,device,changes.shape[1])
    from copy import deepcopy
    copy=deepcopy(net)
    errors=[]
    for row in changes:
        c=torch.tensor(row,device=device,dtype=torch.float32)
        a,b=changed(net,c)
        copy.primary.load_state_dict(a)
        copy.partner.load_state_dict(b)
        delta=copy(obs,m)[0]-base
        errors.append((delta[:,1]-delta[:,0]-expected@c).abs().amax().item())
    assert max(errors)<.001,max(errors)
    return max(errors)


def test():
    rng=np.random.default_rng(48243614)
    data=np.array([(g,t)for g in range(43)for t in range(20)])
    rng.shuffle(data)
    i,t=data.T
    y=rng.integers(-1,2,len(t))
    p=rng.random((len(i),64))<.1
    first=np.full((43,64),-1,dtype=int)
    benefit=np.zeros_like(first)
    paired_once(i,t,p,y,first,benefit)
    for g in range(43):
        for k in range(64):
            least=min([(a,b)for z,a,b,use in zip(i,t,y,p[:,k])if use and z==g],default=(-1,0))
            assert least==(first[g,k],benefit[g,k])
    print(first.size,'ordered interventions checked',flush=True)


@torch.no_grad()
def run(a):
    if a.test:test();return
    if a.out is None or a.out.exists():raise ValueError('Use a new folder')
    assert a.train and a.validation and a.train!=a.validation
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,samples,trainreport=load(a.train)
    ref,other,holdreport=load(a.validation)
    opts=cfg['args']
    for key in ['primary','partner','height','margin']:
        assert opts[key]==ref['args'][key]
    assert cfg['files'][opts['decks']]!=ref['files'][ref['args']['decks']]
    net=Partnership(read(opts['primary'],True),read(opts['partner'],False),'both',0.).eval().to(a.device)
    net.requires_grad_(False)
    directions=list(train(a.train,samples,net,a))
    coefficients=np.stack([x for x,_ in directions])
    error=prove_equivalence(net,a.train,samples,coefficients,a.device)
    a.out.mkdir(parents=True,exist_ok=False)
    info=dict(options=vars(a),training=trainreport,validation=holdreport,
              torch=torch.__version__,numpy=np.__version__,fold_error=error,
              code={name:sha(Path(__file__).with_name(name))
                    for name in ('rival_fit.py','mirror.py','ppo.py','partnership.py','export.py')})
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    reports=[]
    # Freeze the entire grid before reading any validation labels.
    for k,(direction,details) in enumerate(directions,1):
        pair=save_pair(net,a.out,k,direction)
        reports.append(dict(number=k,**details,**pair))
    trial=evaluate(a.validation,other,net,a,coefficients)
    for report,stats in zip(reports,trial):
        report.update(stats)
        print('proposal',report['number'],stats,flush=True)
    (a.out/'report.json').write_text(json.dumps(reports,indent=2,default=float)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--train',type=Path)
    p.add_argument('--validation',type=Path)
    p.add_argument('--test',action='store_true')
    p.add_argument('--width',type=int,choices=(128,208),default=208)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    if not __debug__:raise RuntimeError('Assertions are required')
    run(p.parse_args())
