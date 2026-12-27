"""Train on the same candidate sets seen through two observation models.

The mentor knows the support graph of *synthetic training* states. The learner
gets only visible cards and moments of reconstructions. The full-graph column
of the paired corpus is used solely for the training target. Neither data
source nor any teacher is needed by the deployable root policy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
import numpy as np
from ppo import Player
from distortion import load
from export import export

def fingerprint(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Cases:
    def __init__(self,path,limit=0,width=192):
        self.width=width
        states,self.sizes,self.rows=load(path,limit,width)
        self.starts=self.sizes.cumsum()-self.sizes
        self.n=len(states)
        self.stats=dict(path=str(path),states=self.n,boards=len(np.unique(states[:,0])),
                        choices=len(self.rows),last=int(states[-1,0]),
                        records=hashlib.sha256(states.tobytes()).hexdigest(),
                        features=hashlib.sha256(self.rows).hexdigest())
    def batches(self,batch,random=None):
        # One contiguous transfer per block. Ragged card lists are padded
        # and shuffled on the GPU. Do not include unrelated case metadata.
        whole=batch*16
        order=np.arange(0,self.n,whole)
        if random is not None:random.shuffle(order)
        for first in order:
            end=min(self.n,first+whole)
            sizes=self.sizes[first:end]
            off=self.starts[first]
            # Both CPU pooling loops start with zeros. Always supply that
            # zero even to the largest observation in a block so its maximum
            # does not change with the other observations in the batch.
            width=int(sizes.max())+1
            start=torch.as_tensor(self.starts[first:end]-off,device='cuda')
            data=torch.as_tensor(self.rows[off:off+sizes.sum()],device='cuda')
            length=torch.as_tensor(sizes,device='cuda')
            ran=torch.arange(width,device='cuda')
            indices=torch.arange(end-first,device='cuda')
            if random is not None:indices=indices[torch.randperm(end-first,device='cuda')]
            for idx in indices.split(batch):
                mask=ran[None]<length[idx,None]
                locations=torch.where(mask,start[idx,None]+ran,0)
                full=data[locations].float().masked_fill_(~mask[:,:,None],0)
                yield full[:,:,:self.width],full[:,:,self.width:],mask

def configure(path,student=False,interaction=False,width=192):
    state=torch.load(path,weights_only=True,map_location='cuda')
    d=state['first.weight'].size(1)
    assert d in (80,128,192,224)
    context='fuse.weight' in state or interaction
    if student:
        if d>width:raise ValueError('Initial actor has more columns than the selected model')
        for k in ('first.weight','prior'):state[k]=F.pad(state[k],(0,width-d))
    elif d>128:raise ValueError('Teacher must be a geometry actor')
    model=Player(context,d>=128,student,student and width==224).cuda()
    if context and 'fuse.weight' not in state:state['fuse.weight']=torch.zeros_like(model.fuse.weight)
    model.load_state_dict(state)
    return model

def target(scores,tau,mask):
    return F.log_softmax((scores/tau).masked_fill(~mask,-1e6),dim=1)

@torch.no_grad()
def measure(student,mentor,cases,batch,tau,project=None):
    total=torch.zeros(7,device='cuda',dtype=torch.float64)
    for x,y,mask in cases.batches(batch):
        if project is not None: x=project(x,mask)
        pred,v=student(x,mask)
        score,t=mentor(y[:,:,:mentor.first.in_features],mask)
        best=score.argmax(1)
        top=pred.argmax(1)
        gap=score.amax(1)-score.gather(1,top[:,None]).squeeze(1)
        q=target(score,tau,mask)
        p=target(pred,tau,mask)
        kl=(q.exp()*(q-p)).sum(1)
        among=(pred.topk(2,dim=1).indices==best[:,None]).any(1)
        total+=torch.stack(((top==best).sum(),among.sum(),gap.sum(),(gap>1).sum(),
                             kl.sum(),(v-t).square().sum(),(p.exp().amax(1)).sum()))
    values=(total/cases.n).tolist()
    if not all(map(math.isfinite,values)):raise RuntimeError(values)
    return dict(zip(['agreement','top2','gap','large','kl','mse','confidence'],values))

def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    random=np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    if args.data.resolve()==args.test.resolve():raise ValueError('Separate synthetic cohorts required')
    width=224 if args.tactical else 192
    fit=Cases(args.data,args.limit,width)
    test=Cases(args.test,width=width)
    mentor=configure(args.teacher).eval().requires_grad_(False)
    small=configure(args.init or args.teacher,True,args.context,width)
    peer=configure(args.peer).eval().requires_grad_(False) if args.peer else None
    project=None
    if args.height:
        from height import Estimator,FIELDS
        height=Estimator().cuda().eval().requires_grad_(False)
        height.load_state_dict(torch.load(args.height,map_location='cuda',weights_only=True))
        depth=(12,40,41,42,43,44,74,83,87,96,97,98)
        chosen=[k for k in FIELDS if args.restore==2 or k in depth or (args.restore==3 and k in (0,13))]
        keep=torch.tensor([FIELDS.index(i) for i in chosen],device='cuda')
        dest=torch.tensor(chosen,device='cuda')
        @torch.no_grad()
        def project(x,mask):
            values=height(x[:,:,:192],mask,True).index_select(2,keep)
            return x.index_copy(2,dest,values*mask[:,:,None])
    opt=torch.optim.AdamW(small.parameters(),lr=args.lr,weight_decay=.001,eps=1.e-5,fused=True)
    args.out.mkdir(exist_ok=False,parents=True)
    config=dict(args=vars(args),train=fit.stats,test=test.stats,torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),teacher=fingerprint(args.teacher),
                initial=fingerprint(args.init or args.teacher))
    if peer is not None:config['peer']=fingerprint(args.peer)
    if project is not None:config['height']=fingerprint(args.height)
    print(config,flush=True)
    (args.out/'args.json').write_text(json.dumps(config,default=str,indent=2))
    history=[]
    start=time.monotonic()
    for epoch in range(args.epochs+1):
        if epoch:
            opt.param_groups[0]['lr']=args.lr*(.14+.86*math.cos(.5*math.pi*(epoch-1)/args.epochs))
            for x,y,mask in fit.batches(args.batch,random):
                if project is not None:x=project(x,mask)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():
                        reference,v=mentor(y[:,:,:mentor.first.in_features],mask)
                        q=target(reference,args.tau,mask).exp()
                        if peer is not None:
                            reference2,v2=peer(y[:,:,:peer.first.in_features],mask)
                            q=.5*(q+target(reference2,args.tau,mask).exp())
                            v=.5*(v+v2)
                    score,est=small(x,mask)
                    loss=-(q*target(score,args.tau,mask)).sum(1).mean()+args.value*(est-v).square().mean()
                    if args.anchor>0:
                        # Rollouts omit the extra observation-only inputs.
                        aligned=F.pad(y,(0,width-128))
                        synthetic,_=small(aligned,mask)
                        loss=loss-args.anchor*(q*target(synthetic,args.tau,mask)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(small.parameters(),2.)
                opt.step()
        if epoch%args.every==0 or epoch==args.epochs:
            result=measure(small,mentor,test,args.batch,args.tau,project)
            result.update(epoch=epoch,seconds=round(time.monotonic()-start,2))
            history.append(result)
            print(result,flush=True)
            (args.out/'report.json').write_text(json.dumps(history,indent=2))
            path=args.out/f'player-{epoch}.pt'
            torch.save(small.state_dict(),path)
            export(path,path.with_suffix('.bin'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','data','test','teacher']:p.add_argument(key,type=Path)
    p.add_argument('--init',type=Path)
    p.add_argument('--peer',type=Path)
    p.add_argument('--height',type=Path)
    p.add_argument('--restore',type=int,choices=(1,2,3),default=1)
    p.add_argument('--context',action='store_true')
    p.add_argument('--tactical',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seed',type=int,default=7250111)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--tau',type=float,default=1.8)
    p.add_argument('--value',type=float,default=.2)
    p.add_argument('--anchor',type=float,default=.08)
    p.add_argument('--every',type=int,default=2)
    main(p.parse_args())
