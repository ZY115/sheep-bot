"""Train a small policy that controls two fixed public players.

The first player consumes capacity facts. The second ignores those 32
columns. Both see the same corrected geometry. Only masked scores, public
inputs and the set of legal actions are allowed to affect the routing.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Router(nn.Module):
    def __init__(self,correction=0.):
        super().__init__()
        if not 0.<=correction<=10.:raise ValueError('invalid residual scale')
        self.register_buffer('limit',torch.tensor([correction],dtype=torch.float))
        self.local=nn.Linear(232,64)
        self.state=nn.Linear(128,64)
        self.gate=nn.Linear(64,1)
        self.output=nn.Linear(64,1)
        self.value=nn.Linear(64,1)
        for layer in (self.gate,self.output,self.value):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.residual=bool(correction)

    def forward(self,x,mask,a,b):
        # Scores may have unrelated offsets on the two players. A large gap
        # only saturates the routing features, never the base preference.
        a=a-a.amax(dim=1,keepdim=True)
        b=b-b.amax(dim=1,keepdim=True)
        d=(a-b).clamp(-8.,8.)
        e=torch.stack([a.clamp_min(-8.),b.clamp_min(-8.),d,d.abs(),
                       torch.exp(a),torch.exp(b),a==0,b==0],dim=2)
        f=torch.cat([x,e.to(x.dtype)],dim=2)
        z=F.silu(self.local(f))
        m=mask[:,:,None]
        v=z*m
        pooled=torch.cat([v.sum(1)*.0625,z.masked_fill(~m,-1.e4).amax(1)],dim=1)
        h=F.silu(self.state(pooled))
        w=torch.sigmoid(self.gate(h).float()+.6931471805599453)
        y=a*w+b*(1.-w)
        if self.residual:
            # No gate uses the value adjustment. It is private to training.
            u=self.output(z).squeeze(2).float()
            y=y+self.limit*torch.tanh(u)
        offset=self.value(h).squeeze(1).float()
        return y.masked_fill(~mask,-1.e8),offset

    def save(self,path):
        with path.open('xb') as f:
            f.write(b'MX01')
            self.limit.detach().cpu().numpy().astype('<f4').tofile(f)
            for layer in (self.local,self.state,self.gate,self.output):
                for t in (layer.weight.T,layer.bias):
                    x=np.ascontiguousarray(t.detach().cpu().numpy(),dtype='<f4')
                    assert np.isfinite(x).all()
                    x.tofile(f)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Mix(nn.Module):
    def __init__(self,first,second,correction):
        super().__init__()
        assert first.shield is not None and second.first.in_features==192
        self.first=first.eval().requires_grad_(False)
        self.second=second.eval().requires_grad_(False)
        self.router=Router(correction)

    def forward(self,x,mask):
        with torch.no_grad():
            a,v=self.first(x,mask)
            b,t=self.second(x[:,:,:192],mask)
        logits,offset=self.router(x,mask,a,b)
        return logits,(v+v+t)/3.+offset
