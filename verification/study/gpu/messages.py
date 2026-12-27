"""Two-head relative attention on legal moves, with no positional embedding.

A relation byte only indexes a bias between two actions. It cannot change
the base features. Permuting candidates and both axes of the relation matrix
permutes the logits. The diagonal is fixed and distinct from all other edges.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Messages(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(64,128)
        self.bias=nn.Embedding(129,2)
        with torch.no_grad():
            labels=torch.arange(129)
            match=(labels&1)!=0
            reveals=(labels&6)!=0
            blocked=(labels&8)!=0
            nearby=(labels&16)!=0
            shared=(labels&64)!=0
            self.bias.weight[:,0]=2.*match+1.25*reveals+.5*shared
            self.bias.weight[:,1]=2.*blocked+.8*nearby+1.*reveals
            self.project.weight[96:].zero_()
            self.project.bias[96:].zero_()

    def forward(self,z,edge,legal):
        b,n,c=z.shape
        h=F.layer_norm(z,(64,))
        fields=self.project(h).view(b,n,4,2,16)
        q,k,v,gate=fields.permute(2,0,3,1,4).unbind(0)
        weights=self.bias(edge.long()).permute(0,3,1,2).to(q.dtype)
        weights=weights.masked_fill(~legal[:,None,None,:],-1.e4)
        mix=F.scaled_dot_product_attention(q,k,v,attn_mask=weights,dropout_p=0.)
        return .5*(mix*gate.tanh()).sum((1,3)).float()


def export(module,dest):
    import numpy as np
    with dest.open('xb') as f:
        f.write(b'RE01')
        for t in [module['links.project.weight'].T,module['links.project.bias'],module['links.bias.weight']]:
            a=np.ascontiguousarray(t.cpu().numpy(),dtype='<f4')
            if not np.isfinite(a).all():raise ValueError('unstable relation model')
            a.tofile(f)
