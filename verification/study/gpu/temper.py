"""Training-only smooth mixture between exploration and near-greedy choices.

Keep every valid action in the support. Compute the probability of the
resulting action by marginalizing the exploration flag; this is also the
policy whose ratios, entropy and optional trace are used by PPO.
"""
import math
import torch
from torch.nn import functional as F


class Temper:
    def __init__(self,share,temperature):
        if not 0<share<=1 or not .05<=temperature<1:
            raise ValueError('Invalid sharp component')
        self.inv=1./temperature
        self.a=math.log(share)
        self.b=math.log1p(-share) if share<1 else None

    def __call__(self,logits):
        z=logits.float()
        sharp=z*self.inv
        if self.b is None:return sharp
        return torch.logaddexp(F.log_softmax(z,1)+self.b,F.log_softmax(sharp,1)+self.a)


def check():
    torch.set_num_threads(1)
    torch.manual_seed(34372191)
    count=0
    for share in (.1,.5,.75,1.):
        for tau in (.05,.3,.6):
            op=Temper(share,tau)
            z=torch.randn((2048,64),requires_grad=True)
            mask=torch.rand_like(z)>.45
            mask[:,0]=True
            mask[:16,1:]=False
            score=z.masked_fill(~mask,-1.e8)
            q=op(score)
            p=q.softmax(1)
            ref=score.double()
            expected=(1.-share)*ref.softmax(1)+share*(ref/tau).softmax(1)
            assert torch.allclose(p.double(),expected,atol=3.e-6,rtol=1.e-5)
            assert not p[~mask].any() and torch.isfinite(q).all()
            assert torch.equal(score.argmax(1),q.argmax(1))
            # Test derivatives of the actual log probability, including
            # normalization across actions in both temperature components.
            chosen=score.argmax(1)[:,None]
            lp=q.log_softmax(1).gather(1,chosen).sum()
            exact=expected.gather(1,chosen).log().sum()
            g=torch.autograd.grad(lp,z,retain_graph=True)[0]
            a=torch.autograd.grad(exact,z)[0]
            assert torch.allclose(g,a,atol=4.e-5,rtol=2.e-4)
            assert not g[~mask].any() and torch.isfinite(g).all()
            count+=z.shape[0]
    print(count,'distributions, ranks and gradients checked')


if __name__=='__main__':check()
