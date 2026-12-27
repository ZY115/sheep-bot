"""Training-only variance controls for synthetic rollouts.

Past residuals from other minibatches form a table, indexed by the
synthetic training row and a remaining-count bin. The policy, value
model and validation path do not have access to keys or values.
"""
import torch


class ResidualTable:
    def __init__(self,n,amount,device='cuda',width=24,prior=48):
        if not (0<amount<=2 and 1<=width<=288 and prior>0):
            raise ValueError('residual parameters')
        self.amount=amount
        self.width=width
        self.cols=(288+width-1)//width
        self.values=torch.zeros((n*self.cols,),device=device)
        self.count=torch.full_like(self.values,float(prior))

    @torch.no_grad()
    def adjust(self,raw,eligible,cohort):
        game,remaining=cohort.unbind(2)
        key=(game*self.cols+(remaining-1)//self.width).long()
        # Materialize before any observation in this batch can change a
        # prediction. No current choice, return, or action label enters it.
        prior=self.values[key]/self.count[key]
        adjusted=raw-self.amount*prior
        key=key.flatten()
        self.values.scatter_add_(0,key,(raw*eligible).flatten())
        self.count.scatter_add_(0,key,eligible.float().flatten())
        return adjusted


def continuation(probability,trace):
    # Probability of two independent samples disagreeing, conditioned
    # on the same state. Forced transitions do not reduce the GAE trace.
    different=(1-probability.float().square().sum(-1)).clamp(0,1)
    return 1-(1-trace)*(8*different).clamp_max(4.)


def verify():
    # Test both the statistics and independence from the actions in a new
    # minibatch, including repeated keys, boundaries, forced and dead rows.
    from collections import defaultdict
    rng=torch.Generator().manual_seed(540003)
    records=defaultdict(lambda:[0.,48])
    table=ResidualTable(64,.8,'cpu')
    checks=0
    for it in range(60):
        ids=torch.randint(0,64,(16,32),generator=rng)
        left=torch.randint(1,289,(16,32),generator=rng)
        packed=torch.stack((ids,left),2)
        eligible=torch.rand(16,32,generator=rng)>.13
        raw=torch.randn(16,32,generator=rng)
        got=table.adjust(raw,eligible,packed)
        for j,(g,r)in enumerate(packed.view(-1,2).tolist()):
            a,n=records[g,(r-1)//24]
            assert abs(float(got.flatten()[j]-raw.flatten()[j])+.8*a/n)<.000002
            checks+=1
        for j,(g,r)in enumerate(packed.view(-1,2).tolist()):
            if eligible.flatten()[j]:
                row=records[g,(r-1)//24]
                row[0]+=float(raw.flatten()[j])
                row[1]+=1
    probs=torch.tensor([[1.,0.],[.5,.5],[.95,.05]])
    keep=continuation(probs,.975)
    assert torch.allclose(keep,torch.tensor([1.,.90,.981]))
    print('residuals',checks,'trace',keep.tolist())


if __name__=='__main__':verify()
