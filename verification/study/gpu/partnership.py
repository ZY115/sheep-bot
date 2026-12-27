"""Learn a component *in the fixed mixture in which it will be played*.

No learned gate is added to the exported scorer. Either or both of the
ordinary public policy matrices can change. The earlier players serve as
an optional immutable reference for a KL penalty during self-play only.
"""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F


class Partnership(nn.Module):
    def __init__(self,primary,partner,tune,anchor):
        super().__init__()
        if primary.first.in_features not in (224,256) or primary.shield is None or partner.first.in_features!=192:
            raise ValueError('Expected the public capacity and public base players')
        if tune not in ('primary','partner','both') or not 0.<=anchor<=1.:
            raise ValueError('Invalid team training option')
        self.primary=primary.requires_grad_(tune!='partner')
        self.partner=partner.requires_grad_(tune!='primary')
        self.anchor=anchor
        self.frozen_primary=deepcopy(primary).eval().requires_grad_(False) if anchor and tune!='partner' else None
        self.frozen_partner=deepcopy(partner).eval().requires_grad_(False) if anchor and tune!='primary' else None

    @staticmethod
    def combine(a,b,mask):
        # Match the two players' contributions after removing common offsets.
        la=a-a.amax(1,keepdim=True)
        lb=b-b.amax(1,keepdim=True)
        return ((la+la+lb)/3.).masked_fill(~mask,-1.e8)

    def forward(self,x,mask,penalty=False):
        a,v=self.primary(x,mask)
        b,t=self.partner(x[:,:,:192],mask)
        total=self.combine(a,b,mask)
        value=(v+v+t)/3.
        if not penalty:return total,value
        if self.anchor==0:return total,value,total.new_zeros(())
        with torch.no_grad():
            old_a=a.detach() if self.frozen_primary is None else self.frozen_primary(x,mask)[0]
            old_b=b.detach() if self.frozen_partner is None else self.frozen_partner(x[:,:,:192],mask)[0]
            ref=F.log_softmax(self.combine(old_a,old_b,mask),dim=1)
        lp=F.log_softmax(total,dim=1)
        cost=(lp.exp()*(lp-ref)).masked_fill(~mask,0.).sum(1).mean()
        return total,value,self.anchor*cost

    def save(self,folder,step):
        # Retain the two original formats and keep the anchor out of the files.
        torch.save(self.primary.state_dict(),folder/f'player-{step}.pt')
        torch.save(self.partner.state_dict(),folder/f'partner-{step}.pt')
