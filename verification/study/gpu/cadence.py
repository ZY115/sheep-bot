"""Approximate tap costs for policy training only.

The policy never receives a timer or a device signal. This incremental
reward estimates when it would have to wait for a *logical* slot after a
triple, based on the publicly visible tray and the selected card. A real
client still uses observed frames and its occupancy guards.
"""
import torch

class Cadence:
    def __init__(self,batch,device):
        self.new=torch.zeros(batch,device=device)
        self.old=torch.zeros_like(self.new)

    @torch.no_grad()
    def price(self,x,action,terminal):
        ids=torch.arange(x.size(0),device=x.device)[:,None]
        rows=torch.arange(x.size(1),device=x.device)[None]
        chosen=x[ids,rows,action.long()]
        slot=(chosen[:,:,3].float()*3).round()
        hit=chosen[:,:,18]>.5
        reveal=chosen[:,:,68]>.5
        # Budget a quick press when nothing new needs inspecting.
        gap=torch.where(reveal,.41,.17)
        costs=torch.empty_like(slot)
        for k in range(len(slot)):
            # Pending triples count as three until they leave. A sixth
            # occupied slot is usable only for an immediate hit.
            delay=torch.where(slot[k]>=3.+hit[k].float(),self.new,self.old)
            duration=delay+gap[k]
            costs[k]=duration
            live=terminal[k]==0
            older=torch.where(hit[k],self.new,self.old)
            newer=torch.where(hit[k],delay+1.18,self.new)
            self.old=(older-duration).clamp_min(0)*live
            self.new=(newer-duration).clamp_min(0)*live
        return costs

@torch.no_grad()
def unsupported(x,mask,action):
    """Favor a visible route only if the tray is under real pressure."""
    if x.size(-1)<224:raise ValueError('Requires tactical inputs')
    # A bright escape now, or an escape after lifting a single blocker.
    safe=(x[:,:,:,193]>.5)|(x[:,:,:,215]>.5)
    safe&=mask
    avoidable=safe.any(2)&~safe.gather(2,action.long().unsqueeze(-1)).squeeze(-1)
    busy=(x[:,:,:,3].float()*3).round().amax(2)>=4
    return (avoidable&busy).float()
