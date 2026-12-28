"""Grouped survival weights for branching continuations on a single deal.

This module is device agnostic. The sampled parent of each replacement is a
local lane ID. A group contains only replicas of the same synthetic opening.
"""
import torch


def parents(alive, offset):
    """Keep all m survivors and distribute k-m copies evenly at random.

    With offset uniform on a common multiple of 1..k, a survivor has k/m children in
    expectation, and at least one child. An extinct group uses identity
    indices for storage only. Its continuation weight is zero.
    """
    _,k=alive.shape
    lanes=torch.arange(k,device=alive.device)
    count=alive.long().sum(1,keepdim=True)
    # Sort the surviving local IDs before all eliminated IDs.
    available=torch.where(alive,lanes,k).sort(1).values
    rank=(~alive).long().cumsum(1)-1
    start=offset[:,None]%count.clamp_min(1)
    chosen=available.gather(1,(rank+start)%count.clamp_min(1))
    return torch.where(alive|(count==0),lanes,chosen)


def propagate(active,passed,parent,credit,prefix):
    """Conditional return by parent, then a leave-one-out baseline.

    Arguments have shape [stages, deals, replicas], except the last two
    which are [stages, deals]. Reward at a checkpoint is earned only by
    the paths reaching it. Descendant returns are averaged separately for
    each parent. Use a fixed local reduction order, not atomic scatter.
    """
    k=active.size(-1)
    lanes=torch.arange(k,device=active.device)
    ret=torch.zeros_like(passed,dtype=credit.dtype)
    tail=torch.zeros_like(ret[0])
    for j in range(len(active)-1,-1,-1):
        owns=parent[j][:,None,:]==lanes[None,:,None]
        value=(owns*tail[:,None,:]).sum(2)/owns.sum(2).clamp_min(1)
        tail=passed[j]*(credit[j,:,None]+value)
        ret[j]=tail
    centered=(ret*k-ret.sum(2,keepdim=True))/(k-1)
    return ret,centered*prefix[:,:,None]*active


def compute(active,passed,parent,length,span,progress,branch):
    """Build stage weights. Plain training leaves inactive slots empty."""
    k=active.size(-1)
    start=span*torch.arange(stages,device=length.device)[:,None]
    final=(start<length)&(start+span>=length)
    early=(start+span<length)
    credit=final.float()+progress*early.float()/early.sum(0).clamp_min(1)
    ratio=passed.float().mean(2)
    if branch:
        cumulative=ratio.cumprod(0)
        prefix=torch.cat((torch.ones_like(cumulative[:1]),cumulative[:-1]),0)
    else:
        prefix=torch.ones_like(ratio)
        cumulative=ratio
    ret,adv=propagate(active,passed,parent,credit,prefix)
    terminal=(cumulative*final).sum(0)
    weighted=(cumulative*credit).sum(0)
    return ret,adv,terminal,weighted
