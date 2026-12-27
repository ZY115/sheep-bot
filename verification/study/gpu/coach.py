"""An asymmetric training signal for PPO on synthetic deals.

The public policy samples its move first. This training-only model can then
see the synthetic hidden layout to estimate *state* value and label the
public embeddings. Never condition its state baseline on the sampled move.
The exported player, greedy validator and CPU path have no coach dependency.
"""
import torch
from torch import nn
import torch.nn.functional as F
from cuda import HERE, Kernel, ROWS


class Coach(nn.Module):
    def __init__(self,sim):
        super().__init__()
        # Isolate initialization of the training heads from the player's RNG.
        with torch.random.fork_rng(devices=[]):
            self.suit=nn.Sequential(nn.Linear(16,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
            self.board=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
            nn.init.zeros_(self.board[-1].weight)
            nn.init.zeros_(self.board[-1].bias)
            self.label=nn.Linear(64,16)
        self.register_buffer('shifts',torch.arange(16,dtype=torch.int32))
        self.pool=sim.pool
        self.states=sim.states
        self.summary=torch.empty((sim.batch,20,16),device='cuda')
        self.hints=torch.empty((sim.batch,64),dtype=torch.int32,device='cuda')
        self.matrix=torch.empty((len(sim.pool),ROWS,ROWS//32),dtype=torch.int32,device='cuda')
        source=(HERE/'coach.cu').read_bytes()
        self.build=Kernel(source,b'precompute')
        self.build.launch(len(self.pool),320,self.pool,self.matrix)
        self.truth=Kernel(source,b'truth')

    def baseline(self,public,summary):
        z=self.suit(summary)
        pooled=torch.cat([z.sum(1)*.125,z.amax(1)],1)
        return public.detach()+self.board(pooled).flatten().float()

    @torch.no_grad()
    def observe(self,public):
        self.truth.launch(len(public),320,self.pool,self.states,self.matrix,self.summary,self.hints)
        x=self.summary.bfloat16()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            v=self.baseline(public,x)
        return v,x,self.hints

    def objectives(self,z,mask,public,target,summary,hints,aux):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            value=self.baseline(public,summary)
        loss=(value-target).square().mean()
        forecast=loss.new_zeros(())
        if aux:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=self.label(z)
            labels=((hints[:,:,None]>>self.shifts)&1).float()
            bce=F.binary_cross_entropy_with_logits(logits.float(),labels,reduction='none')
            forecast=(bce.mean(2)*mask).sum()/mask.sum().clamp(min=1)
        return loss,forecast
