"""Train the second policy on the states left by a fixed greedy opening.

A complete simulator state is used only to reset an episode. The actors still
see the same public inputs. Early terminal boards are counted separately and
never restarted and presented as surviving boards. Validation during training
is conditional on survival. Whole-game comparisons use the independent C++ run.
"""
from copy import copy
import hashlib
import json
import torch
from cuda import Kernel
from mirror import read,sha
from paired_returns import graph
from partnership import Partnership
from ppo import Arena


def fingerprint(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def prefixes(sim,pool,policy,turn,resumer):
    env=copy(sim)
    env.pool=pool
    b=env.batch
    env.states=torch.zeros_like(sim.states)
    env.states[:,0]=-1
    a=Arena(env,policy)
    ids=torch.arange(b,dtype=torch.int32,device='cuda')%len(pool)
    ended=torch.zeros_like(ids,dtype=torch.bool)
    errors=torch.zeros_like(ended)

    def step():
        env.step(a.prev,ids,a.obs,a.mask,a.status)
        ended.logical_or_(a.status[:,0]!=0)
        errors.logical_or_((a.status[:,3]!=0)|(a.status[:,2]>64))
        legal=a.mask.bool()
        env.restore(a.obs,legal)
        a.prev.copy_(policy(a.obs,legal)[0].argmax(1))
    g,_=graph(step)
    table=torch.empty((len(pool),320),device='cuda',dtype=torch.int32)
    alive=torch.empty(len(pool),device='cuda',dtype=torch.bool)
    # Cross-check every live prefix, including the lifted features and the
    # physical action map, against a standalone reset through the new kernel.
    other=copy(env)
    other.launch=resumer.launch
    other.starting={pool.data_ptr():table}
    other.states=torch.zeros_like(env.states)
    back=Arena(other,policy)
    offset=torch.arange(b,dtype=torch.int32,device='cuda')
    for i in range(0,len(pool),b):
        n=min(b,len(pool)-i)
        # Pad the final group with an ID in the same initialized block.
        ids.copy_(offset.clamp_max(n-1)+i)
        ended.zero_()
        errors.zero_()
        env.states[:,0]=-1
        # The first call observes the initial state without consuming a tile.
        for _ in range(turn+1):g.replay()
        if errors.any().item():raise AssertionError(f'Illegal prefix at block {i}')
        alive[i:i+n].copy_(~ended[:n])
        table[i:i+n].copy_(env.states[:n,:320])
        other.states[:,0]=-1
        other.step(back.prev,ids,back.obs,back.mask,back.status)
        other.restore(back.obs,back.mask.bool())
        mismatch=((a.mask!=back.mask).any(1)|(a.obs!=back.obs).flatten(1).any(1)
                  |(env.states!=other.states).any(1)|(back.status[:,3]!=0)
                  |(back.status[:,0]!=0)|(a.status[:,2]!=back.status[:,2]))
        if (mismatch&~ended).any().item():
            bad=(mismatch&~ended).nonzero().flatten()
            changed=(a.obs[bad]!=back.obs[bad]).nonzero()
            cols=changed[:,2].unique().tolist()
            err=(a.obs[bad]-back.obs[bad]).abs().amax().item()
            print('diagnostics',dict(block=i,rows=bad.tolist()[:20],columns=cols,
                  changed=len(changed),maximum=err,mask=torch.equal(a.mask[bad],back.mask[bad]),
                  physical=torch.equal(env.states[bad],other.states[bad])),flush=True)
            raise AssertionError('Public handoff failed replay checks')
    if not alive.any().item():raise ValueError('No survivors at the chosen boundary')
    start=table[alive].contiguous()
    rows=pool[alive].contiguous()
    assert torch.equal(start[:,0],torch.where(alive)[0])
    assert torch.equal(start[:,1],rows[:,0]-turn)
    assert (start[:,8:28].sum(1)==turn).all().item()
    assert (start[:,32:320].sum(1)==turn).all().item()
    info=dict(total=len(pool),survived=len(rows),earlier=len(pool)-len(rows),
              reset_checks=len(rows),original_states=fingerprint(start))
    start[:,0]=torch.arange(len(rows),device='cuda',dtype=torch.int32)
    info['reset_table']=fingerprint(start)
    return rows,start,info


@torch.no_grad()
def attach(sim,validation,args):
    # A fixed sensor keeps the same observations after the surviving games
    # are renumbered. Sensor 16 depends on the original pool index.
    if args.quadrants not in range(16):
        raise ValueError('Handoff requires a constant view across reindexing')
    if not (args.team and args.opening and args.opening_partner and 1<=args.handoff<286
            and sim.dim==224 and args.capacity and args.tactical
            and sim.summary is None and args.check>0):
        raise ValueError('Use two opening files, a positive boundary and a public capacity team')
    source=b'#define LANE_HANDOFF\n'+sim.source
    resumer=Kernel(source)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        policy=Partnership(read(args.opening,True),read(args.opening_partner,False),
                           'partner',0.).cuda().eval().requires_grad_(False)
        train,t0,training=prefixes(sim,sim.pool,policy,args.handoff,resumer)
        val,t1,testing=prefixes(sim,validation,policy,args.handoff,resumer)
    if len(val)<args.check:raise ValueError('Too few surviving test games')
    data=dict(handoff=args.handoff,opening=sha(args.opening),partner=sha(args.opening_partner),
              height=sha(args.height),prefix_kernel=hashlib.sha256(sim.source).hexdigest(),
              resume_kernel=hashlib.sha256(source).hexdigest(),training=training,validation=testing)
    if args.quadrants:data['quadrants']=int(args.quadrants)
    (args.out/'prefixes.json').write_text(json.dumps(data,indent=2)+'\n')
    print('prefixes',training,testing,flush=True)
    sim.pool=train
    sim.starting={train.data_ptr():t0,val.data_ptr():t1}
    sim.launch=resumer.launch
    sim.states[:,0]=-1
    return val
