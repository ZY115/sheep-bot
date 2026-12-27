"""Compare actions selected by the exported C++ player and the CUDA policy
on synthetic public views. The judge can only advance the simulation with
the selected move. Cases and original hidden symbols never enter the export.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from ppo import Player,Arena,Simulator
from paired_returns import lift


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@torch.no_grad()
def check(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    p=torch.load(args.player,weights_only=True,map_location='cuda')
    flavor=dict(capacity='shield' in p,supply='supply' in p)
    assert sum(flavor.values())<=1
    tactical=any(flavor.values())
    if p['first.weight'].shape[1]==256:
        assert flavor['capacity'] and not args.router
        flavor['district']=True
    else:assert p['first.weight'].shape[1]==(224 if tactical else 192)
    player=Player(context='fuse.weight' in p,side=True,tactical=tactical,**flavor).cuda().eval()
    player.load_state_dict(p)
    columns=player.first.in_features
    extra=[]
    if args.router and not args.partner:raise ValueError('Routing requires --partner')
    if args.partner:
        from mixer import Mix
        secondary=Player(side=True).cuda()
        secondary.load_state_dict(torch.load(args.partner,weights_only=True,map_location='cuda'))
        if args.router:
            trained=torch.load(args.router,weights_only=True,map_location='cuda')
            player=Mix(player,secondary,float(trained['limit'].item())).cuda().eval()
            player.router.load_state_dict(trained)
            extra=[f.with_suffix('.bin') for f in (args.partner,args.router)]
        else:
            from partnership import Partnership
            player=Partnership(player,secondary,'primary',0.).cuda().eval()
            extra=[args.partner.with_suffix('.bin'),'--fixed']
    sim=Simulator(args.decks,args.games,sky=True,relaxed=True,tactical=tactical,**flavor,
                  limit=args.games,quadrants=args.quadrants)
    assert len(sim.pool)==args.games
    lift(sim,args.height)
    env=Arena(sim,player)
    cases=torch.arange(args.games,device='cuda',dtype=torch.int32)
    ended=torch.zeros(args.games,device='cuda',dtype=torch.bool)
    wins=0
    errors=torch.zeros((),device='cuda')
    stored=0;steps=0
    indexes=[];reference=[]
    with TemporaryDirectory(dir=args.decks.parent) as folder:
        inputs=Path(folder)/'actions'
        actual=Path(folder)/'cpp'
        with inputs.open('wb') as f:
            for k in range(286):
                sim.step(env.prev,cases,env.obs,env.mask,env.status)
                live=env.mask.bool()
                sim.restore(env.obs,live)
                logits,_=player(env.obs,live)
                env.prev.copy_(logits.argmax(1))
                errors+=(env.status[:,3]!=0).sum()+(env.status[:,2]>64).sum()
                wins+=((env.status[:,0]>0)&(~ended)).sum()
                ended|=env.status[:,0]!=0
                steps+=(~ended).sum()
                if k%args.stride:continue
                chosen=(~ended)&(env.status[:,2]>1)
                n=env.status[chosen,2].int().cpu().numpy()
                keep=live&chosen[:,None]
                values=env.obs[keep].cpu().numpy()
                if flavor['capacity']:assert np.all((values[:,219]==1)|(values[:,219]==0))
                ref=logits[keep].cpu().numpy()
                start=0
                for size in n:
                    indexes.append((stored,stored+int(size)));stored+=int(size)
                    f.write(int(size).to_bytes(4,'little'))
                    f.write(values[start:start+size].tobytes())
                    start+=size
                assert start==len(values)
                reference.append(ref)
        assert stored>0 and ended.all() and not errors
        subprocess.run([args.exe,args.player.with_suffix('.bin'),inputs,actual,*extra],check=True)
        data=np.fromfile(actual,dtype='<f4')
        ref=np.concatenate(reference)
        assert len(data)==len(ref)==stored and np.isfinite(data).all() and np.isfinite(ref).all()
        delta=np.abs(data-ref)
        gaps=[];different=0
        for start,stop in indexes:
            a=ref[start:stop];b=data[start:stop]
            gaps.append(float(a.max()-a[b.argmax()]))
            different+=int(a.argmax()!=b.argmax())
        stats=dict(games=args.games,sensor=args.quadrants,stride=args.stride,wins=int(wins),steps=int(steps),
                   columns=columns,**flavor,
                   states=len(indexes),actions=stored,changed=different,max_gap=max(gaps),
                   max_error=float(delta.max()),p99_error=float(np.quantile(delta,.99)),
                   source=digest(inputs),weights=digest(args.player.with_suffix('.bin')),
                   decks=digest(args.decks),height=digest(args.height),exe=digest(args.exe))
        if extra:stats.update(partner=digest(extra[0]),router=digest(extra[1]) if args.router else 'fixed')
        print(json.dumps(stats),flush=True)
        assert max(gaps)<.0005 and delta.max()<.001
        if args.output:
            with args.output.open('x') as f:json.dump(stats,f,indent=2);f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('player',type=Path)
    p.add_argument('--partner',type=Path)
    p.add_argument('--router',type=Path)
    p.add_argument('--exe',type=Path,default=Path('out/study/space-score.exe'))
    p.add_argument('--decks',type=Path,default=Path('out/study/scope-data.bin'))
    p.add_argument('--height',type=Path,default=Path('out/study/hs1/height-24.pt'))
    p.add_argument('--quadrants',type=int,default=0)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--games',type=int,default=384)
    p.add_argument('--output',type=Path)
    check(p.parse_args())
