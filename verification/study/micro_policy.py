"""Compare complete public policies on exact, small, weighted distributions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
from decider import parameters
from prefix import Pipe,solver
from run import BASE,sha
from micro import Beliefs,SPECS,TooLarge

POLICIES=['optimal_uniform','optimal_local','deep','match','stock','late12500u50d','array4v48r0']


class Client(Pipe):
    def __init__(self,exe,cfg):
        env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
        env.update(cfg)
        self.child=subprocess.Popen([str(exe),str(solver.NET),'--session'],env=env,
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE)


def tile(j,n,t):
    # All z and pile counts here can be read straight off the public
    # stack heights. Adjacent nonempty stacks are separated by 16 units.
    return (8+16*j,24,n,t)


def public_move(client,top,length,kinds,bar,history,mind,seed):
    live=[j for j,n in enumerate(length)if n]
    pieces=[solver.Tile(*tile(j,length[j],top[j]),length[j]-1 or -1)for j in live]
    taken=Counter(t for *_,t in history)
    removed=[3*(taken[t]//3)for t in range(kinds)]
    view=solver.Situation(pieces,list(bar),kinds,cleared=removed,past=list(history),hidden=0,mind=list(mind))
    reply=solver.decide(view,seconds=0,threads=1,rollouts=240,most=1,seed=seed+len(history),session=client)
    if not reply.line:return None,()
    assert len(reply.line)==1 and 0<=reply.line[0]<len(live),reply.line
    return live[reply.line[0]],tuple(reply.mind)


def run_policy(game,policy,client,seed):
    # Checkpoints retain the action and its feedback, never a deck index.
    checksum=hashlib.sha256()
    profile=Counter()
    tree={}
    score=0
    stopped=0
    regret=[Counter(),Counter()]
    kind=game.k
    start_history=tuple((8+16*j,64,1,t) for j,t in enumerate(game.past))

    def walk(pos,mask,counts,bar,history,mind,path):
        nonlocal score,stopped
        assert sum(counts)==len(history) and sorted(bar)==sorted(t for *_,t in history if counts[t]<3)
        assert all(c<=3 for c in counts)
        top=tuple(-1 if a==n else next(t for t,s in game.match[j][a].items()if s&mask)
                  for j,(a,n)in enumerate(zip(pos,game.length)))
        length=tuple(n-a for a,n in zip(pos,game.length))
        if sum(c<3 for c in counts)<=3:
            score|=mask
            return
        possible={j:(p,c,arms)for j,p,c,arms in game.choices(pos,mask,counts)}
        if not possible:return
        # All members of this information set have this exact same history.
        stage=len(history)-len(game.past)
        profile[stage]+=1
        key=path+(top,)
        assert key not in tree
        if policy in ('optimal_uniform','optimal_local'):
            z=int(policy=='optimal_local')
            chosen=max(possible,key=lambda j:game.q(*possible[j])[z])
        elif policy=='deep':
            chosen=max(possible,key=lambda j:(counts[top[j]]==2,length[j],counts[top[j]],-j))
        elif policy=='match':
            chosen=max(possible,key=lambda j:(counts[top[j]],length[j],-j))
        else:
            chosen,mind=public_move(client,top,length,kind,bar,history,mind,seed)
        tree[key]=chosen
        checksum.update(bytes((stage,255 if chosen is None else chosen,*length,*(x+1 for x in top))))
        best=game.opt(pos,mask,counts)
        if chosen is None:
            stopped+=mask.bit_count()
            for z in range(2):regret[z][stage]+=best[z]
            return
        assert chosen in possible,(game.name,policy,bar,length,top,chosen)
        p,c,arms=possible[chosen]
        gain=game.q(p,c,arms)
        for z in range(2):
            assert best[z]>=gain[z]
            regret[z][stage]+=best[z]-gain[z]
        if sum(u<3 for u in c)<=3:
            score|=mask
            return
        face=top[chosen]
        newbar=tuple(solver.push(list(bar),face))
        newhist=history+(tile(chosen,length[chosen],face),)
        for u in arms:walk(p,u,c,newbar,newhist,mind,key)

    walk(game.start,game.all,game.initial,game.past,start_history,(),())
    assert score&~game.solvable==0
    measured=game.mass(score)
    optimal=game.opt(game.start,game.all,game.initial)
    for z in range(2):assert sum(regret[z].values())==optimal[z]-measured[z]
    if policy.startswith('optimal_'):
        z=int(policy=='optimal_local')
        assert measured[z]==optimal[z]
    # Execute the policy independently on every single deck, with
    # immediate triple removal and a fixed safe suffix after <=3 kinds.
    for i,w in enumerate(game.decks):
        pos=[0]*len(w)
        tray=list(game.past)
        path=()
        picked=Counter(tray)
        ok=False
        while True:
            top=tuple(stack[a] if a<len(stack)else -1 for a,stack in zip(pos,w))
            if max(top)<0:
                assert not tray
                ok=True
                break
            path+=(top,)
            if kind-sum(n==3 for n in picked.values())<=3:
                j=next(j for j,t in enumerate(top)if t>=0)
            elif path in tree:
                j=tree[path]
                if j is None:break
            else:
                assert len(tray)==6 and all(t<0 or tray.count(t)<2 for t in top)
                break
            t=top[j]
            assert t>=0
            pos[j]+=1
            tray.append(t)
            picked[t]+=1
            if tray.count(t)==3:tray=[x for x in tray if x!=t]
            assert len(tray)<7 and picked[t]<=3
        assert ok==bool(score&(1<<i)),(policy,i)
    first=tuple(w[0]for w in game.decks[0])
    return dict(policy=policy,won=measured,query_nodes=sum(profile.values()),first=tree.get((first,)),
                stopped=stopped,nodes=dict(profile),loss_by_depth=list(map(dict,regret)),
                signature=checksum.hexdigest())


def one(spec,args):
    game=Beliefs(spec,args.limit)
    file=args.out/(spec+'.json')
    try:
        result=game.inspect()
        result['spec']=SPECS[spec]
        result['actions']=[]
        for arm in args.policy:
            if arm in ('deep','match','optimal_uniform','optimal_local'):
                r=run_policy(game,arm,None,args.seed)
            else:
                with Client(args.exe,parameters(arm))as c:
                    r=run_policy(game,arm,c,args.seed)
            result['actions'].append(r)
            print(spec,arm,r['won'],r['first'],r['query_nodes'],r['stopped'],flush=True)
    except TooLarge:
        result=dict(unknown=True,spec=SPECS[spec],limit=args.limit)
        print(spec,'unknown',flush=True)
    finally:
        game.free()
        gc.collect()
    with file.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    return sha(file)


def main(a):
    assert a.cases and len(set(a.cases))==len(a.cases)and set(a.cases)<=set(SPECS)
    assert set(a.policy)<=set(POLICIES) and a.jobs in range(1,17)
    settings={arm:parameters(arm)for arm in a.policy if arm in POLICIES[4:]}
    m=a.exe.with_suffix('.json')
    assert sha(a.exe)==json.loads(m.read_text())['exe']
    paths=[v for params in settings.values() for v in params.values() if v.endswith('.bin')]
    here=Path(__file__).parent
    cfg=dict(cases=a.cases,policies=a.policy,seed=a.seed,limit=a.limit,jobs=a.jobs,
             files={n:sha(here/n)for n in ['micro.py','micro_policy.py','micro_build.py','decider.py','prefix.py']},
             model=sha(solver.NET),exe=sha(a.exe),build=sha(m),settings=settings,
             weights={s:sha(s)for s in sorted(set(paths))})
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/'parameters.json').write_text(json.dumps(cfg,indent=2)+'\n')
    with ThreadPoolExecutor(a.jobs)as pool:
        checks=list(pool.map(lambda s:one(s,a),a.cases))
    assert sha(a.exe)==cfg['exe']
    (a.out/'hashes.json').write_text(json.dumps(dict(zip(a.cases,checks)),indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--exe',type=Path,default=BASE/'mini78'/'small.exe')
    cli.add_argument('--limit',type=int,default=600000)
    cli.add_argument('--seed',type=int,default=38755597)
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--cases',nargs='+',default=list(SPECS))
    cli.add_argument('--policy',nargs='+',default=POLICIES)
    main(cli.parse_args())
