"""A small exact expectation check, independent of all game simulators.

A path chooses one of two colors and survives a color-dependent coin toss.
All later steps have to choose the same color. We can write down the exact
success rate, checkpoint objective and all their logit derivatives. Enumerate
every action and resampling outcome of a small particle group and compare
the tensor implementation with those values, including extinction.
"""
from itertools import product
import math
import torch
from split_weights import parents,compute

PROB=(2/5,3/7,1/4)
SAFE=(1/3,4/5)
BONUS=.25


def p(x,prob):
    return prob if x else 1-prob


def closed(stages,progress):
    # Differentiate the ordinary, single-trajectory objective analytically.
    gain=total=0.
    grad=[0.]*stages
    for x in (0,1):
        mass=SAFE[x]
        for t in range(stages):
            mass*=p(x,PROB[t])
            if t+1==stages:gain+=mass
            reward=mass*(1 if t+1==stages else progress/(stages-1))
            total+=reward
            for j in range(t+1):
                grad[j]+=reward*(x-PROB[j])
    return gain,total,grad


def first(k):
    for values in product(product((0,1),repeat=2),repeat=k):
        choices,success=zip(*values)
        mass=math.prod(p(x,PROB[0])*p(s,SAFE[x]) for x,s in values)
        yield choices,success,mass


def enumerate_tree(stages,k,branch):
    def visit(history,weight,color,live):
        t=len(history)
        if t==stages:
            yield weight,history
            return
        if t:
            options=[]
            for action in product((0,1),repeat=k):
                ok=tuple(a and y==x for a,y,x in zip(live,action,color))
                options.append((action,ok,math.prod(p(y,PROB[t]) for y in action)))
        else:options=first(k)
        for action,ok,probability in options:
            colors=color if t else action
            survivors=[j for j,v in enumerate(ok) if v]
            m=len(survivors) if branch and t+1<stages else 0
            for start in range(m or 1):
                pos=start
                local=[]
                for j,alive in enumerate(ok):
                    if alive or not m:local.append(j)
                    else:
                        local.append(survivors[pos%len(survivors)])
                        pos+=1
                state=[live,ok,local,[y-PROB[t] for y in action],start]
                yield from visit(history+[state],weight*probability/(m or 1),
                                 [colors[j]for j in local],[ok[j]for j in local])
    yield from visit([],1.,None,[True]*k)


def counts(k):
    # All masks, including non-contiguous survivors.
    alive=torch.tensor(list(product((False,True),repeat=k)))
    m=alive.sum(1).clamp_min(1)
    copies=torch.zeros_like(alive,dtype=torch.long)
    lanes=torch.arange(k)
    for seed in range(k):
        assigned=parents(alive,torch.full_like(m,seed))
        assert torch.equal(assigned[alive],lanes.expand_as(alive)[alive])
        valid=(seed<m)&alive.any(1)
        assert alive.gather(1,assigned)[valid].all()
        copies+=((assigned[:,None,:]==lanes[None,:,None])&valid[:,None,None]).sum(2)
    assert torch.equal(copies,k*alive.long())
    return len(m)


def check(stages,k,branch):
    w,data=zip(*enumerate_tree(stages,k,branch))
    prob=torch.tensor(w,dtype=torch.float64)
    assert abs(float(prob.sum())-1)<1e-12
    active,passed,edges,score,stamp=[
        torch.tensor([[event[t][j] for event in data] for t in range(stages)],dtype=dtype)
        for j,dtype in enumerate((torch.bool,torch.bool,torch.long,torch.float64,torch.long))]
    if branch:
        for t in range(stages-1):
            actual=parents(passed[t],stamp[t])
            assert torch.equal(actual,edges[t])
            edges[t]=actual
    for bonus in (0.,BONUS):
        length=torch.full((len(w),),stages,dtype=torch.long)
        ret,adv,wins,total=compute(active,passed,edges,length,1,bonus,branch)
        expected,objective,gradient=closed(stages,bonus)
        assert torch.all((ret>=0)&(ret<=1+bonus+1e-6))
        assert not (adv[~active]!=0).any()
        def mean(x):return float((x*prob).sum())
        scores=[mean((score[t]*adv[t]).mean(1))for t in range(stages)]
        errors=[mean(wins)-expected,mean(total)-objective,mean(ret[0].mean(1))-objective]
        errors.extend(x-y for x,y in zip(gradient,scores))
        if max(map(abs,errors))>=1e-6:raise ValueError((stages,k,branch,bonus,errors))
    return len(w)


def main():
    torch.set_num_threads(1)
    print('parent masks',sum(counts(k) for k in range(2,12)))
    paths=0
    for s,k in ((2,2),(2,3),(3,2),(3,3)):
        for branch in (False,True):
            n=check(s,k,branch)
            print('stages',s,'replicas',k,'resample',branch,'weighted paths',n,flush=True)
            paths+=n
    print('verified',paths,'outcomes with and without checkpoint credit')


if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    main()
