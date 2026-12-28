"""Public action selection. All resource decisions remain in the synthetic experiment."""
from control import M,U,S,R,STOP,Action,proof,forced
from predict import Critic,key,action,ITEM
from visibility import repair
from collections import Counter


def score(r):
    p=r[24:]
    return (.46*p[0]+.20*p[1]+.06*p[2]+.03*p[3]+.035*p[4]+.025*p[5]
            +.04*p[6]+.05*p[7]+.10*p[15])


def relative(r):
    w=(.65,.14,.04,.04,.03,.02,.08,0.)
    return sum(a*(r[24+i]-r[32+i]) for i,a in enumerate(w))


def depth(r):
    return min(3,int(r[15]+r[18]))


def plain(code):
    return -24<=code<1000


def proposal_order(a,base):
    order=[]
    if base.item is None:order.append(base.pick)
    for candidate in a.options:
        if candidate.tile not in order:order.append(candidate.tile)
    return order


def alternatives(s,estimates):
    # If the slot would hold six distinct types after a tap, no seventh
    # tile can clear it. An active move can still make this a purposeful setup.
    return [k for k,r in estimates.items() if plain(k) and not r[22]]


class Player:
    def __init__(self,cfg):
        self.net=Critic(cfg.library,cfg.weights)

    def decide(self,cfg,s,stock,used,steps,a,base,log):
        if base.item==STOP:return base
        if proof(s,stock) and cfg.mode!='shadow':
            log['proven']+=1
            return Action(STOP)
        n=len(s.bar)
        if n<3 or s.kinds>24 or len(s.tiles)>56:return base
        if a.options and a.options[0].route_moves>=0:return base
        if n==6 and a.options and len(a.options)<2:return base
        if n==6 and base.item in (M,U,S) and len(stock-{R})<2:return base
        original=key(base)
        gate=cfg.protect if cfg.mode not in ('full','shadow') else 0
        if n==5 and len(set(s.bar))==5 and not stock&{M,U,R}:gate=0
        estimates=self.net.estimate(repair(s,area=1),stock,proposal_order(a,base),
                                    first=original,protect=gate,delay=cfg.delay)
        if original not in estimates:return base
        log['roots']+=1
        log['arms']+=len(estimates)
        log['joint']+=int(any(plain(i) for i in estimates) and any(not plain(i) for i in estimates))
        if cfg.mode=='shadow':return base
        r=estimates[original]
        value={k:score(v) for k,v in estimates.items()}
        if self.net.paired:
            value={k:relative(v) for k,v in estimates.items()}
            value[original]=0.
        old=value[original]
        safe=alternatives(s,estimates)
        if base.item is None and r[22] and not stock&{M,U,R}:
            if safe:return action(max(safe,key=value.get))
            if S in stock:return Action(S)
        # Reconsider a greedy hit only when a different first action protects
        # more groups under the same blocker assumptions. Keep the next exit.
        picks=[k for k in safe if depth(estimates[k])>=max(1,depth(r))]
        delay=[k for k in picks if not estimates[k][18] and depth(estimates[k])>depth(r)
               and not estimates[k][17] and estimates[k][10]>0]
        if cfg.delay and r[18] and n<6 and depth(r)<3 and not r[17] and delay:
            best=max(delay,key=lambda k:(depth(estimates[k]),value[k]))
            if value[best]+cfg.delay_tolerance>=old:
                log['delay']+=1
                return action(best)
        if base.item==R:
            if not cfg.life:return base
            best=max((k for k in estimates if k>=1000),key=value.get)
            return action(best) if value[best]>old+cfg.life_margin else base
        visible=int(r[7])
        if cfg.mode=='full':
            best=max(estimates,key=value.get)
            return action(best) if value[best]>old+cfg.margin else base
        # At five, retaining a pair after a move and waiting for a blind hit
        # compete with using the resource immediately.
        choice=original
        if M in stock and cfg.early<=n<6 and visible==0 and not r[9] and ITEM[M] in estimates:
            choice=ITEM[M]
        if cfg.mode=='basic':return action(choice)
        # Exclude speculative interference in a known multi-group sequence.
        if visible>=cfg.protect:return action(choice)
        if not visible and not r[9] and cfg.probe and base.item is None and n<6:
            probes=[k for k in safe if estimates[k][19] and not estimates[k][21]]
            if probes:
                best=max(probes,key=value.get)
                if value[best]+cfg.probe_bonus>value[choice]+(0 if plain(choice) else cfg.resource_margin):
                    choice=best
        if cfg.mode=='tactic':return action(choice)
        candidates=[choice]
        for k,v in estimates.items():
            if k==choice:continue
            if not plain(k):
                if visible:continue
                if k==ITEM[M] and n<cfg.move_min:continue
                if k==ITEM[S] and (M in stock or n<cfg.wash_min):continue
                if k==ITEM[U] and n<cfg.undo_min:continue
                if k>=1000:continue
            else:
                if k not in safe or (visible>0 and depth(v)<visible):continue
                if cfg.mode=='items' and k!=original:continue
                if cfg.mode=='protected' and k!=original and not v[19] and not v[23] and depth(v)<=depth(r):continue
            candidates.append(k)
        best=choice
        top=value[choice]
        for k in candidates[1:]:
            margin=cfg.margin if plain(k) and plain(choice) else cfg.resource_margin
            if k==ITEM[U]:margin+=cfg.undo_cost
            if k==ITEM[S] and n<6:margin+=cfg.wash_cost
            if value[k]-margin>top:
                top=value[k]-margin;best=k
        return action(best)

    def choose(self,cfg,s,stock,used,steps,a,base,log):
        result=self.decide(cfg,s,stock,used,steps,a,base,log)
        if result!=base:
            if result.item is None and result.pick>=0 and s.tiles[result.pick].pile>0:log['probe']+=1
            if result.item in (U,S,M) and len(s.bar)<6:log['early']+=1
        return result


def arguments(p):
    p.add_argument('--library',default='player3')
    p.add_argument('--weights',default='earlynet')
    p.add_argument('--delay',action='store_true')
    p.add_argument('--probe',action='store_true')
    p.add_argument('--life',action='store_true')
    p.add_argument('--margin',type=float,default=.045)
    p.add_argument('--life-margin',type=float,default=.025)
    p.add_argument('--resource-margin',type=float,default=.025)
    p.add_argument('--probe-bonus',type=float,default=.025)
    p.add_argument('--wash-cost',type=float,default=.015)
    p.add_argument('--undo-cost',type=float,default=.035)
    p.add_argument('--delay-tolerance',type=float,default=.12)
    p.add_argument('--early',type=int,default=5)
    p.add_argument('--protect',type=int,default=2)
    p.add_argument('--move-min',type=int,default=3)
    p.add_argument('--wash-min',type=int,default=4)
    p.add_argument('--undo-min',type=int,default=4)
