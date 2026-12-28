"""Same-day position transfer. No earlier labels, reports, hidden layouts or solver state."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import fsum
from evidence import before_change, read_recent, read_state, save, digest, HERE
from prequential import Expert, Point, frame, scores
from theory import mix


def cells(x,y,u,v):
    if abs(x-u)>=8 or abs(y-v)>=8:return 0
    row = (1<<min(8,u-x+8))-(1<<max(0,u-x))
    return sum(row<<(8*i) for i in range(max(0,v-y),min(8,v-y+8)))


def footprint(s):
    assert not s['past']
    return tuple(sorted((t['x'],t['y']) for t in s['tiles'] if t['lit'] and t['x']<1000))


def indices(shape):
    """Map immutable coordinates/depth to (coordinate, occurrence), no colors."""
    seq = Counter()
    out = {}
    for x,y,d in sorted(shape):
        seq[x,y]+=1
        out[x,y,seq[x,y]] = d
    return out


def next_attempt(plans):
    loc = set()
    for e in plans:
        old,lit = read_state(e['situation'])
        loc.update(old)
        loc.update(lit)
    return loc


def proposed(plan):
    s = plan['situation']
    pending = []
    prev = Counter((x,y) for x,y,d,k in s['past'])
    for a in plan['answer']['line']:
        if a<0:continue
        if a>=len(s['tiles']) or not s['tiles'][a]['lit']:break
        t = s['tiles'][a]
        x,y = t['x'],t['y']
        if x<1000:pending.append((x,y,prev[x,y]+1))
    return set(pending)


def public_locations(s):
    prior = Counter((x,y) for x,y,d,k in s['past'])
    loc = {}
    active = set()
    for t in sorted(s['tiles'],key=lambda a:-a['z']):
        x,y = t['x'],t['y']
        if x>=1000:continue
        prior[x,y]+=1
        key = x,y,prior[x,y]
        loc[key] = -t['z']
        if t['lit']:active.add(key)
    return loc,active


class Shape:
    def __init__(self,loc):
        self.depth = loc
        self.blocks = {}
        self.piles = set()
        for p,d in loc.items():
            x,y,_ = p
            upper = []
            for q,v in loc.items():
                u,w,_ = q
                if max(abs(x-u),abs(y-w))==1:
                    self.piles.add(p)
                if v<d and abs(x-u)<8 and abs(y-w)<8:
                    upper.append((q,cells(x,y,u,w)))
            self.blocks[p] = upper

    def project(self,gone,actions,lit):
        bright,readable = set(),set()
        for p,above in self.blocks.items():
            if p in gone or p in lit:continue
            area = 0
            changed = False
            for q,mask in above:
                if q in actions:changed = True
                elif q not in gone:area |= mask
            if not changed:continue
            if not area:bright.add(p)
            if area.bit_count()<=38:readable.add(p)
        return bright,readable


def compare(c,guess,truth,known):
    for mode,f in [('all',set()),('unseen',known)]:
        c[mode+'_predicted'] += len(guess-f)
        c[mode+'_actual'] += len(truth-f)
        c[mode+'_matched'] += len((truth&guess)-f)
        c[mode+'_exact'] += int((guess-f)==(truth-f))


def run(plans,donor):
    prior_shape = Shape(indices(donor))
    traces = defaultdict(Counter)
    expert = Expert(15)
    memory = {}
    forecast = []
    for j,plan in enumerate(plans):
        s = plan['situation']
        past,pts = frame(s)
        assert all(memory[p]==k for p,k in past.items())
        # Update the frozen predictor on this observation before committing next-step forecasts.
        fresh = sorted(pts.keys()-memory.keys(),key=lambda p:(p[1],p[0],p[2]))
        batch = [pts[p][0] for p in fresh]
        prior = expert.prior() if j else None
        locs = [expert.location(prior,replace(t,k=-1)) for t in batch] if j else []
        expert.accept(batch,prior,locs)
        for p in fresh:memory[p] = pts[p][0].k
        if j+1==len(plans):break
        actions = proposed(plan)
        if not actions:continue
        loc,lit = public_locations(s)
        assert actions<=lit
        live = Shape(loc)
        plain,_ = live.project(set(past),actions,lit)
        pred,readable = prior_shape.project(set(past),actions,lit)
        merged = pred|(plain-prior_shape.depth.keys())
        guesses = readable-memory.keys()
        old = expert.prior()
        mapping = {p:expert.location(old,Point(p[0],p[1],prior_shape.depth[p],p in prior_shape.piles,-1))[-1]
                   for p in sorted(guesses)}
        avg = mix(list(mapping.values()),[1]*len(mapping)) if mapping else old[-1]
        # Only now consult the following observation. Reject interrupted batches, not wrong predictions.
        later = plans[j+1]['situation']
        after,following = frame(later)
        if past.keys()|actions != after.keys():
            traces['excluded']['interrupted_or_changed']+=1
            continue
        target = {p for p,(t,lit2) in following.items() if lit2}-lit
        novel = following.keys()-memory.keys()
        for label,guess,truth in [('current',plain,target),('earlier',pred,target),
                                  ('combined',merged,target),('readable',guesses,novel)]:
            c = traces[label]
            c['batches']+=1
            compare(c,guess,truth,memory.keys())
            if len(actions)==1:
                c = traces[label+'_single']
                c['batches']+=1
                compare(c,guess,truth,memory.keys())
        for key in sorted(novel):
            t,light = following[key]
            named = set(memory.values())
            forecasts = [old[0],old[1],old[-1],avg,mapping.get(key,old[-1])]
            forecast.append((key in mapping,light,
                 [scores(f,t.k,named,s['bar']) for f in forecasts]))
    return traces,forecast


def summary(traces,forecasts):
    out = {k:dict(sorted(v.items())) for k,v in traces.items()}
    for scope,rows in [('labels',forecasts),('predicted_location',[x for x in forecasts if x[0]]),
                       ('fresh_bright',[x for x in forecasts if x[1]])]:
        result = dict(n=len(rows))
        # avg is one forecast for the entire frame. Address-specific estimates are conditional.
        for name,values in zip(['uniform','balanced','adaptive','mixture','at_address'],
                               zip(*(s for m,l,s in rows))):
            result[name] = [round(fsum(v)/len(rows),7) for v in zip(*values)]
        out[scope] = result
    return out


def main():
    all_traces,all_forecasts = defaultdict(Counter),[]
    collection = defaultdict(set)
    report = dict(sources={p:digest(HERE/p) for p in ['transfer.py','evidence.py','prequential.py','theory.py']})
    for i,events in sorted(read_recent().items()):
        plans = list(before_change(events))
        gate = footprint(plans[0]['situation'])
        donor = collection[gate]
        if donor:
            t,f = run(plans,donor)
            report[i] = {'prior_positions':len(donor)}|summary(t,f)
            print(i,len(donor),report[i]['earlier'],flush=True)
            for k,c in t.items():all_traces[k].update(c)
            all_forecasts.extend(f)
        donor.update(next_attempt(plans))
    report['combined_games'] = summary(all_traces,all_forecasts)
    for k in ['current','earlier','combined','readable','labels']:
        print(k,report['combined_games'][k])
    save('transfer',report)


if __name__=='__main__':
    main()
