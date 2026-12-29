"""Read-only decision replay. No solver calls, phone, contacts or new game.
Run from the project root with python -B verification/replay_field_links.py <folders...>.
Starting snapshots are independent. Unknown timing flags are modeled as
settled, with stream available. This estimates opportunities, never wins or time.
"""
import argparse
from collections import Counter, defaultdict
from itertools import permutations, combinations
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firstlook_kit.guard import SlotGuard
import play
import solver
from vision import Dim, Face, Frame, Grid, near


def proposal(event):
    raw = event["situation"]
    sit = solver.Situation(**{**raw, "tiles": [solver.Tile(**t) for t in raw["tiles"]]})
    content = event["answer"]
    ans = solver.Answer(**{**content, "options": [solver.Option(**o) for o in content["options"]]})
    if not ans.line or not ans.options or not event["grid"]:
        return []
    phone = SimpleNamespace(stream=object(), gentle=False, clock=lambda: 0.)
    p = play.LiveChainPlayer(phone, log=None, home=None, say=lambda _: None)
    p.require_board = True
    p.slot_guard = SlotGuard()
    p.world = SimpleNamespace(bar=list(sit.bar), held=None if sit.held<0 else sit.held,
                              buried=bool(any(sit.out)))
    p.dims = [Dim(**d) for d in event.get("dims",())]
    p.eye.fog = list(sit.fog)
    p.eye.grid = Grid(**event["grid"])
    p.eye.rail, p.eye.bar = (0,1), Face(0,0,1,1)
    fs = [Face(**o) for o in event["faces"]]
    p.frame = Frame(fs, [])
    p.pile_cells = {(t.x,t.y) for t in sit.tiles if t.pile>0}
    guarded = p.slot_guard.advise(sit, ans, ans.line[0])
    group, _, status = p.guarded_line(ans, fs, sit)
    if len(group)<=1:
        return []
    assert status == guarded.status == "keep"
    assert group[0][0] is fs[ans.line[0]]
    assert not any(sit.out) and sit.held<0 and 2 <= len(group) <= 6
    assert not any(near(a,b,1.) for (a,_),(b,_) in combinations(group,2))
    ids = [next(i for i,x in enumerate(fs) if x is face) for face,_ in group]
    assert ids[:len(ans.line)] == ans.line[:len(ids)]
    assert all(t.lit and t.pile<=0 and t.x<1000 and t.kind==fs[i].kind>=0 and
               fs[i].sure and p.eye.cell(fs[i])==(t.x,t.y) for i in ids for t in [sit.tiles[i]])
    assert all(i in {o.tile for o in ans.options} for i in ids[len(ans.line):])
    if len(sit.bar)+len(group)>7:
        assert p.extended_prefix and ids==ans.line[:len(ids)]
    for order in set(permutations(f.kind for f,_ in group)):
        # Covers every subset in every order, since each is a prefix.
        tray=list(sit.bar)
        for k in order:
            assert len(tray)<6 or tray.count(k)==2
            tray=solver.push(tray,k)
            assert len(tray)<=6 and len(set(tray))<6
    return group


def audit_images(folder, events, plans, candidates):
    """Check target regions, not an imaginary outcome after a different move."""
    import cv2
    import numpy as np
    from vision import Eye
    from items import lit_playfield, buttons
    cal = next(e for e in events if e['event']=='calibration')
    eye = Eye()
    eye.cut = tuple(cal['cut'])
    with np.load(folder/'图案模板.npz',allow_pickle=False) as archive:
        eye.album.kinds = list(archive['rgb'])
        eye.album.count = list(archive['count'])
        eye.album.whole = list(archive['whole'])
    images = [r for r in map(json.loads,(folder/'log.jsonl').read_text().splitlines())
              if 'image' in r and 'clicks' in r]
    # Decisions that went to item review or stopped before press have
    # no tile image. Only pair records by step and unambiguous ordinal.
    rows=defaultdict(list)
    steps=Counter(e['step'] for e in plans.values())
    for row in images:
        rows[row['step']].append(row)
    paired={step:iter(records) for step,records in rows.items() if steps[step]==len(records)}
    passed=set()
    stats=Counter()
    for decision,e in plans.items():
        if e['step'] not in paired:
            if decision in candidates:
                stats['missing_image_groups']+=1
            continue
        r=next(paired[e['step']])
        if decision not in candidates:
            continue
        assert r['step']==e['step']
        assert Path(r['image']).name==r['image'] and r['image'].endswith('.jpg')
        raw=cv2.imread(str(folder/r['image']))
        assert raw is not None
        img=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        assert list(img.shape)==e['image_shape']
        eye.grid=Grid(**e['grid'])
        eye._names.clear()
        good=bool(lit_playfield(img) and buttons(img))
        for f,_ in candidates[decision]:
            stats['proposed_tiles']+=1
            kind=eye._name(img,f)
            if kind==f.kind and f.sure and eye.clean(img,f):
                stats['matching_tiles']+=1
            else:
                stats['other_kind' if kind!=f.kind else 'uncertain' if not f.sure else 'edge']+=1
                good=False
            roi=play.Player.inside(f)
            old=img[roi].copy()
            img[roi]=0
            assert not play.Player.still(old,img[roi],part=.04)
            stats['blocked_corrupt_regions']+=1
            img[roi]=old
        stats['matching_groups' if good else 'recheck_groups']+=1
        if good:
            passed.add(decision)
    return dict(stats), passed


def historical_merges(sent, candidates, approved_ids):
    """Count only disjoint, full decisions. No extrapolation from altered picks.

    Require a passing image, identical subsequent accepted targets, no dropped
    taps and complete decisions on both ends. Count the original gaps, not
    hypothetical savings. A different click cadence can change later frames.
    """
    starts = {i for i, current in enumerate(sent) if i == 0 or
              sent[i-1]['decision'] != current['decision']}
    stats = Counter()
    gaps = []
    end = 0
    for i in sorted(starts):
        d = sent[i]['decision']
        if i < end or d not in approved_ids:
            continue
        stop = i + len(candidates[d])
        if stop != len(sent) and stop not in starts:
            continue
        between = [j for j in range(i+1, stop) if j in starts]
        if not between:
            continue
        end = stop
        stats['groups'] += 1
        stats['tiles'] += stop-i
        gaps.extend(sent[j]['elapsed_ms'] - sent[j-1]['elapsed_ms'] for j in between)
    return dict(stats, boundaries=len(gaps), historical_gap_seconds=round(sum(gaps)/1000, 3))



def field_intervals(events, sent, seen, plans):
    """Wall time between consecutive sent events. Count every gap exactly once.

    'after_answer' is an overlapping diagnostic within 'preparation'. It
    includes non-search overhead, not only idle time. Never add it twice.
    """
    from field_policy import fifth_base, safe_bridge
    observed = {e["decision"]:e for e in seen}
    answered = {e["decision"]:e for e in events if e["event"]=="answer"}
    aggregate = defaultdict(Counter)
    possible = Counter()
    for a,b in zip(sent, sent[1:]):
        first, last = a["decision"], b["decision"]
        lo, hi = a["elapsed_ms"], b["elapsed_ms"]
        if first == last:
            aggregate["within"].update(count=1, elapsed=hi-lo)
            continue
        plan, obs = plans[last], observed[first]
        finish, ready = obs["elapsed_ms"], plan["elapsed_ms"]
        assert lo <= finish <= ready <= hi
        reason = plan.get("check_for","other")
        row = aggregate[reason]
        row.update(count=1, elapsed=hi-lo, observing=finish-lo, preparation=ready-finish, dispatch=hi-ready)
        if last in answered:
            row["after_answer"] += max(0., ready-max(finish,answered[last]["elapsed_ms"]))
        # Historical single-tap evidence only. The original video and actual
        # tray still have veto power. Do not infer a live permission here.
        if reason != "5" or last!=first+1 or len(obs["clicked"])!=1 or obs["verdict"]!="看清":
            continue
        s, prior = plan["situation"], plans[first]
        if prior.get("check_for") != "triple" or not plan["answer"]["line"]:
            continue
        old = fifth_base([(0,a["face"]["kind"],prior["situation"]["bar"])],s["bar"])
        index = plan["answer"]["line"][0]
        if not 0<=index<len(plan["faces"]) or not safe_bridge(old,s["bar"],b["face"]["kind"]):
            continue
        tile = s["tiles"][index]
        if (tile["lit"] and tile["kind"]==b["face"]["kind"] and tile["pile"]<=0
                and not any(s["out"]) and s["held"]<0 and len(plan["faces"])>4
                and all(f["sure"] and f["kind"]>=0 for f in plan["faces"])
                and near(Face(**plan["faces"][index]), Face(**b["face"]), .06)):
            possible.update(count=1)
    if sent:
        assert abs(sum(v["elapsed"] for v in aggregate.values())-
                   (sent[-1]["elapsed_ms"]-sent[0]["elapsed_ms"])) < .01
    timings = [e for e in events if e["event"]=="decision_timing"]
    return dict(seconds={k:{key:round(v/1000,3) if key!="count" else v for key,v in row.items()}
                         for k,row in aggregate.items()}, fifth_candidates=possible["count"],
                timings=len(timings), early_trays=sum(e["event"]=="tray_seated" for e in events), sent_fifths=sum(e.get("fifth_sent",False)
                    for e in sent), confirmation_seconds=round(sum(e["confirm_ms"] for e in timings)/1000,3),
                concurrent=sum(bool(e.get("pipeline")) for e in timings),
                residual_plan_seconds=round(sum(e.get("remaining_plan_ms",0.) for e in timings)/1000,3),
                residual_solver_seconds=round(sum(e.get("remaining_solver_ms",0.) for e in timings)/1000,3))



def seat_samples(path, events, sent, plans):
    """Trace evidence only. Recorded x and kind cannot certify y, focus or visibility."""
    from bisect import bisect_left
    tape = path/"录像.jsonl"
    row = next((e for e in events if e["event"]=="calibration"),None)
    if not tape.exists() or not row or not row.get("rail") or not row.get("bar"):
        return {}
    pitch, left = row["rail"][1], row["bar"]["x"]
    rows = sorted((e["t"],e["bar"]) for e in map(json.loads,tape.read_text().splitlines()) if "bar" in e)
    times = [t for t,_ in rows]
    waits = defaultdict(list)
    for a,b in zip(sent,sent[1:]):
        if a["decision"]+1 != b["decision"]:
            continue
        plan = plans[b["decision"]]
        category = plan.get("check_for")
        if category not in ("5","6"):
            continue
        expected = plan["situation"]["bar"]
        if len(expected) != int(category):
            continue
        match = False
        for j in range(bisect_left(times,a["t"]),bisect_left(times,plan["t"])):
            t, bar = rows[j]
            valid = ([k for x,k in bar]==expected and
                     all(abs(x-left-i*pitch)<=.1*pitch for i,(x,_) in enumerate(bar)))
            if valid and match and t>times[j-1]:
                waits[category].append(plan["t"]-t)
                break
            match = valid
    return {k:dict(pairs=len(v), median_ms=round(median(v)*1000),
                   recorded_seconds=round(sum(v),3)) for k,v in waits.items()}




def inspect(path, shots=False):
    events = [json.loads(x) for x in (path/"对局.jsonl").read_text().splitlines()]
    assert events[-1]["event"]=="end"
    plans, sent, seen, approved = {}, [], [], []
    spans, by_type = Counter(), defaultdict(list)
    for e in events:
        if e["event"]=="plan":
            plans[e["decision"]] = e
        if e["event"]=="sent":
            sent.append(e)
        if e["event"]=="observed":
            seen.append(e)
        if e["event"]=="accepted":
            approved.append(e)
        for label,a,b in e.get("spans",[]):
            spans[label]+=b-a
    assert [x["face"] for x in sent]==[f for e in seen for f,_ in e["clicked"]]
    assert [x["face"] for x in approved]==[f for e in seen for f,_ in e["matched"]]
    for a,b in zip(sent,sent[1:]):
        key = "within" if a["decision"]==b["decision"] else "between"
        by_type[key].append(b["elapsed_ms"]-a["elapsed_ms"])
    proposals={}
    candidates=Counter()
    agreed=Counter()
    exact=set()
    total_wait=0.
    n=0
    for e in seen:
        plan = plans[e["decision"]]
        group = proposal(plan)
        total_wait+=e["elapsed_ms"]-next(x for x in reversed(sent) if x["decision"]==e["decision"])["elapsed_ms"]
        if group:
            proposals[e["decision"]]=group
            candidates[len(group)]+=1
            actual=approved[n:n+len(group)]
            if len(actual)==len(group) and all(x["face"]["kind"]==f.kind and near(Face(**x["face"]),f,.06)
                                              for (f,_),x in zip(group,actual)):
                agreed[len(group)]+=1
                exact.add(e["decision"])
        n+=len(e["matched"])
    images, merges = None, None
    if shots:
        images, passed = audit_images(path,events,plans,proposals)
        if [e["face"] for e in sent] == [e["face"] for e in approved]:
            merges = historical_merges(sent, proposals, exact & passed)
    return dict(folder=path.name, images=images, historical_merges=merges, seconds=round(events[-1]["elapsed_ms"]/1000,3),
                sent=len(sent), accepted=len(approved), decisions=len(seen),
                timing=field_intervals(events,sent,seen,plans),
                tray_pairs=seat_samples(path,events,sent,plans),
                groups=dict(Counter(len(e["clicked"]) for e in seen)),
                intervals={k:dict(count=len(a),median_ms=round(median(a)),
                                  seconds=round(sum(a)/1000,3)) for k,a in by_type.items()},
                observe_seconds=round(total_wait/1000,3),
                spans_seconds={k:round(v/1000,3) for k,v in spans.items()},
                snapshot_groups=dict(candidates), exact_recorded_prefix=dict(agreed))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("folders",nargs="+",type=Path)
    args.add_argument("--shots",action="store_true",help="check regions against saved JPEGs and the final icon sheet")
    options=args.parse_args()
    for folder in options.folders:
        print(json.dumps(inspect(folder, options.shots),ensure_ascii=False))
