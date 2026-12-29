"""Read the original recorder's timing and cropped clips. No device or search.
The downscaled frames can veto a proposed shortcut, never authorize a tap.
"""
from pathlib import Path
import sys
from collections import Counter
from statistics import median
import argparse
import json

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player import Player
from vision import Face, near
from player import among
from field_policy import FlightBridge, flight_history, safe_window
from solver import push


def pace(events):
    """Full five-second bins from stage start, identical to stream_timing.
    Count confirmations, including periods of no progress."""
    sent = [e for e in events if e["event"] == "sent"]
    accepted = [e["elapsed_ms"] for e in events if e["event"] == "accepted"]
    if not accepted or not sent or not accepted[-1]:
        return {}
    elapsed = events[-1]["elapsed_ms"]
    whole = int(elapsed // 5000)
    counts = Counter(int(t//5000) for t in accepted)
    windows = [counts[i]/5 for i in range(whole)]
    gaps = [b['elapsed_ms']-a['elapsed_ms'] for a,b in zip(sent,sent[1:])
            if a['decision'] != b['decision']]
    return dict(sent=len(sent),accepted=len(accepted),
                from_start=round(1000*len(accepted)/elapsed,4),
                full_windows=whole, at_goal=sum(v>=6 for v in windows),
                window_min=min(windows,default=None), window_max=max(windows,default=None),
                between_p90_ms=round(float(np.percentile(gaps,90))) if gaps else None,
                between_median_ms=round(median(gaps)) if gaps else None,
                sent_crossings=sum(bool(e.get("cross_clear")) for e in sent),
                overlapping_plans=sum(bool(e.get("pipeline")) for e in events),
                saved_board_reads=sum(e['count'] for e in events if e['event']=='origin_scan'),
                verified_reveals=sum(e['event']=='verified_reveal' for e in events),
                result=events[-1].get("result"))



def bridge_head(plan, hits, taken, current):
    """Structural eligibility only. The clip cannot supply a new live press frame."""
    bridge = FlightBridge.from_hits(hits,taken,current)
    if not bridge or not plan:
        return False
    s,answer = plan["situation"],plan["answer"]
    faces=[Face(**f) for f in plan["faces"]]
    if (not answer["line"] or not answer["options"] or any(s["out"])
            or s["held"]>=0 or s["bar"]!=current or len(faces)<=4):
        return False
    i=answer["line"][0]
    if not 0<=i<min(len(faces),len(s["tiles"])):
        return False
    f,t=faces[i],s["tiles"][i]
    return (t["lit"] and t["pile"]<=0 and t["x"]<1000 and f.kind==t["kind"]
            and all(o.sure and o.kind>=0 for o in faces) and bridge.permits(f.kind)
            and not any(near(o,f,1.) or among(o,faces) for o in taken))


def window_stats(events):
    hits, taken, clears = [], [], []
    row = None
    spent = False
    stats = Counter()
    plans={e['decision']: e for e in events if e['event']=='plan'}
    for e in events:
        event = e['event']
        if event=='rescue' and e['action']=='applied':
            spent=True
            hits,taken,clears=[],[],[]
        if event == 'decision_timing':
            if (not spent and not clears and row and hits and not e["changed"] and e["confirm_ms"]>1
                    and not e.get("fifth_overlap") and not e.get("sixth_overlap")
                    and bridge_head(plans.get(e["decision"]),hits,taken,row)):
                stats[f"possible_after_{len(row)}"]+=1
                stats["original_bridge_wait_us"]+=round(e["confirm_ms"]*1000)
            if e['reason']=='triple' and e['confirm_ms']>1 and not e['changed'] and hits and row:
                history = flight_history(hits,taken,row,clears)
                if history and len(row) in (3,4):
                    stats['prior_clear_checks'] += 1
                    stats['prior_confirm_ms'] += round(e['confirm_ms'])
                    if len(clears)==1 and len(row)==3 and any(
                            row.count(k)==2 and safe_window(*history,[k]) for k in set(row)):
                        stats['possible_seventh']+=1
                        plan=plans.get(e['decision'])
                        if plan:
                            ids=plan['answer']['line']
                            if ids and 0<=ids[0]<len(plan['faces']):
                                f=Face(**plan['faces'][ids[0]])
                                if row.count(f.kind)==2 and safe_window(*history,[f.kind]):
                                    stats['seventh_matches_head']+=1
                    else:
                        stats['pipeline_intervals']+=1
                        stats['pipeline_confirm_ms']+=round(e['confirm_ms'])
            if e['confirm_ms']>1 or e['changed']:
                hits,taken,clears=[],[],[]
        if event=='plan':
            row = list(e['situation']['bar'])
        if event=='sent':
            f=Face(**e['face'])
            assert row is not None
            hits.append((e['t'],f.kind,row))
            taken.append(f)
            if row.count(f.kind)==2:
                clears.append((f.kind,e['t']))
            row=push(row, f.kind)
        if event=='observed':
            if e['verdict']!='看清' or e['clicked']!=e['matched']:
                hits,taken,clears=[],[],[]
        if event=='tempo' and e['sent']==0:
            hits,taken,clears=[],[],[]
    return dict(stats)


def changed(old,new):
    gap=cv2.inRange(cv2.absdiff(old,new),(0,0,0),(30,30,30))==0
    h,w=gap.shape[0]//2,gap.shape[1]//2
    return all(q.mean()>=.1 for q in (gap[:h,:w],gap[:h,w:],gap[h:,:w],gap[h:,w:]))


def motion(path,events):
    meta = [json.loads(line) for line in (path/'录像.jsonl').read_text().splitlines()]
    header = next(r for r in meta if 'size' in r)
    factor = header['scale']
    top = int(header['size'][0] * header['top'])
    stamps = [r['t'] for r in meta if 'frame' in r]
    track = cv2.VideoCapture(str(path/'录像.mp4'))
    assert track.isOpened()
    cap = Counter()
    n = 0
    delays = []
    seen=[]
    for e in events:
        if e['event']=='sent':
            seen.append(e)
        if e['event']!='observed':
            continue
        cap['groups']+=1
        start = seen[-1]['t']
        finish = e['t']
        assert len(seen)==len(e['clicked'])
        # Use the saved pre-click board as reference. Neither the last
        # frame nor the original solver's subsequent position is an input.
        board = cv2.imread(str(path/f"{e['step']:03d}.jpg"))
        boxes = []
        refs = []
        if board is not None:
            ref = cv2.resize(board[top:],None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            for i in seen:
                f=Face(**i['face'])
                y,x=Player.inside(f)
                box=np.s_[round((y.start-top)*factor):round((y.stop-top)*factor),
                          round(x.start*factor):round(x.stop*factor)]
                refs.append(ref[box].copy())
                boxes.append(box)
        moved = None
        span=0
        stable=None
        prev=None
        full=[np.s_[round((i['face']['y']-top)*factor):round((i['face']['y']-top+i['face']['h'])*factor),
                     round(i['face']['x']*factor):round((i['face']['x']+i['face']['w'])*factor)] for i in seen]
        while n<len(stamps) and stamps[n]<=finish:
            stamp=stamps[n]
            ok,img=track.read()
            assert ok
            n+=1
            if stamp<=start or not boxes:
                continue
            cap['animation_frames']+=1
            if stable is None and prev is not None and all(Player.still(prev,img,b,.03) for b in full):
                if all(changed(old,img[box]) for old,box in zip(refs,boxes)):
                    stable=stamp
                    cap['stable_origins']+=1
                    cap['stable_lead_ms']+=round(1000*(finish-stable))
            prev=img
            remains = any(Player.still(old, img[box],part=.025) for old,box in zip(refs,boxes))
            if moved is None and remains and stamp-start<.32:
                cap['origin_filter_candidates']+=1
                if len(seen)>1:
                    cap['additional_multi_frames']+=1
                span+=1
            elif moved is None:
                moved=stamp
        if moved is not None:
            delays.append(round(1000*(moved-start)))
            cap['first_change_ms']+=delays[-1]
            cap['after_first_change_ms']+=round(1000*(finish-moved))
        if span:
            cap['groups_with_static_origin']+=1
        seen=[]
    track.release()
    return dict(cap,measured=len(delays),median_first_change_ms=median(delays) if delays else None)


def exposure_stats(path,events):
    """Positions and kinds from the PREVIOUS decision. Score against the
    next archived view only after reconstructing an independent witness."""
    from types import SimpleNamespace as NS
    from play import ItemPlayer
    from vision import Frame, Grid, Dim, near
    from player import among
    plans = {e['decision']:e for e in events if e['event']=='plan'}
    cal = next(e for e in events if e['event']=='calibration')
    cap=Counter()
    for e in events:
        if e['event']!='observed' or e['verdict']!='点中' or e['clicked']!=e['matched']:
            continue
        prev=plans[e['decision']]
        nxt=next((v for k,v in plans.items() if k>e['decision']),None)
        if not nxt or nxt['step']!=prev['step']+len(e['clicked']):
            continue
        sent=[(Face(**f), loose) for f,loose in e['clicked']]
        before=Frame([Face(**f) for f in prev['faces']],[])
        after=Frame([Face(**f) for f in nxt['faces']],[])
        suspect=[o for o in after.faces if any(o.kind==f.kind and
                 (near(o,f,1.) or not among(o,before.faces)) for f,_ in sent)]
        if not suspect:
            continue
        cap['repeat_groups']+=1
        if next((True for i,_ in sent if among(i,after.faces)),False):
            cap['unchanged_origin']+=1
            continue
        image=path/f"{nxt['step']:03}.jpg"
        if not image.exists():
            continue
        sample=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
        ph=NS(gentle=False,stream=object(),clock=lambda:0.)
        p=ItemPlayer(ph,log=None,home=None,say=lambda _:None)
        p.require_board,p.slot_guard,p.recalled=True,object(),False
        p.eye.grid=Grid(**prev['grid'])
        p.eye.bar=Face(**cal['bar'])
        p.eye.rail=tuple(cal['rail'])
        p.pile_cells={(t['x'],t['y']) for t in prev['situation']['tiles'] if t['pile']>0}
        p.frame,p.pending,p.canvas=before,sent,sample
        p.dims=[Dim(**d) for d in prev['dims']]
        # This is an eligibility check with artificial frame continuity.
        # The JPEG is not evidence of a live multi-frame confirmation.
        p._origin_frames=[(.025*i,ph.stream,i+1,sample,after) for i in range(3)]
        ok=all(p.confirmed_reveal(f,after) for f in suspect)
        if ok:
            cap['geometry_matches']+=1
            cap['original_wait_ms']+=round(1000*(e['t']-next(q['t'] for q in reversed(events)
                 if q['decision']==e['decision'] and q['event']=='sent')))
            p.dims=[]
            assert not any(p.confirmed_reveal(f,after) for f in suspect)
            cap['rejected_without_prior']+=1
    return dict(cap)



def inspect(path):
    events=[json.loads(x) for x in (path/'对局.jsonl').read_text().splitlines()]
    return dict(folder=path.name, pace=pace(events), windows=window_stats(events), repeats=exposure_stats(path,events), motion=motion(path,events))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    for p in parser.parse_args().folders:
        print(json.dumps(inspect(p)))
