"""Read-only replay of watch + confirm on a saved, cropped Mac trace.

Use 'python -B -m verification.replay_stalls RUN --after 106 214'.
Use --sweep to include short gaps and count insufficient footage.
No click, solver, permission or connection API.
The clip is downsampled; times below are recorded frame offsets, not a
benchmark. This cannot establish what a different sequence would do.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from firstlook_kit.guard import SlotGuard
from play import ItemPlayer
from player import names
from solver import push
from vision import Dim, Face, Frame, Grid


def read(path):
    return [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]


def recorded(path, notes, start, stop):
    meta = notes[0]
    h,w = meta["size"]
    top = int(h*meta["top"])
    factor = 1/meta["scale"]
    video = cv2.VideoCapture(str(path))
    try:
        elapsed = [(r["frame"], r["t"]-start) for r in notes[1:]
                   if "frame" in r and start < r["t"] < stop]
        if not video.isOpened() or not elapsed:
            raise ValueError("no recorded board frames")
        if not video.set(cv2.CAP_PROP_POS_FRAMES, elapsed[0][0]):
            raise ValueError("cannot seek to recorded group")
        for n,t in elapsed:
            if round(video.get(cv2.CAP_PROP_POS_FRAMES)) != n:
                raise ValueError("clip and frame indices disagree")
            ok, raw = video.read()
            if not ok:
                raise ValueError("truncated clip")
            board = cv2.resize(raw,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
            img = np.zeros((h,w,3), np.uint8)
            img[top:top+len(board),:board.shape[1]] = cv2.cvtColor(board[:h-top],cv2.COLOR_BGR2RGB)
            yield t,img
    finally:
        video.release()


def photo(folder,name):
    if Path(name).name != name or not name.endswith(".jpg"):
        raise ValueError("unexpected screenshot path")
    frame = cv2.imdecode(np.frombuffer((folder/name).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)


class IncompleteClip(ValueError):
    """Do not count a clip which stops before usable evidence as a match."""


def single_kind_clears(events):
    """Board pickups removing a set, at least 3 survivors, no item in between."""
    by_decision = defaultdict(list)
    for event in events:
        by_decision[event["decision"]].append(event)
    sent = [e for e in events if e["event"]=="sent"]
    items = [e["seq"] for e in events if e["event"]=="rescue"]
    for i,(last,following) in enumerate(zip(sent,sent[1:]),1):
        d = last["decision"]
        if following["decision"]==d or any(last["seq"]<n<following["seq"] for n in items):
            continue
        rows = by_decision[d]
        if any(e["loose"] for e in rows if e["event"]=="attempt"):
            continue
        group = [e for e in rows if e["event"]=="sent"]
        accepted = [e for e in rows if e["event"]=="accepted"]
        if len(group)!=len(accepted) or len({e["face"]["kind"] for e in group})!=1:
            continue
        old = next(e["situation"]["bar"] for e in rows if e["event"]=="plan")
        if 3<=len(accepted[-1]["bar"])==len(old)+len(group)-3:
            yield i


def inspect(folder, events, notes, photos, index):
    plans = {e["decision"]:e for e in events if e["event"]=="plan"}
    sent = [e for e in events if e["event"]=="sent"]
    if not 0<index<len(sent):
        raise ValueError("need a complete group followed by another tap")
    end,following = sent[index-1:index+1]
    d = end["decision"]
    group = [e for e in sent if e["decision"]==d]
    if following["decision"] == d or len({e["face"]["kind"] for e in group})>1:
        raise ValueError("use the last index of a single-kind group")
    before,after = plans[d],plans[following["decision"]]
    raw = before["situation"]
    if any(e["event"]=="rescue" and end["seq"]<e["seq"]<following["seq"] for e in events):
        raise ValueError("cannot cross an item boundary")
    if any(e["loose"] for e in events if e["event"]=="attempt" and e["decision"]==d):
        raise ValueError("board actions only")
    candidates = [r for r in photos if r.get("clicks") and r["step"]==before["step"]
                  and r["bar"]==raw["bar"] and r["clicks"][0] ==
                  [*map(round,group[0]["center"]),group[0]["face"]["kind"]]]
    if not candidates:
        raise ValueError("no matching pre-tap photo")
    # Repeated attempts can have multiple snapshots. Last before dispatch wins.
    old = photo(folder,candidates[-1]["image"])
    clock = SimpleNamespace(t=0.,gentle=False,stream=SimpleNamespace(token=0),last_capture="stream")
    clock.clock = lambda:clock.t
    clock.sleep = lambda dt:setattr(clock,"t",clock.t+dt)
    player = ItemPlayer(clock,log=None,home=None,say=lambda *_:None)
    player.require_board,player.slot_guard = True,SlotGuard()
    player.used = [e["item"] for e in events if e["event"]=="rescue"
                   and e["action"]=="applied" and e["seq"]<end["seq"]]
    eye = player.eye
    cal = next(e for e in events if e["event"]=="calibration")
    eye.grid,eye.rail,eye.bar = Grid(**before["grid"]),tuple(cal["rail"]),Face(**cal["bar"])
    eye.cut,eye.size = tuple(cal["cut"]),tuple(cal["size"])
    with np.load(folder/"图案模板.npz",allow_pickle=False) as templates:
        for attr,key in (("kinds","rgb"),("whole","whole"),("count","count")):
            setattr(eye.album,attr,list(templates[key]))
    observed = eye.look(old,learn=False)
    player.keep(old)
    player.world = SimpleNamespace(bar=raw["bar"],see=lambda *_:None)
    player.frame = Frame([Face(**f) for f in before["faces"]],observed.bar,observed.loose)
    if any(t["x"]>=1000 and t["lit"] for t in raw["tiles"]):
        raise ValueError("buried reserve is not supported by this clip check")
    player.dims = [Dim(**v) for v in before["dims"]]
    eye.fog = raw["fog"]
    player.pile_cells = {(t["x"],t["y"]) for t in raw["tiles"] if t["pile"]>0}
    player.pending = [(Face(**x["face"]),False) for x in group]
    player.looks = [old[player.inside(f)].copy() for f,_ in player.pending]
    player.hits = []
    had = raw["bar"]
    for (face,loose),x in zip(player.pending,group):
        t = x["t"]-end["t"]
        player.hits.append(t)
        player.taken.append(face)
        player.dirty += player.scars(face,loose)
        player.slots.click(t,face.kind,had)
        if had.count(face.kind)==2:
            player.clearing.append((face.kind,t))
        had = push(had,face.kind)
    player.at = player.tapped = 0.
    player.steps = before["step"]
    flags = {}
    # Count vetoes on actual animation frames. Never open later snapshots.
    for name in ("reveal_pending","reserve_moved"):
        check = getattr(player,name,None)
        if check:
            def observe(sample, check=check, name=name):
                value = check(sample)
                if value:
                    flags[name] = flags.get(name,0)+1
                return value
            setattr(player,name,observe)
    # The original clip is the only input after the tap. Never use a
    # future picture, action or solver pick to close holes in the clip.
    frames = recorded(folder/"录像.mp4",notes,end["t"],min(following["t"],end["t"]+2.5))
    def capture():
        for t,img in frames:
            if t>clock.t:
                clock.t=t
                clock.stream.token+=1
                return img
        raise IncompleteClip("no stable readback within recorded interval")
    clock.capture = capture
    player.next_animation = lambda delay: player.record_frame(capture(),clock.t,0.,phase="animation")
    try:
        verdict,img,went = player.watch(player.pending,quick=True)
        watch_ms=round(clock.t*1000)
        if verdict not in ("看清","点中") or went!=player.pending:
            raise IncompleteClip("no complete observation")
        # Stage only the readback-related part of accept(). Never create
        # new moves or infer the time to perform any following tap.
        player.settled=False
        player.world.bar=had
        player.frame=eye.look(img,learn=False)
        player.steps+=len(group)
        player.pending=[]
        player.hurried=1
        if verdict=="看清":
            refreshed = player.confirm(brief=True)
        else:
            img,player.frame=player.study(img)
            player.agree(img,player.frame)
            refreshed=None
    finally:
        frames.close()
    ref=after["situation"]
    actual={(eye.cell(f),f.kind) for f in player.frame.faces}
    target={((t["x"],t["y"]),t["kind"]) for t in ref["tiles"] if t["lit"]}
    certain = all(o.sure and o.kind>=0 for o in (*player.frame.faces,*player.frame.loose,*player.frame.bar))
    aligned = player.aligned(player.frame.bar,old.shape[1])
    matched = (player.settled and not player.clearing and not player.taken
               and actual==target and len(player.frame.faces)==len(target)
               and certain and aligned
               and names(player.frame.bar)==ref["bar"]
               and Counter(names(player.frame.loose))==Counter({k:n for k,n in enumerate(ref["out"]) if n}))
    return dict(after=index,watch_ms=watch_ms,readback_ms=round(clock.t*1000),
                original_send_gap_ms=round(following["elapsed_ms"]-end["elapsed_ms"],3),
                next_board_matches=matched,certain=certain,aligned=aligned,
                replan=refreshed is not None,**flags)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--after",nargs="+",type=int)
    mode.add_argument("--sweep",action="store_true")
    args = cli.parse_args()
    records=[read(args.run/f) for f in ("对局.jsonl","录像.jsonl","log.jsonl")]
    matched, uncertain, wrong = [],[],[]
    for i in args.after or single_kind_clears(records[0]):
        try:
            result=inspect(args.run,*records,i)
        except IncompleteClip as exc:
            if not args.sweep:
                raise
            uncertain.append(i)
            print(json.dumps(dict(after=i,insufficient=str(exc))))
            continue
        print(json.dumps(result))
        (matched if result["next_board_matches"] else wrong).append(i)
    if args.sweep:
        print(json.dumps(dict(matches=len(matched),insufficient=uncertain,different=wrong)))
    if wrong:
        raise SystemExit("board mismatch")
