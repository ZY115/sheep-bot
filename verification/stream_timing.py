"""Read public board + timing packets. No phone, image, native code or search.

python -B -m verification.stream_timing verification/field-timing/DAY/NAME.json
The optional --export path is local only. It refuses a different field packet.
All clocks below are elapsed milliseconds within one stage, never wall time.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median

from plan48.capture import ITEMS, checksum, number, packet, vector
from plan48.field import inspect, require

SCHEMA = "sheep-timing-v1"
POLICIES = ("adaptive-1", "adaptive-2", "adaptive-3", "adaptive-4", "adaptive-5", "adaptive-6", "adaptive-7", "adaptive-8", "adaptive-9", "adaptive-10", "adaptive-11", "adaptive-12", "adaptive-13")
READBACK_POLICIES = POLICIES[2:]
REASONS = ("other", "5", "6", "triple")
PHASES = ("independent", "animation", "field_chain", "source_live", "tile_live", "tile_async",
          "tight_live", "through_clear", "tight_retry", "bridge_live", "bridge_wait", "item_return")
DEFERRALS = ("tray", "covered", "target", "last_slot", "unverified_fifth", "changed_board")
RESULTS = ("看清", "点中", "漏点", "没点中", "离开", "有出入", "换关", "被挡住", "没有反应")
ITEM_REASONS = ("solver","early","second_clear","setup_move","setup_shuffle","move_route",
                "undo_route","revive_route","keep_room","keep_pair","preserve_pair")


def elapsed(value):
    require(type(value) in (int, float) and isfinite(value) and 0 <= value <= 86400000)
    return round(value, 3)


def choice(value, allowed):
    require(value in allowed)
    return value


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    i = (len(ordered)-1)*fraction
    a = int(i)
    return round(ordered[a]+(i-a)*(ordered[min(a+1, len(ordered)-1)]-ordered[a]), 3)


def tray_observations(events, tape):
    """Relative timestamps and ordered symbols only. Discard all pixel positions."""
    clicks = [r for r in tape if "click" in r]
    sent = [e for e in events if e["event"]=="sent"]
    require(len(clicks) == len(sent))
    for mark,press in zip(clicks,sent):
        require(press["face"]["kind"]==mark["kind"] and -.002 <= press["t"]-mark["t"] < 1)
    origin = events[0]["t"]-events[0]["elapsed_ms"]/1000
    times = []
    for row in tape:
        if "bar" not in row:
            continue
        t = elapsed((row["t"]-origin)*1000)
        require((not times or times[-1][0]<=t) and t<=events[-1]["elapsed_ms"]+.5)
        require(len(row["bar"]) <= 16)
        times.append([t,[number(k,-1,255) for _,k in row["bar"]]])
    return times


def score(v):
    require(type(v) in (float,int) and isfinite(v) and -1 <= v <= 1)
    return round(v,6)


def export(events, data, raw, tape=None):
    """Extract by explicit allowlist. No OCR, screenshots, clock anchors, prompts or paths."""
    checked = inspect(data)
    require(packet(events, data["day"], data["game"], data["segment"]) == data)
    controller, = (e for e in events if e["event"] == "controller")
    out = dict(schema=SCHEMA, training=False, purpose="diagnostic_only",
               stage=checked["level"], game=data["game"], segment=data["segment"],
               packet_sha256=sha256(raw).hexdigest(), policy=choice(controller["policy"], POLICIES),
               duration_ms=elapsed(events[-1]["elapsed_ms"]))
    # Older archived v1 timing files predate the separate inventory tag.
    if out["policy"] in READBACK_POLICIES and checked["inventory"]:
        policy, = (e["name"] for e in events if e["event"]=="item_policy")
        out["item_policy"] = choice(policy, ("inventory-v1","inventory-v2"))
    plans, sends, accepts, items, checks = [], [], [], [], []
    blocked, observed, timings = [], [], {}
    captures, comparisons, choices, readbacks = [], [], [], []
    source = defaultdict(list)
    ages = []
    phases = Counter()
    stats = Counter()
    for e in events:
        tag = e["event"]
        d = number(e["decision"], 0, 99999)
        t = elapsed(e["elapsed_ms"])
        step = number(e["step"], 0, 9999)
        if tag == "plan":
            plans.append([d, step, t])
        elif tag == "sent":
            sends.append([d, t])
            stats["cross_clear"] += int(e.get("cross_clear") is True)
            stats["fifth_sent"] += int(e.get("fifth_sent") is True)
            if "sixth_sent" in e:
                stats["sixth_sent"] += int(e["sixth_sent"] is True)
        elif tag == "accepted":
            accepts.append([d, step, t])
        elif tag == "answer":
            timings[d] = elapsed(e["compute_ms"])
        elif tag == "decision_timing":
            checks.append([d, choice(e["reason"], REASONS), elapsed(e["confirm_ms"]),
                           timings.pop(d), bool(e["changed"]), bool(e.get("pipeline"))])
        elif tag == "observed":
            observed.append([d, t, choice(e["verdict"], RESULTS), len(e["clicked"]), len(e["matched"])])
        elif tag == "tap_deferred":
            blocked.append([d, t, choice(e["reason"], DEFERRALS)])
        elif tag == "readback_held":
            readbacks.append([d,t,choice(e["reason"],("unchanged","uncertain","alignment")),None])
        elif tag == "readback_ready":
            readbacks.append([d,t,"ready",elapsed(e["extra_ms"])])
        elif tag == "item_plan":
            choices.append([d, step, choice(e["reason"], ITEM_REASONS),
                            vector(e["original"]),vector(e["selected"])])
        elif tag == "rescue" and e["action"]=="item_compare":
            comparisons.append([d, step, choice(e["reason"], ITEM_REASONS),
                                score(e["move"]),score(e["undo"]),score(e["shuffle"])])
        elif tag == "rescue" and e["action"] in ("try", "item_tap", "applied", "unavailable"):
            items.append([d, step, t, e["action"], ITEMS[e["item"]]])
        elif tag == "frame":
            backend = choice(e["backend"], ("quartz", "stream", "file", "fallback"))
            phase = choice(e["phase"], PHASES)
            phases[phase] += 1
            cost = elapsed(e["capture_ms"])
            source[backend].append(cost)
            age = None
            if backend == "stream" and e.get("frame_age_ms") is not None:
                age = elapsed(e["frame_age_ms"])
                ages.append(age)
            captures.append([t,d,backend,phase,cost,age])
        elif tag in ("origin_scan", "verified_reveal", "source_accepted"):
            stats[tag] += number(e["count"], 0, 9999)
        elif tag in ("discarded", "chain_cancelled", "tray_seated", "tray_retry", "late_reveal",
                      "item_stable", "reserve_recheck", "bridge_retry", "exposed_tip",
                      "debris_release", "shift_release", "video_pause", "set_wait", "tap_cancelled",
                      "source_sent", "source_recheck", "source_disagreement", "tray_effect", "moving_only", "source_held", "tray_motion", "covered_reveal", "bounded_group", "chain_recovered",
                      "lane_ready", "planned_target", "source_retry", "partial_reveal", "origin_retry", "origin_recovered",
                      "incoming_wait", "incoming_clear", "tap_refreshed", "neighbor_wait"):
            stats[tag] += 1
    require(not timings)
    if out["policy"] in READBACK_POLICIES:
        out["readbacks"] = readbacks
    def samples(values):
        return dict(count=len(values), p50_ms=quantile(values,.5), p90_ms=quantile(values,.9))
    out.update(plans=plans, sent=sends, accepted=accepts, observed=observed, checks=checks,
               captures=captures, comparisons=comparisons, choices=choices,
               trays=tray_observations(events,tape) if tape is not None else [],
               deferred=blocked, items=items, counts=dict(stats), phases=dict(phases),
               capture={name:samples(values) for name,values in source.items()}, age=samples(ages))
    return {**out, "sha256":checksum(out)}


def verify(side, raw):
    require(side["schema"] == SCHEMA and side["training"] is False
            and side["purpose"] == "diagnostic_only")
    require(side["sha256"] == checksum({k:v for k,v in side.items() if k!="sha256"}))
    require(side["packet_sha256"] == sha256(raw).hexdigest())
    data = json.loads(raw)
    checked = inspect(data)
    require(all(side[k] == checked[k] for k in ("game", "segment")))
    require(side["stage"] == checked["level"])
    if side["policy"] in READBACK_POLICIES and checked["inventory"]:
        choice(side["item_policy"], ("inventory-v1","inventory-v2"))
    require(len(side["sent"]) == checked["sent"])
    require([step for _,step,_ in side["accepted"]] == [r[1] for r in data["rows"] if r[0]=="A"])
    require([step for _,step,_ in side["plans"]] == [r[1] for r in data["rows"] if r[0]=="P"])
    require(Counter(r[2] for r in side["captures"])=={k:s["count"] for k,s in side["capture"].items()})
    require(Counter(r[3] for r in side["captures"])==side["phases"])
    require(all(0 <= r[0] <= side["duration_ms"]+.5 for r in side["trays"]))
    require(Counter(item for _,_,_,action,item in side["items"] if action=="applied")
            == Counter({ITEMS[name]:n for name,n in checked["applied"].items()}))
    for name in ("sent", "accepted", "plans"):
        times = [elapsed(r[-1]) for r in side[name]]
        require(times == sorted(times) and (not times or times[-1] <= side["duration_ms"]))
    return checked


def windows(times, duration, size=5000):
    """Half-open bins, also report the maximum over sliding windows."""
    full = int(duration//size)
    bins = [0]*full
    j = best = 0
    for i,t in enumerate(times):
        if t < full*size:
            bins[int(t//size)] += 1
        while times[j] <= t-size:
            j += 1
        best = max(best, i-j+1)
    return dict(full=full, reached_six=sum(v>=30 for v in bins),
                best_fixed=max(bins,default=None), best_sliding=best if full else None)


def gap(values):
    return dict(count=len(values), p50_ms=round(median(values),3) if values else None,
                p90_ms=quantile(values,.9), over_1s=sum(v>1000 for v in values))


def prefix(side,n):
    """Stop at the nth accepted event. Do not assign each send its own landing time."""
    if not 0<n<=len(side["accepted"]):
        raise ValueError("prefix must be between 1 and the number accepted")
    decision,_,t=side["accepted"][n-1]
    sent=[r for r in side["sent"] if r[0]<=decision and r[1]<=t]
    between=[b-a for (d,a),(k,b) in zip(sent,sent[1:]) if d!=k]
    return dict(accepted=n, sent=len(sent), elapsed_ms=t,
                accepted_per_s=round(1000*n/t,4) if t else None,
                ends_mid_group=any(d==decision for d,_,_ in side["accepted"][n:n+1]),
                between=gap(between))


def time_parts(side):
    """Partition the clock between sent events. Nested capture/compute times are not added."""
    sent = side["sent"]
    if not sent:
        return {"no_contact": side["duration_ms"]}
    observed = {d:t for d,t,*_ in side["observed"]}
    plans = {d:t for d,_,t in side["plans"]}
    items = [(plans[d],t) for d,_,t,tag,_ in side["items"] if tag=="applied" and d in plans]
    parts = Counter(start_to_first=sent[0][1], last_to_end=side["duration_ms"]-sent[-1][1])
    for (d,start),(other,stop) in zip(sent,sent[1:]):
        if d==other:
            parts["within_group"] += stop-start
            continue
        ready, plan = observed.get(d), plans.get(other)
        if ready is None or plan is None or not start<=ready<=plan<=stop:
            parts["unclassified"] += stop-start
            continue
        parts["to_observation"] += ready-start
        parts["plan_to_contact"] += stop-plan
        # Only carve out contained item windows, once even if they overlap.
        cursor = ready
        for left,right in sorted(items):
            if ready<=left<=right<=plan:
                parts["items"] += max(0,right-max(cursor,left))
                cursor = max(cursor,right)
        parts["to_next_plan_including_items"] += plan-ready
    parts["to_next_plan"] = parts.pop("to_next_plan_including_items",0)-parts["items"]
    return {k:round(v,3) for k,v in parts.items()}


def summary(side):
    duration = side["duration_ms"]
    sent = side["sent"]
    accepted = [r[-1] for r in side["accepted"]]
    within, between = [], []
    items = {d for d,_,_,tag,_ in side["items"] if tag == "applied"}
    plan_at = {d:t for d,_,t in side["plans"]}
    rescue = [[d,item,round(t-plan_at[d],3)] for d,_,t,tag,item in side["items"]
              if tag=="applied" and d in plan_at]
    spans = sum(length for _,_,length in rescue)
    gaps = []
    for i,((d,t),(other,stop)) in enumerate(zip(sent,sent[1:]),1):
        dt = stop-t
        (within if d==other else between).append(dt)
        gaps.append([round(dt,3),i,i+1,any(d<=k<=other for k in items)])
    def rate(ms):
        return round(1000*len(accepted)/ms,4) if ms>0 else None
    checks = defaultdict(list)
    for _,why,t,*_ in side["checks"]:
        checks[why].append(t)
    return dict(stage=side["stage"], policy=side["policy"], elapsed_ms=duration, accepted=len(accepted),
                time_parts_ms=time_parts(side),
                target_six_ms=round(len(accepted)*1000/6,3),
                required_speedup=round(duration*.006/len(accepted),4) if accepted else None,
                item_windows_ms=rescue,
                accepted_per_s=rate(duration), plans_to_item_applied_ms=round(spans,3),
                outside_those_windows_per_s=rate(duration-spans), within=gap(within), between=gap(between),
                groups=dict(Counter(Counter(d for d,_ in sent).values())),
                largest_ordinary_gaps=[g[:3] for g in sorted(gaps,reverse=True) if not g[-1]][:5],
                confirm_count={reason:len(vals) for reason,vals in checks.items()},
                confirms_ms={reason:round(sum(vals),2) for reason,vals in checks.items()},
                pipeline=sum(r[-1] for r in side["checks"]),
                pipeline_changed=sum(change and piped for *_,change,piped in side["checks"]),
                readback_wait_ms=(round(sum(t for _,_,r,t in side["readbacks"] if r=="ready"),2)
                                  if "readbacks" in side else None),
                readback_events=dict(Counter(r for _,_,r,_ in side.get("readbacks",[]))),
                stream_age=side["age"], counts=side["counts"],
                ordinary_compute_ms=round(sum(r[3] for r in side["checks"]),3),
                deferred=dict(Counter(r[-1] for r in side["deferred"])), capture=side["capture"],
                windows_accepted=windows(accepted,duration), windows_sent=windows([s[1] for s in sent],duration))


def build(raw, log_path, tape_path=None):
    with log_path.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    tape = None
    if tape_path:
        with tape_path.open(encoding="utf8") as stream:
            records = (json.loads(line) for line in stream)
            tape = [r for r in records if "bar" in r or "click" in r]
    side = export(rows, json.loads(raw), raw, tape)
    verify(side, raw)
    return side


def write_new(path, side):
    payload = json.dumps(side,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n"
    with os.fdopen(os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600),"w",encoding="utf8",newline="\n") as f:
        f.write(payload)


def save_local(folder, out, packet_path):
    """Run only after the field packet is closed. No network or image access."""
    dest = out/"field-timing"
    if dest.is_symlink() or dest.resolve().parent != out.resolve():
        raise ValueError("invalid timing folder")
    if packet_path.parent!=out/"field-review" or packet_path.is_symlink():
        raise ValueError("invalid field path")
    tape_path=folder/"录像.jsonl"
    side=build(packet_path.read_bytes(),folder/"对局.jsonl",tape_path if tape_path.exists() else None)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    path=dest/packet_path.name
    write_new(path,side)
    return path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("timing", type=Path)
    cli.add_argument("--packet", type=Path)
    cli.add_argument("--export", type=Path, help="local match log, write a NEW sidecar only")
    cli.add_argument("--tape", type=Path, help="local recorder JSONL for optional relative tray readings")
    cli.add_argument("--prefix", type=int, nargs="+", help="also report intervals up to N confirmations")
    cli.add_argument("--review", type=Path, help="verify both file hashes against the reviewed day manifest")
    args = cli.parse_args()
    p = args.timing
    path = args.packet or (p.parent.parent/"field-review"/p.name if p.parent.name=="field-timing"
                           else p.parents[2]/"field-packets"/p.parent.name/p.name)
    raw = path.read_bytes()
    if args.export:
        write_new(p,build(raw,args.export,args.tape))
    timing = p.read_bytes()
    verified = json.loads(timing)
    report = dict(field=verify(verified,raw), timing=summary(verified))
    if args.review:
        review = json.loads(args.review.read_bytes())
        require(review["day"] == report["field"]["day"] and review["training"] is False)
        record, = (r for g in review["games"] if g["game"]==verified["game"]
                   for r in g["segments"] if r["segment"]==verified["segment"])
        require(record["sha256_file"]==sha256(raw).hexdigest())
        require(record["sha256_timing"]==sha256(timing).hexdigest())
        report["reviewed_hashes"] = True
    if args.prefix:
        report["prefixes"] = [prefix(verified,n) for n in args.prefix]
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
