"""只读分析对局记录。旧版按事件时间倒推，新版用实际调用起止时间，交叠部分单列。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
LABELS = {"capture":"取图","tap":"点击与前台检查","solver":"求解","wait":"主动等待",
          "vision":"认牌及槽位","hidden":"暗牌分析","store":"存档与录像入队",
          "rescue":"道具交互及核对","ad":"复活广告"}


def breakdown(events):
    if not events or events[0]["event"]!="start" or events[-1]["event"]!="end":
        raise ValueError("本段还没结束或缺少起止记录。")
    new = events[0].get("schema",1) >= 2
    end = events[-1]["elapsed_ms"]
    marks = []
    groups = defaultdict(list)
    solvers = {}
    requests = {}
    plan_ms = post_ms = 0.
    attempts = None
    first = None
    errors = Counter()
    reviews, outcomes = {}, {}
    budgets, waits = {}, Counter()
    releases = 0
    watches = captures = 0
    sent = None
    backends = Counter()
    rescue_begin = ad_begin = None
    rescue = Counter()

    def add(name, start, stop):
        a,b=max(0.,start),min(stop,end)
        if b<=a:return
        marks.extend(((a,name,1),(b,name,-1)))
        groups[name].append(b-a)

    for row in events:
        t,ev,k=row["elapsed_ms"],row["event"],row.get("decision",0)
        if new:
            for name,a,b in row.get("spans",[]):add(name,a,b)
        if ev=="rescue":
            action=row["action"]
            if action=="try":
                rescue_begin=t
            elif action=="ad_started":
                if rescue_begin is not None:
                    add("rescue",rescue_begin,t)
                rescue_begin, ad_begin = None, t
                rescue["ads"]+=1
            elif action=="ad_closed" and ad_begin is not None:
                add("ad",ad_begin,t)
                ad_begin,rescue_begin=None,t
            elif action in ("applied","unavailable"):
                if rescue_begin is not None:
                    add("rescue",rescue_begin,t)
                if ad_begin is not None:
                    add("ad",ad_begin,t)
                rescue_begin=ad_begin=None
                if action=="applied":
                    rescue["applied"]+=1
            elif action=="sent_self":
                rescue["shares"]+=1
        elif ev=="attempt":
            attempts=t
        elif ev=="sent":
            if first is None:first=t
            if attempts is not None and not new:add("tap",attempts,t)
            attempts=None
            sent=t
        elif ev=="observed":
            if sent is not None:
                watches+=t-sent
                sent=None
            errors[row["verdict"]]+=1
        elif ev=="frame":
            captures+=1
            backends[row.get("backend","未分型")]+=1
            if not new:add("capture",t-row["capture_ms"],t)
        elif ev=="request":
            requests[k]=t
            header=row.get("text","").split(maxsplit=7)
            if len(header)>6 and header[6].isdigit():
                budgets[k]=int(header[6])
        elif ev=="answer":
            solvers[k]=t
            if not new:add("solver",t-row["compute_ms"],t)
        elif ev=="review":
            reviews[k]=row
        elif ev=="release":
            releases+=1
        elif ev=="plan" and k in requests and k in solvers:
            plan_ms+=t-requests[k]
            due=max(0.,t-solvers[k])
            post_ms+=due
            base=events[0].get("base_seconds")
            slots=len(row.get("situation",{}).get("bar",()))
            # 老版本只在三消仍占空间时将基础预算乘三。新版计划直接记录核对原因。
            triple=base and budgets.get(k)==round(3000*base) and budgets.get(k)!=round(1000*base)
            reason=row.get("check_for") or ("triple" if triple else str(slots) if slots>=5 else "other")
            waits[reason]+=due
            if k in reviews:
                outcomes[k]=max(0.,t-solvers[k])
    if rescue_begin is not None:
        add("rescue",rescue_begin,end)
    if ad_begin is not None:
        add("ad",ad_begin,end)
    rescue.update(ms=sum(groups.get("rescue",())),ad_ms=sum(groups.get("ad",())))
    # 复核只发生在收到主答案至画面核对完成之间。单列子区间，避免和取图、等待重复相加。
    review = dict(started=len(reviews), finished=sum(r["ready"] for r in reviews.values()),
                  changed=sum(r["changed"] for r in reviews.values()),
                  errors=sum(bool(r["error"]) for r in reviews.values()),
                  runs=sum(r["runs"] for r in reviews.values()),
                  overlap_ms=sum(min(v,reviews[k]["ms"]) for k,v in outcomes.items()))
    active,parts,prev=Counter(),Counter(),0.
    for t,name,inc in sorted(marks):
        key="+".join(sorted(k for k,n in active.items() if n>0)) or "other"
        parts[key]+=t-prev
        prev=t
        active[name]+=inc
    parts["other"]+=end-prev
    if any(active.values()) or abs(sum(parts.values())-end)>.01:
        raise ValueError("计时区间不完整。")
    return dict(schema=2 if new else 1, elapsed_ms=end, first_ms=first, frames=captures,
                accepted=sum(r["event"]=="accepted" for r in events), sent=sum(r["event"]=="sent" for r in events),
                plan_ms=plan_ms,after_answer_ms=post_ms,review=review,releases=releases,waits_ms=dict(waits),
                watch_ms=watches,verdicts=dict(errors),engines=dict(backends),rescue=dict(rescue),
                gross={k:dict(n=len(v),total_ms=sum(v),median_ms=median(v),max_ms=max(v)) for k,v in groups.items()},
                parts_ms={k:n for k,n in parts.items() if n>0})


def describe_parts(info):
    for names, value in sorted(info["parts_ms"].items(), key=lambda e: -e[1]):
        label = "未细分" if names == "other" else " + ".join(LABELS.get(k, k) for k in names.split("+"))
        print(f"  {label} {value/1000:.2f} 秒")


def describe_waits(info):
    r=info.get("rescue",{})
    if r.get("ms") or r.get("ad_ms"):
        print(f"道具生效 {r.get('applied',0)} 次，发给文件传输助手 {r.get('shares',0)} 次，"
              f"交互及核对 {r['ms']/1000:.2f} 秒，复活广告 {r.get('ads',0)} 次、{r['ad_ms']/1000:.2f} 秒。已含在总时长中。")
    labels={"triple":"三消让位","5":"第五格","6":"第六格","other":"其他"}
    groups=[f"{labels.get(k,k)} {v/1000:.2f} 秒" for k,v in info["waits_ms"].items() if v>=5]
    if groups:
        print("收到主答案后的核对时间中，" + "，".join(groups)+"。")
    if info["releases"]:
        print(f"观察到三张落槽并提前确认让位 {info['releases']} 次。")
    r=info["review"]
    if r["started"]:
        print(f"后台复核与核对重叠 {r['overlap_ms']/1000:.2f} 秒，开始 {r['started']} 次，按时完成 {r['finished']} 次，"
              f"已完成的推演共 {r['runs']:,} 次，改选 {r['changed']} 次，异常 {r['errors']} 次。")


def describe(info):
    print(f"本关 {info['elapsed_ms']/1000:.2f} 秒，发出 {info['sent']} 次，确认 {info['accepted']} 张，取图 {info['frames']} 次。")
    if info["schema"]==1:
        print("旧记录的区间按结束时刻回推。未细分项包含动画等待、识别与存档。")
    print("各环节耗时，包含并行时间")
    for name,label in LABELS.items():
        if x:=info["gross"].get(name):
            print(f"  {label} {x['total_ms']/1000:.2f} 秒，{x['n']} 次，中位 {x['median_ms']:.1f} 毫秒")
    print("按时间轴拆分，以下各项可直接相加")
    describe_parts(info)
    print(f"已采用计划从请求到就绪共 {info['plan_ms']/1000:.2f} 秒，收到结果后仍等了 {info['after_answer_ms']/1000:.2f} 秒。")
    describe_waits(info)
    print("从最后一次发送到确认共 %.2f 秒。这两个阶段的统计已包含在上面的总时长内。"%(info["watch_ms"]/1000))


def read_record(file):
    with file.open(encoding="utf-8") as handle:
        return [json.loads(s) for s in handle if s.strip()]


def summarize_run(file, events):
    """按 run_id 合并。续玩沿用原编号，暂停和切关单列，不算运行耗时。"""
    run_id = events[0].get("run_id")
    if not run_id:
        raise ValueError("这段记录没有启动编号，不能合并。")
    records = []
    for candidate in file.parent.parent.glob("*/对局.jsonl"):
        try:
            with candidate.open(encoding="utf-8") as f:
                start = json.loads(f.readline())
            if start.get("run_id") != run_id:
                continue
            rows = read_record(candidate) if candidate != file else events
            info = breakdown(rows)
            records.append((start["t"], rows[-1]["t"], candidate.parent.name, info))
        except (OSError, KeyError, ValueError, AttributeError):
            continue
    if not records:
        raise ValueError("本次启动没有可分析的完整记录。")
    records.sort()
    between = sum(max(0., b[0] - a[1]) for a, b in zip(records, records[1:])) * 1000
    parts, waits, review, rescue = Counter(), Counter(), Counter(), Counter()
    for _, _, _, info in records:
        parts.update(info["parts_ms"])
        waits.update(info["waits_ms"])
        review.update(info["review"])
        rescue.update(info["rescue"])
    return dict(run_id=run_id, segments=[name for _, _, name, _ in records],
                accepted=sum(x["accepted"] for _, _, _, x in records),
                releases=sum(x["releases"] for _, _, _, x in records),
                review=dict(review),waits_ms=dict(waits),after_answer_ms=sum(waits.values()),rescue=dict(rescue),
                active_ms=sum(parts.values()), between_ms=between,
                elapsed_ms=sum(parts.values()) + between, parts_ms=dict(parts))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file",type=Path,nargs="?",help="本关的目录或对局.jsonl。默认最近结束的一关。")
    ap.add_argument("--json",action="store_true")
    ap.add_argument("--run", action="store_true", help="合计同一局编号的完整记录，列出切关与中途暂停时间")
    args=ap.parse_args()
    files=([args.file/"对局.jsonl" if args.file.is_dir() else args.file] if args.file else
           sorted((ROOT/"out"/"runs").glob("*/对局.jsonl"),reverse=True))
    for file in files:
        try:
            events = read_record(file)
            info = breakdown(events)
            if args.run:
                info = summarize_run(file, events)
        except (OSError,ValueError,KeyError) as e:
            if args.file:ap.error(str(e))
            continue
        if args.json: print(json.dumps(info,ensure_ascii=False,indent=2))
        elif args.run:
            print(f"同一局共 {len(info['segments'])} 段，确认点击 {info['accepted']} 次，运行 {info['active_ms']/1000:.2f} 秒。")
            print(f"切关及暂停 {info['between_ms']/1000:.2f} 秒，含暂停合计 {info['elapsed_ms']/1000:.2f} 秒。")
            describe_parts(info)
            describe_waits(info)
        else:
            print(file.parent.name)
            describe(info)
        return
    ap.error("还没有完整的对局记录。")


if __name__=="__main__":main()

