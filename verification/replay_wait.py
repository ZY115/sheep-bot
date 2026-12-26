"""用历史主答及当时可见信息复核。未来时间只控制何时截停，不向求解器提供后续牌。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solver
from ponder import Review, choose


def replay(path, threads):
    requests, answers, clicks, estimates = {}, {}, [], []
    delays, stats = Counter(), Counter()
    records = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            what, d = row["event"], row["decision"]
            if what == "attempt":
                clicks.append((row["elapsed_ms"], row["face"]["kind"], row["before"]))
            elif what == "request":
                requests[d] = row
            elif what == "answer":
                answers[d] = row
            elif what == "plan":
                req, ans = requests[d], answers[d]
                header = req["text"].splitlines()[0].split()
                # 历史版标准为 20 毫秒，三消堆积时为 60 毫秒。按记录中的实际参数识别。
                s, a = row["situation"], row["answer"]
                sit = solver.Situation(**{**s, "tiles": [solver.Tile(**t) for t in s["tiles"]]})
                main = solver.Answer(**{**a, "options": [solver.Option(**v) for v in a["options"]]})
                delay = max(0., row["elapsed_ms"] - ans["elapsed_ms"])
                triple = int(header[6]) == 60
                label = "triple" if triple else "bar" + str(len(sit.bar))
                delays[label] += delay
                stats["plans"] += 1
                if not clicks or (not triple and len(sit.bar) != 6):
                    continue
                last = (next((t for t,k,b in reversed(clicks) if b.count(k)==2), None)
                        if triple else clicks[-1][0])
                if last is None:
                    continue
                typical = ((sorted(estimates)[len(estimates)//5] if len(estimates)>=6 else 1.10)
                           if triple else .73)
                q = Review(int(header[8]), threads, int(header[5]), typical-(ans["elapsed_ms"]-last)/1000.)
                deadline = time.perf_counter() + delay/1000.
                q.start(sit,main)
                if q.worker is not None:
                    q.worker.join(max(0.,deadline-time.perf_counter()))  # 仅离线回放使用
                check, record = q.stop()
                if record:
                    if q.done is not None and q.done>deadline:
                        check=None
                        record.update(ready=False, runs=0)
                    if q.worker is not None:
                        q.worker.join(2.)
                        assert not q.worker.is_alive()
                    if record["text"]:
                        primary = req["text"].splitlines()
                        extra = record["text"].splitlines()
                        assert primary[1:] == extra[1:]
                        assert extra[0].split()[:5] == header[:5]
                    selected = choose(sit, main, check) if check else main
                    stats["started"] += 1
                    stats["finished"] += int(record["ready"])
                    stats["errors"] += bool(record["error"])
                    stats["changed"] += selected is not main
                    stats["runs"] += record["runs"]
                    stats["ms"] += min(delay,record["ms"])
                    records.append(dict(decision=d,step=row["step"],available_ms=round(delay,2),
                                        spent_ms=record["ms"],ready=record["ready"],runs=record["runs"],
                                        original=main.line[0],proposal=check.line[0] if check and check.line else None,
                                        changed=selected is not main))
                age = (row["elapsed_ms"]-last)/1000.
                if triple and .15 <= age <= 1.6:
                    estimates = (estimates + [age])[-24:]
    return dict(after_answer_ms=round(sum(delays.values()),3),
                groups_ms={k: round(t,3) for k,t in delays.items()}, review=stats, records=records)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file",type=Path)
    ap.add_argument("--threads",type=int,default=6,choices=range(2,7))
    args=ap.parse_args()
    solver.build()
    print(json.dumps(replay(args.file,args.threads),indent=2,ensure_ascii=False))

