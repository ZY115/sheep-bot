"""离线读取自动盲打记录。无需手机。只用 --replay 时调用本机求解器一次。"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "out" / "runs"


def events(file):
    with file.open(encoding="utf-8") as f:
        for n, s in enumerate(f, 1):
            if not s.endswith("\n"):
                raise ValueError(f"{file.name} 第 {n} 行尚未写完")
            yield json.loads(s)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path, rows):
    if not rows:
        return
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def summarize(folder, output=None):
    a=list(events(folder/"对局.jsonl"))
    if not a or a[0]["event"]!="start" or a[-1]["event"]!="end":
        raise ValueError(f"{folder.name} 仍在运行或缺少结束事件")
    start,end=a[0],a[-1]
    counts=Counter(r["event"] for r in a)
    questions={r["decision"]:r for r in a if r["event"]=="request"}
    answers={r["decision"]:r for r in a if r["event"]=="answer"}
    failed={r["decision"] for r in a if r["event"]=="solver_error"}
    timeouts={r["decision"] for r in a if r["event"]=="discarded"}
    plans={r["decision"]:r for r in a if r["event"]=="plan"}
    errs=[]
    if [r["seq"] for r in a]!=list(range(1,len(a)+1)):errs.append("事件序号不连续")
    if set(questions)!=set(answers)|failed:errs.append("请求回复不配对")
    if not set(plans)<=set(answers):errs.append("缺少计划的原始输出")
    if counts["attempt"]!=counts["sent"]:errs.append("有未发出的点击意图")
    if end["log_errors"]:errs.append("结构化记录有写入错误")
    rescue=[r for r in a if r["event"]=="rescue"]
    applied=[r for r in rescue if r["action"]=="applied"]
    if [r["item"] for r in applied]!=end["used"] or (rescue and not start.get("rescue")):
        errs.append("道具使用记录不一致")
    if any(r["action"]=="sent_self" and not start.get("share_self") for r in rescue):
        errs.append("未授权分享")
    shares=[r["item"] for r in rescue if r["action"]=="sent_self"]
    ads=sum(r["action"]=="ad_started" for r in rescue)
    seventh=sum(r["action"]=="seventh" for r in rescue)
    if len(shares)!=len(set(shares)):errs.append("同一道具重复分享")
    if ads and not start.get("revive_ad"):errs.append("未授权广告")
    if seventh and not start.get("allow_revive"):errs.append("未授权复活")
    if ads>1 or seventh>1 or ads>seventh:errs.append("复活次数或广告记录异常")
    if end["lost_frames"]:errs.append("录像掉帧")
    steps=list(events(folder/"log.jsonl")) if (folder/"log.jsonl").exists() else []
    tape=list(events(folder/"录像.jsonl")) if (folder/"录像.jsonl").exists() else []
    frames=[r["frame"] for r in tape if "frame" in r]
    if frames!=list(range(end["frames"])):errs.append("录像帧索引不连续")
    if not frames or not (folder/"录像.mp4").exists():errs.append("无录像")
    if sum("click" in r for r in tape)!=counts["attempt"]:errs.append("点击与录像标记不一致")
    if (end["result"]=="won") != bool(end["won"]):errs.append("终局状态不一致")
    images=[r["image"] for r in steps if "image" in r]
    if not all((folder/img).is_file() for img in images):errs.append("有未找到的截图")
    if len(set(images))!=len(images):errs.append("同一步有复用的截图文件名")
    if counts["sent"] and not counts["plan"]:errs.append("点击缺少计划")
    if any(any(int(k) for k in r["text"].splitlines()[0].split()[1:4]) for r in questions.values()):
        errs.append("求解器收到非零道具")
    if any(r["situation"]["moves"] or r["situation"]["shuffles"] or r["situation"]["undos"]
           or (any(r["situation"]["out"]) and not any(e["item"] in ("移出","复活") and e["seq"]<r["seq"] for e in applied))
           for r in plans.values()):errs.append("计划包含未经确认的道具")
    verdicts=Counter(r["verdict"] for r in a if r["event"]=="observed")
    ms=[r["compute_ms"] for r in answers.values()]
    summary={"记录":folder.name,"关卡":str(start["level"]),"状态":end["result"],"初始步":end["first"],
             "结束步":end["step"],"秒":round(end["elapsed_ms"]/1000,3),
             "求解决策":len(questions),"重看后取消":len(timeouts),"计划":len(plans),
             "发送":counts["sent"],"确认事件":counts["accepted"],"录像帧":len(frames),"丢帧":end["lost_frames"],
             "截图":len(set(images)),"求解秒":round(sum(ms)/1000,3),"程序推断的道具变化":json.dumps(end["used"],ensure_ascii=False),
             "动作反馈":json.dumps(verdicts,ensure_ascii=False),"记录检查":"、".join(errs) or "通过"}
    summary.update({"自动救场":bool(start.get("rescue")), "救场次数":len(applied),
                    "分享给自己":len(shares), "复活广告":ads, "尝试复活":seventh,
                    "无道具完整通关":bool(end["won"] and not end["used"] and not end["first"])})
    sent=Counter(r["decision"] for r in a if r["event"]=="sent")
    accepted=Counter(r["decision"] for r in a if r["event"]=="accepted")
    plans_table=[]
    for i,r in questions.items():
        plan=plans.get(i,{})
        sit=plan.get("situation",{})
        ans=plan.get("answer",{})
        opts=ans.get("options",[])
        best=opts[0] if opts else {}
        tiles=sit.get("tiles",[])
        plans_table.append({"记录":folder.name,"决策序号":i,"已走步数":r["step"],"本段毫秒":r["elapsed_ms"],
                            "耗时毫秒":answers.get(i,{}).get("compute_ms"),"是否重看取消":int(i in timeouts),
                            "槽":json.dumps(sit.get("bar")),"可点":sum(t["lit"] for t in tiles),
                            "牌位输入数":len(tiles),"估计剩余":ans.get("left"),"候选":len(opts),
                            "首选编号":best.get("tile"),"首选估值":best.get("value"),"首选推演":best.get("runs"),
                            "计划连点":json.dumps(ans.get("line")),"发送":sent[i],"确认事件":accepted[i]})
    moves=[]
    for r in a:
        if r["event"] not in ("attempt","sent","observed","accepted"):continue
        f=r.get("face",{})
        moves.append({"记录":folder.name,"事件":r["seq"],"决策序号":r["decision"],"步骤":r["step"],
                      "本段毫秒":r["elapsed_ms"],"镜像时钟":r["t"],"阶段":r["event"],"图案":f.get("kind"),
                      "坐标":json.dumps(r.get("center")),"反馈":r.get("verdict"),
                      "槽":json.dumps(r.get("bar",r.get("before"))),"预期槽":json.dumps(r.get("expected"))})
    return summary,plans_table,moves


def replay(folder, index):
    # 本机直接复算封存的那次输入，不导入点击或镜像模块。
    import solver
    trace=list(events(folder/"对局.jsonl"))
    req=next((r for r in trace if r["decision"]==index and r["event"]=="request"),None)
    ans=next((r for r in trace if r["decision"]==index and r["event"]=="answer"),None)
    if req is None:raise SystemExit("该段没有这个决策序号")
    def visible(text):
        lines=[s for s in text.splitlines() if not s.startswith("mind ")]
        return "\n".join([s for s in lines if s.startswith(("left ","line ","stuck "))]+
                         [s for s in lines if not s.startswith(("left ","line ","stuck "))][:5])
    print("原回复和前五个候选")
    print(visible((ans or {}).get("text","未返回")))
    with solver.Session() as s:
        reply=s.request(req["text"],req["timeout"])
    print("相同输入重算。限时搜索可能产生不同的推演次数与走法。")
    print(visible(reply))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",type=Path,nargs="*",help="一段或多段记录目录，默认读取最后一段")
    p.add_argument("--out",type=Path,help="输出到一个尚不存在的目录")
    p.add_argument("--replay",type=int,help="指定某一次的决策序号，仅用一个记录目录")
    args=p.parse_args()
    if not args.folders:
        paths=sorted(p.parent for p in DEFAULT.glob("*/对局.jsonl"))
        if not paths:p.error("没有找到已有记录")
        args.folders=[paths[-1]]
    if args.replay is not None:
        if len(args.folders)!=1:p.error("复算时请只选一个记录目录")
        replay(args.folders[0],args.replay)
        return
    stats,plans,moves=[],[],[]
    for f in args.folders:
        summary,turns,clicks=summarize(f)
        stats.append(summary)
        plans.extend(turns)
        moves.extend(clicks)
        print("{记录}  {关卡}  {状态}  {秒} 秒  求解 {求解决策} 次  发出 {发送} 次  确认事件 {确认事件} 次  录像 {录像帧} 帧  检查 {记录检查}".format(**summary))
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        table(args.out/"分段.csv",stats)
        table(args.out/"决策.csv",plans)
        table(args.out/"动作.csv",moves)
        with (args.out/"原始文件.sha256").open("x") as out:
            for folder in args.folders:
                for path in sorted(folder.iterdir()):
                    if path.is_file() and not path.is_symlink() and path.suffix in (".jsonl",".mp4",".npz",".jpg",".png"):
                        out.write(digest(path)+"  "+folder.name+"/"+path.name+"\n")
        print("已写入",args.out)


if __name__=="__main__":
    main()
