"""核对原局录像里的槽位证据。只读对局，不将后续信息送入运行中的求解器。"""
import argparse
from collections import Counter
import json

import cv2
import numpy as np


def inspect(folder):
    with (folder/"对局.jsonl").open() as f:
        events=list(map(json.loads,f))
    with (folder/"录像.jsonl").open() as f:
        header,*rows=map(json.loads,f)
    cal=next(x for x in events if x["event"]=="calibration")
    top,pitch=cal["rail"]
    left=cal["bar"]["x"]
    height,width=header["size"]
    scale=header["scale"]
    trim=int(header["top"]*height)
    y0=round((top+.28*pitch-trim)*scale)
    y1=round((top+.98*pitch-trim)*scale)
    def bound(k):
        return round((width/2+k*pitch)*scale)
    bounds=[bound(i-3.36) for i in range(7)]+[bound(3.36)]
    notes=[x for x in rows if "bar" in x]
    frames=[x["t"] for x in rows if "frame" in x]
    counts=Counter()
    video=cv2.VideoCapture(str(folder/"录像.mp4"))
    wood={}
    try:
        for i,t in enumerate(frames):
            ok,img=video.read()
            if not ok: raise RuntimeError("录像尚未完整解码")
            band=img[y0:y1].astype("int16")
            if i==0:
                ref=np.median(band[:,bounds[0]:bounds[-1]].reshape(-1,3),axis=0)
            diff=np.max(np.abs(band-ref),axis=2)
            wood[t]=[float(np.mean(diff[:,x:y]<=17))>=.999 for x,y in zip(bounds,bounds[1:])]
    finally:
        video.release()

    def aligned(row):
        return all(abs(x-left-i*pitch)<.1*pitch and k>=0 for i,(x,k) in enumerate(row))

    counts["decoded"]=len(frames)
    counts["positions"]=counts["occupied_wood"]=0
    for r in notes:
        if r["t"] in wood and aligned(r["bar"]):
            n=len(r["bar"])
            counts["positions"]+=n
            counts["occupied_wood"]+=sum(wood[r["t"]][:n])
    # 如果只依赖卡槽编号和位置，第一次相符后还会不会再观察到不同的排列？
    req={x["decision"]:x for x in events if x["event"]=="request"}
    for plan in events:
        if plan["event"]!="plan":continue
        q=req[plan["decision"]]
        goal=plan["situation"]["bar"]
        if int(q["text"].split()[6])!=60 or len(goal) not in (3,4):continue
        seq=[r for r in notes if q["t"]<r["t"]<=plan["t"]+.0005]
        hit=[aligned(r["bar"]) and [k for _,k in r["bar"]]==goal for r in seq]
        counts["checked"]+=1
        for need in (1,2):
            first=next((i for i in range(need,len(hit)+1) if all(hit[i-need:i])),None)
            if first is not None:
                counts[f"matched_{need}"]+=1
                counts[f"conflicts_{need}"]+=int(not all(hit[first:]))
        if any(valid and r["t"] in wood and all(wood[r["t"]][len(goal):]) for valid,r in zip(hit,seq)):
            counts["aligned_with_wood"]+=1
    return counts


if __name__=="__main__":
    from pathlib import Path
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    print(json.dumps(inspect(ap.parse_args().folder),indent=2))

