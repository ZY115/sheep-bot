"""在项目模拟手机上重建已完成的关卡。牌面只交给模拟器，Player 只能看到像素。"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record",type=Path)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--steps",type=int)
    parser.add_argument("--lag",type=float,default=.13)
    parser.add_argument("--fly",type=float,default=.49)
    parser.add_argument("--fade",type=float,default=.49)
    parser.add_argument("--drop",type=float,default=0)
    parser.add_argument("--deaf",type=float,default=0)
    parser.add_argument("--rollouts",type=int,default=240)
    parser.add_argument("--realtime",action="store_true",help="按墙钟推进模拟手机，计入 CPU 耗时和求解与等待的重叠")
    parser.add_argument("--think",type=float,default=0.,help="基础求解秒数。默认只按次数。")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--timeline", type=Path, help="将本次模拟的逐帧计时写入新的空目录")
    parser.add_argument("--review", choices=["off","observe"], help="关闭后台或只记录复核。省略时按实战设置。")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--verbose",action='store_true')
    parser.add_argument("--rail",action="store_true",help="绘制与实局同尺寸的木槽，启用快速槽位识别")
    parser.add_argument("--frame",type=float,default=.028)
    parser.add_argument("--freeze",nargs=2,type=float,help="模拟画面卡住的起止秒数")
    args=parser.parse_args()
    if min(args.lag,args.fly,args.fade,args.drop,args.deaf,args.frame,args.think)<0 or not 0<=args.drop<=1 or args.threads<1:
        parser.error("请检查设备延迟、丢点率和线程数。")
    sys.path.insert(0,str(args.root.resolve()))
    import cv2
    cv2.setNumThreads(1)
    import solver
    from player import Player, Stop
    from fakegame import REAL, FakePhone

    with args.record.open() as data:
        end=next(row for row in map(json.loads,data) if row["event"]=="end")
    assert end["won"] and end["layout"]["complete"] and not end["conflicts"]
    tiles=sorted([(s["x"],s["y"],-s["level"],s["kind"]) for s in end["layout"]["spots"] if s["gone"]], key=lambda t:t[2])
    look=replace(REAL,width=780,height=1712,unit=11.226,left=76.4,top=355.7,bar_top=1387.,bar_gap=8.035)
    class Sim(FakePhone):
        # 虚拟时钟用于可复现对照。墙钟模式下，绘制画面算在取图耗时内。
        frames=0
        fast=True
        started=None
        def clock(self):
            if self.started is None:
                return super().clock()
            return time.perf_counter()-self.started
        def sync(self):
            if self.started is not None:
                super().sleep(max(0.,self.clock()-self.now))
        def sleep(self,seconds):
            if self.started is None:
                return super().sleep(seconds)
            time.sleep(max(0.,seconds))
            self.sync()
        def _background(self):
            im=super()._background()
            if args.rail:
                from PIL import ImageDraw
                d=ImageDraw.Draw(im)
                d.rectangle((34,1375,746,1513),fill=(151,88,32))
                d.rectangle((56,1387,724,1489),fill=(190,124,60))
            return im
        def capture(self):
            self.frames+=1
            if self.started is not None:
                start=self.clock()
                self.sync()
                shot=super().capture()
                self.sleep(args.frame-(self.clock()-start))
                return shot
            self.sleep(args.frame)
            return super().capture()
        def click(self,x,y):
            self.sync()
            super().click(x,y)
            self.sleep(.135 if self.gentle else .083)
    phone=Sim(tiles,look,seed=args.seed,lag=args.lag,fly=args.fly,vanish=args.fade,deaf=args.deaf)
    phone.drop_clicks=args.drop
    if args.freeze:phone.freeze=tuple(args.freeze)
    def report(s):
        if args.verbose: print('%7.3f'%phone.now,s,flush=True)
    p=Player(phone,seconds=args.think,rollouts=args.rollouts,threads=args.threads,say=report,moves=0,undos=0,shuffles=0)
    if args.review:
        if args.review=="observe" and not args.realtime:
            parser.error("观察后台耗时需要 --realtime")
        p.review_mode=args.review
    with solver.Session() as session:
        solver.warm(session)
        p.session=session
        if args.timeline:
            from matchlog import MatchLog
            args.timeline.mkdir(parents=True,exist_ok=False)
            p.log=args.timeline
            p.session=p.trace=MatchLog(p,session,[2,2],"bench")
            p.log=None
            original=p.confirm
            def confirm(brief=False):
                start=phone.clock()
                status = (brief,len(p.world.bar),len(p.clearing),p.settled)
                val=original(brief)
                p.trace.event("bench_confirm",status=status,duration=phone.clock()-start,changed=val is not None)
                return val
            p.confirm=confirm
        t0=time.perf_counter()
        if args.realtime:phone.started=t0
        try: result=p.play(args.steps or len(tiles)+1)
        except Stop as exc:
            result=type(exc).__name__
            if args.verbose:print(str(exc))
        phone.sync()
        wall=time.perf_counter()-t0
        if args.timeline:
            p.trace.event("end",result=result,won=phone.status=="won",used=p.used,log_errors=p.trace.dropped)
            p.trace.file.close()
    print(json.dumps(dict(result=result,device=phone.status,board=len(tiles),moves=p.steps,clicks=phone.clicks,
                     wasted=phone.wasted,shots=phone.frames,peak=phone.crowd,rail=bool(p.eye.rail),
                     virtual_seconds=round(phone.now,3) if not args.realtime else None,wall_seconds=round(wall,3),
                     hold=p.slots.hold,lag=args.lag,fly=args.fly,fade=args.fade,drop=args.drop,
                     review=getattr(p,"review_mode","off"),frame=args.frame,think=args.think,threads=args.threads,
                     rollouts=args.rollouts,realtime=args.realtime),ensure_ascii=False))
    assert p.steps+phone.left()==len(tiles)
    assert not p.used and not phone.sent and not p.revived and phone.crowd<7
    assert (result=="won") == (phone.status=="won")
    assert result in ("won","paused","Lost")

if __name__=="__main__":main()

