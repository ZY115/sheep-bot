"""Virtual-time Windows replay through the existing pixel recognizer and tap code.

Uses only synthetic development levels and process-local copies of settings.
Unlike a decision benchmark, plans here may be split before being executed.
Nothing in this script connects to a real device.
"""
import argparse
import json
import os
import threading
import time
import statistics
import sys
import math
from dataclasses import replace
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from run import BASE, indexed, sha
from decider import parameters
from prefix import Pipe
import cv2
import fakegame
from PIL import Image,ImageFont,ImageDraw
from player import Player, Stop
import solver


def windows_fonts():
    fonts=Path(os.environ['WINDIR'])/'Fonts'
    @lru_cache(maxsize=None)
    def face(size):
        return ImageFont.truetype(str(fonts/'msyh.ttc'),size)
    emoji=ImageFont.truetype(str(fonts/'seguiemj.ttf'),160)
    @lru_cache(maxsize=None)
    def icon(ch,size):
        im=Image.new('RGBA',(320,320))
        ImageDraw.Draw(im).text((160,160),ch.replace('\ufe0f',''),font=emoji,embedded_color=True,anchor='mm')
        if im.getbbox() is None:raise ValueError('missing glyph')
        im=im.crop(im.getbbox())
        k=size/max(im.size)
        return im.resize((max(1,round(im.width*k)),max(1,round(im.height*k))),Image.LANCZOS)
    assert len({icon(ch,64).tobytes() for ch in fakegame.ICONS})==len(fakegame.ICONS)
    fakegame._font=face
    fakegame._icon=icon


class Sim(fakegame.FakePhone):
    fast=True
    frames=0
    shot_s=.028
    press_s=.083
    def _background(self):
        im=super()._background()
        d=ImageDraw.Draw(im)
        d.rectangle((34,1375,746,1513),fill=(151,88,32))
        d.rectangle((56,1387,724,1489),fill=(190,124,60))
        return im
    def capture(self):
        self.frames+=1
        self.sleep(self.shot_s)
        return super().capture()
    def click(self,x,y):
        super().click(x,y)
        self.sleep(max(.135,self.press_s) if self.gentle else self.press_s)


class Timeline(Sim):
    """Process animation events at their own timestamps between two polls.

    In the original fake phone a flight starts at the end of the first
    sleep crossing the click time. Sparse polling can thus delay the phone
    itself. Keep this independent clock in the environment, not the solver.
    """
    def sleep(self,seconds):
        if seconds<0:raise ValueError('negative delay')
        target=self.now+seconds
        while True:
            earliest=min([target]+[t[0] for t in self.touches]+
                         [t[1] for t in self.moving]+[t[1] for t in self.fading])
            self.now=max(self.now,earliest)
            self._settle()
            if self.now>=target:break


class Session(Pipe):
    def __init__(self,exe,model,cfg):
        import subprocess
        env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
        env.update(cfg)
        self.child=subprocess.Popen([str(exe),str(model),'--session'],env=env,
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.lock=threading.Lock()
        self.durations=[]
        self.search=0
        self.length=[]
        self.records=[]
    def request(self,text,timeout):
        with self.lock:
            t=time.perf_counter()
            answer=super().request(text,timeout)
            self.durations.append((time.perf_counter()-t)*1000)
            rows=answer.splitlines()
            self.search+=int(any(r and r[0].isdecimal() and int(r.split()[3])>0 for r in rows))
            self.length.extend(len(r.split())-1 for r in rows if r.startswith('line '))
            self.records.append((text,answer))
            return answer


def replay(args,case,policy):
    cohort=BASE/'dev'
    file=cohort/f'{case}.txt'
    meta=indexed(cohort/'manifest.csv')[case]
    assert sha(file)==meta['sha256']
    cards=[tuple(map(int,row.split())) for row in file.read_text().splitlines()]
    assert len(cards)==int(meta['n'])
    if any(t>=len(fakegame.ICONS) for x,y,z,t in cards):raise ValueError('missing kind')
    # Synthetic boards can be 64 units wide. Centre them independently of
    # the horizontal offset measured on an individual narrower phone level.
    look=replace(fakegame.REAL,width=780,height=1712,unit=11.226,left=30.8,top=355.7,bar_top=1387.,bar_gap=8.035)
    assert all(0<=look.left+look.unit*x<=look.width-look.unit*8 and
               0<=look.top+look.unit*y<=look.bar_top-look.unit*9 for x,y,z,t in cards)
    sim=Timeline if args.timeline else Sim
    shot,tap,lag,fly,vanish=args.latency
    phone=sim(cards,look,seed=args.seed,lag=lag,fly=fly,vanish=vanish,deaf=args.deaf)
    phone.shot_s=shot
    phone.press_s=tap
    phone.drop_clicks=args.drop
    if args.freeze:phone.freeze=tuple(args.freeze)
    def trace(text):
        if args.verbose:print(round(phone.now,3),text,flush=True)
    controller=Player
    if args.schedule:
        from schedule import Scheduled
        controller=Scheduled
    if args.poll:
        from schedule import Polled
        controller=Polled
    if args.adaptive:
        from schedule import Adaptive
        controller=Adaptive
    if args.rhythm:
        from schedule import Rhythm
        controller=Rhythm
    player=controller(phone,seconds=0,rollouts=240,threads=1,say=trace,moves=0,undos=0,shuffles=0)
    player.review_mode='off'
    profile=defaultdict(lambda:[0,0,0.])
    def count(name):
        method=getattr(player,name)
        def measure(*a,**kw):
            before=phone.now
            frames=phone.frames
            result=method(*a,**kw)
            key=name
            if name=='watch':
                key+='-'+result[0]+('-more' if len(a)>1 and a[1] else '-last')
            if name=='press':key+='-'+str(len(result))
            if name=='confirm':key+='-brief' if kw.get('brief') else '-full'
            totals=profile[key]
            totals[0]+=1;totals[1]+=phone.frames-frames;totals[2]+=phone.now-before
            return result
        setattr(player,name,measure)
    for key in ('watch','press','confirm'):count(key)
    settings=parameters(policy)
    with Session(args.exe,solver.NET,settings) as session:
        solver.warm(session)
        session.durations.clear();session.search=0;session.length.clear();session.records.clear()
        player.session=session
        start=time.perf_counter()
        note=''
        try:result=player.play(args.steps or len(cards)+1)
        except Stop as err:
            result=type(err).__name__
            note=str(err)[:140]
        wall=time.perf_counter()-start
    if args.keep:
        path=args.out.parent/(args.out.stem+'-'+policy+'-'+str(case)+'.frames')
        with path.open('x',encoding='utf8') as f:
            for record in session.records:print(json.dumps(record),file=f)
    latency=sorted(session.durations)
    p95=latency[math.ceil(.95*len(latency))-1] if latency else 0
    correct=player.steps+phone.left()==len(cards)
    assert not phone.sent and not player.used and not player.revived
    row=dict(arm=policy,case=case,group=meta['group'],board=meta['sha256'],n=len(cards),
             solver=sha(args.exe),weights={k:sha(v) for k,v in settings.items() if v.endswith('.bin')},
             seed=args.seed,drop=args.drop,freeze=args.freeze,limit=args.steps,schedule=args.schedule,poll=args.poll,
             adaptive=args.adaptive,rhythm=args.rhythm,timeline=args.timeline,latency=args.latency,deaf=args.deaf,
             result=result,device=phone.status,steps=player.steps,accepted=len(cards)-phone.left(),
             synchronized=correct,clicks=phone.clicks,wasted=phone.wasted,shots=phone.frames,
             peak=phone.crowd,rail=bool(player.eye.rail),requests=len(latency),
             searches=session.search,plans=len(session.length),offered=sum(session.length),
             device_s=round(phone.now,3),wall_s=round(wall,3),
             median_ms=round(statistics.median(latency),3) if latency else None,p95_ms=round(p95,3),
             profile={k:[n,m,round(t,3)] for k,(n,m,t) in profile.items()},stopped=note)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--cases',nargs='+',type=int,default=[4])
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--drop',type=float,default=0.)
    p.add_argument('--freeze',nargs=2,type=float)
    p.add_argument('--timeline',action='store_true')
    p.add_argument('--latency',nargs=5,type=float,default=(.028,.083,.30,.42,.46),
                   metavar=('SHOT','PRESS','LAG','FLIGHT','FADE'))
    p.add_argument('--deaf',type=float,default=0.)
    p.add_argument('--verbose',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--schedule',action='store_true')
    group.add_argument('--poll',action='store_true')
    group.add_argument('--adaptive',action='store_true')
    group.add_argument('--rhythm',action='store_true')
    p.add_argument('--keep',action='store_true',help='Local synthetic public decision requests only')
    a=p.parse_args()
    if min(a.latency)<=0 or a.deaf<0 or not 0<=a.drop<1:p.error('invalid simulated timings')
    if os.name=='nt':windows_fonts()
    cv2.setNumThreads(1)
    with a.out.open('x',encoding='utf-8') as f:
        for case in a.cases:
            for arm in a.arms:
                row=replay(a,case,arm)
                print(json.dumps(row,ensure_ascii=False),file=f,flush=True)


if __name__=='__main__':
    main()
