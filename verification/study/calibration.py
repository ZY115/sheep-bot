"""Experiment with adaptive first screen capture in the offline controller.

Delays are learned only on designated probe calls so a late capture cannot move
the target indefinitely. This affects capture times only. Never complete any
part of a tap or a clear based on elapsed time.
"""
import argparse
from collections import Counter,deque
import json
import os
from pathlib import Path
import sampling
from run import sha


class ProbeHistory(deque):
    """Same contents for the underlying Player, separate samples from probe calls."""
    def __init__(self,history):
        super().__init__(history,maxlen=history.maxlen)
        self.samples=deque(maxlen=history.maxlen)
        self.probing=True
        self.eligible=0

    def append(self,value):
        super().append(value)
        if self.probing:self.samples.append(value)

    def delay(self,enabled):
        if not enabled:
            self.probing=True
            return 0.
        self.eligible+=1
        self.probing=len(self.samples)<6 or self.eligible%8==0
        if self.probing:return 0.
        ordered=sorted(self.samples)
        return min(ordered[len(ordered)//5],min(list(self.samples)[-5:])+.035)


class Calibrated(sampling.Samples):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.response_times=ProbeHistory(self.response_times)
        self.clear_times=ProbeHistory(self.clear_times)
        self.postponed=Counter()
        self.extra=0.
        self.protect_landing=False

    def watch(self,clicked,after=None,quick=False,*,final=False):
        enable=(self.mode&4 and quick and self.paced and self.eye.bar is not None
                and not self.recalled and not final)
        target=self.response_times.delay(enable)
        self.extra=max(0.,min(.32,target-self.frame_delay-.006))
        return super().watch(clicked,after,quick,final=final)

    def confirm(self,brief=False):
        enable=(self.mode&8 and self.paced and self.eye.bar is not None and not self.recalled
                and len(self.clearing)==1 and not self.settled and self.crowding()
                and not self.strange and self.slots.hold is None)
        target=self.clear_times.delay(enable)
        self.extra=0.
        self.protect_landing=False
        if target:
            age=self.phone.clock()-self.clearing[0][1]
            self.extra=max(0.,min(.76,target-age-max(.065,2*self.frame_delay+.01)))
            # An intermediate tray observation can positively establish landing.
            # Let the normal brief check see it before delaying a later capture.
            self.protect_landing=bool(brief and self.empty_tray and not self.phone.gentle
                                     and self.last_landing!=(*self.clearing[0],self.world.bar))
        return super().confirm(brief)

    def enter(self,stage,delay):
        super().enter(stage,delay)
        self.deadline=self.phone.clock()+self.extra

    def shoot(self):
        if self.phase!='other':
            if self.phase=='watch':eligible=self.ordinal==0
            elif self.protect_landing:
                eligible=(self.ordinal==1 and len(self.clearing)==1 and
                          self.last_landing==(*self.clearing[0],self.world.bar))
            else:eligible=self.ordinal==0
            if eligible:
                wait=self.deadline-max(self.phone.clock(),self.until)
                if wait>1.e-6:
                    self.postponed[self.phase]+=1
                    self.timed('wait',self.phone.sleep,self.deadline-self.phone.clock())
        return super().shoot()


def simulate(args):
    selected=[]
    class Instrument(Calibrated):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            selected.append(self)
    original=sampling.Samples
    try:
        sampling.Samples=Instrument
        sampling.simulate(args)
    finally:sampling.Samples=original
    agent,=selected
    stats=dict(calibration=sha(__file__),observer=sha(args.out/'observer.json'),
               postponements=agent.postponed,mode=args.mode,
               watch_samples=len(agent.response_times.samples),clear_samples=len(agent.clear_times.samples))
    with (args.out/'calibration.json').open('x',encoding='utf8')as f:json.dump(stats,f,indent=2)
    print(stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('exe',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('policy')
    parser.add_argument('--mode',type=int,choices=(0,3,7,11,15),default=15)
    for name,value in dict(drop=.03,left=30.8,lag=.30,fly=.42,vanish=.46,hasty=0.,deaf=0.).items():
        parser.add_argument('--'+name,type=float,default=value)
    parser.add_argument('--seed',type=int,default=0)
    parser.set_defaults(area=1,trace=True,archived=False,verbose=False,weighted=False,
                        only_missing=False,recognized=False)
    args=parser.parse_args()
    if not 0<=args.drop<=args.drop+args.hasty<1 or min(args.deaf,args.fly,args.lag,args.vanish)<0:
        parser.error('invalid simulator parameters')
    args.out.mkdir(exist_ok=False)
    if os.name=='nt':sampling.pixels.windows_fonts()
    sampling.pixels.cv2.setNumThreads(1)
    simulate(args)
