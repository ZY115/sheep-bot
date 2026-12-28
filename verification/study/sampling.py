"""Offline scheduling experiment. Uses the original Player and in-memory phone.

Only the timing of capture calls changes. All tap, recognition, capacity,
timeout, retry and confirmation rules remain inside the original controller.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import pixels
from run import sha,BASE


class Samples(pixels.LayerPlayer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not isinstance(self.phone,pixels.Timeline):raise ValueError('simulator required')
        self.phase='other'
        self.until=None
        self.ordinal=0
        self.last=True
        self.totals=Counter()
        self.state_by_event=Counter()
        self.shot_by_event=Counter()
        self.last_changed=0
        self.entered=None
        self.sequence=[]

    def tally(self,way,lost):
        super().tally(way,lost)
        if self.phone.gentle and self.entered is None:self.entered=self.steps

    def watch(self,clicked,after=None,quick=False,*,final=False):
        delay=0
        if (self.mode&1 and self.phone.gentle and self.paced and quick and self.eye.bar is not None
                and not self.recalled and not final):
            # A longer press need not disable the observer's response history.
            delay=max(0,min(.15,self.early(self.response_times,.126)-self.frame_delay-.05))
        self.enter('watch',delay)
        try:
            verdict,img,went=super().watch(clicked,after,quick,final=final)
            self.count(verdict)
            self.sequence.append((len(clicked),len(went),verdict))
            return verdict,img,went
        finally:self.phase='other'

    def confirm(self,brief=False):
        delay=0.
        if (self.mode&1 and self.phone.gentle and self.paced and self.eye.bar is not None and
                len(self.clearing)==1 and not self.recalled and not self.settled and
                self.crowding() and not self.strange and not self.slots.hold):
            # Only use a lower quantile that has already been confirmed at
            # least six times. Leave a large margin to observe the transition.
            if len(self.clear_times)>=6:
                age=self.phone.clock()-self.clearing[0][1]
                delay=max(0,min(.48,self.early(self.clear_times,.0)-age-.18))
        self.enter('confirm',delay)
        try:
            result=super().confirm(brief)
            self.count('unchanged' if result is None else 'changed')
            return result
        finally:self.phase='other'

    def enter(self,stage,delay):
        self.phase=stage
        self.until=self.phone.clock()+delay
        self.ordinal=0
        self.last=True
        self.last_changed=0

    def count(self,verdict):
        key=self.phase+('.slow.' if self.phone.gentle else '.normal.')+verdict
        self.state_by_event[key]+=1
        self.shot_by_event[key]+=self.ordinal

    def shoot(self):
        key=self.phase+('.slow' if self.phone.gentle else '.normal')
        self.totals[key]+=1
        if self.phase!='other':
            delay=0.
            if self.ordinal==0:
                delay=self.until-self.phone.clock()
            elif self.mode&2 and not self.last and self.ordinal-self.last_changed>=2:
                # A repeated screen is never an acknowledgement. Poll less
                # often only while the old controller would still be waiting.
                delay=self.at+min(.12,.032+.012*(self.ordinal-self.last_changed))-self.phone.clock()
            if delay>1.e-6:self.timed('wait',self.phone.sleep,delay)
        img=super().shoot()
        if self.phase!='other':
            self.ordinal+=1
            self.last=self.beat>=self.at
            if self.last:self.last_changed=self.ordinal
        return img


def simulate(a):
    class TestPlayer(Samples):
        mode=a.mode
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            holders.append(self)
    class Screen(pixels.Screen):
        def __init__(self,*args,**kwargs):
            kwargs.update(lag=a.lag,fly=a.fly,vanish=a.vanish,deaf=a.deaf)
            super().__init__(*args,**kwargs)
            self.hasty=a.hasty
    base,phone=pixels.LayerPlayer,pixels.Screen
    holders=[]
    try:
        pixels.LayerPlayer=TestPlayer
        pixels.Screen=Screen
        pixels.run(a,a.policy)
    finally:
        pixels.LayerPlayer,pixels.Screen=base,phone
    obj,=holders
    result=json.loads((a.out/(a.policy+'.json')).read_text(encoding='utf8'))
    assert sum(obj.totals.values())==result['frames']
    stats=dict(controller=sha(__file__),player=sha(Path(__file__).resolve().parents[2]/'player.py'),
               mode=a.mode,events=obj.state_by_event,images=obj.shot_by_event,totals=obj.totals,
               gentle_after=obj.entered,lag=a.lag,fly=a.fly,vanish=a.vanish,hasty=a.hasty,deaf=a.deaf,
               response_log=hashlib.sha256(json.dumps(obj.sequence).encode()).hexdigest(),
               result=sha(a.out/(a.policy+'.json')))
    (a.out/'observer.json').write_text(json.dumps(stats,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print(a.mode,obj.entered,dict(obj.totals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('policy')
    p.add_argument('--mode',type=int,choices=range(4),default=0)
    p.add_argument('--drop',type=float,default=.03)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--left',type=float,default=30.8)
    p.add_argument('--lag',type=float,default=.30)
    p.add_argument('--fly',type=float,default=.42)
    p.add_argument('--vanish',type=float,default=.46)
    p.add_argument('--hasty',type=float,default=0.)
    p.add_argument('--deaf',type=float,default=0.)
    p.set_defaults(area=1,trace=True,archived=False,verbose=False,weighted=False,
                   only_missing=False,recognized=False)
    a=p.parse_args()
    if not 0<=a.drop<=a.drop+a.hasty<1 or min(a.deaf,a.fly,a.lag,a.vanish)<0:
        p.error('invalid simulator parameters')
    a.out.mkdir(exist_ok=False)
    if os.name=='nt':pixels.windows_fonts()
    pixels.cv2.setNumThreads(1)
    simulate(a)
