"""Experimental poll scheduling for the simulated screen tests only.

All choices and all positive acknowledgements stay with the original Player.
The clock controls when to ask for another image, never whether a tap worked.
"""
from player import Player
import solver


class Scheduled(Player):
    def obstructed(self,clicked,after,quick):
        # The next planned tap needs space still occupied by a clearing
        # triple. Oversampling identical frames here cannot release it.
        if (quick and after is not None and self.paced and not self.recalled
                and self.eye.bar and not self.strange and not self.phone.gentle
                and len(self.clearing)==1 and self.slots.hold is None
                and not self.slow("一口气") and self.lit(after)
                and all(f.sure and self.lit(f) and not loose for f,loose in clicked)):
            kind,since=self.clearing[0]
            want=self.world.bar
            for f,_ in clicked:want=solver.push(want,f.kind)
            if after.kind==kind or len(want)+3>=6+(want.count(after.kind)==2):
                return since
        return None

    def watch(self,clicked,after=None,quick=False,*,final=False):
        since=self.obstructed(clicked,after,quick)
        if since is not None:
            # Leave room for observing the landing and the subsequent
            # fade. Do not skip all observations of an in-flight trio.
            fly=self.early(self.slots.fly[-32:],.59)
            deadline=since+min(.71,max(.18,fly-.095))
            delay=deadline-self.phone.clock()-self.frame_delay
            if delay>.03:self.timed("wait",self.phone.sleep,min(.47,delay))
        return super().watch(clicked,after,quick,final=final)


class Polled(Scheduled):
    """Keep sampling the response. Back off while a pending triple fades."""
    window=None
    def watch(self,clicked,after=None,quick=False,*,final=False):
        since=self.obstructed(clicked,after,quick)
        if since is not None:
            start=self.phone.clock()+max(.32,self.early(self.response_times,.22)+.08)
            until=since+min(.99,self.early(self.clear_times,1.08)-.12)
            self.window=(start,until)
        try:
            return Player.watch(self,clicked,after,quick,final=final)
        finally:
            self.window=None

    def timed(self,stage,fn,*args,**kwargs):
        if self.window is not None and stage=='wait' and len(args)==1 and fn==self.phone.sleep:
            now=self.phone.clock()
            start,until=self.window
            if start<=now<until:
                args=(max(args[0],min(.18,until-now-self.frame_delay)),)
        return super().timed(stage,fn,*args,**kwargs)


class Adaptive(Polled):
    """Set a polling window from all still-pending clears. No early success."""
    def watch(self,clicked,after=None,quick=False,*,final=False):
        if (quick and not final and self.paced and not self.recalled and self.eye.bar
                and not self.strange and not self.phone.gentle and self.clearing
                and after is not None and self.lit(after) and not self.slow("一口气")
                and all(f.sure and self.lit(f) and not loose for f,loose in clicked)):
            now=self.phone.clock()
            hold=self.slots.hold
            pending=[(k,t) for k,t in self.clearing if hold is None or now-t<hold]
            want=self.world.bar
            for f,_ in clicked:want=solver.push(want,f.kind)
            # Back off only until the earliest busy group might free space.
            if pending and (any(k==after.kind for k,t in pending)
                    or len(want)+3*len(pending)>=6+(want.count(after.kind)==2)):
                end=min(t for k,t in pending)
                delay=min(1.,self.early(self.clear_times,1.11)-.12)
                if hold is not None:delay=min(delay,hold-.05)
                begin=now+max(.28,self.early(self.response_times,.21)+.06)
                if begin<end+delay:self.window=(begin,end+delay)
        try:
            return Player.watch(self,clicked,after,quick,final=final)
        finally:
            self.window=None
