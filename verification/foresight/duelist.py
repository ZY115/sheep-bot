"""Public history adapter for the recovery model; no order or identity from the judge."""
from array import array
import ctypes as c
import json
import os
from foundation import WORK,sha,plan48,public,BITS
from predict import T,D,visible_subset,load_path
from analog import Player as Forecast


class Recovery:
    def __init__(self,label,names,worlds):
        assert label.isalnum() and 0<=worlds<=128
        path=WORK/(label+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        original={k:v for k,v in os.environ.items() if k.startswith('STUDY_')}
        settings=plan48.parameters()
        for k in original:del os.environ[k]
        os.environ.update(settings)
        try:
            self.lib=c.CDLL(str(path))
            if self.lib.mentor_start()!=1:raise RuntimeError('Plan48 loading failed')
        finally:
            for k in settings:os.environ.pop(k,None)
            os.environ.update(original)
        self.lib.append.argtypes=[D,c.c_int,c.c_int]
        ptr=c.POINTER(c.c_short)
        self.lib.examine.argtypes=[ptr,c.c_int,ptr,*([c.c_int]*6),D,c.c_int]
        self.lib.paired_scores.argtypes=[D,D,c.c_int,D]
        self.rows=(T*(80*96))()
        self.samples=worlds
        self.flags=0
        for i,n in enumerate(names.split('+')):
            loc=load_path(n)
            fit=json.loads((loc.parent/'fit.json').read_text())
            relay=label.startswith(('duelrelay','duelplus'))
            width=640 if label.startswith('duelwindow') else (448 if relay or label.startswith('duelwide') else 320)
            assert sha(loc)==fit['weights'] and fit['layout']==[width,160,80,240,96,48,8]
            if width>320:
                z=fit['projection']
                if relay:
                    assert z['actor_width']==(256 if label.startswith('duelplus') else 128)
                    assert z['paths']==0
                name=z['actor'] if relay else z['face']
                if i==0:
                    self.posterior=(name,z['posterior'],z['paths'])
                    face=load_path(name)
                    assert sha(face)==z['posterior']
                    raw=face.read_bytes()
                    u=(T*(len(raw)//4)).from_buffer_copy(raw)
                    self.lib.distribution.argtypes=[D,c.c_int,c.c_int]
                    assert self.lib.distribution(u,len(u),int(z['paths']))==1
                else:assert self.posterior==(name,z['posterior'],z['paths'])
            flag=int(fit['args']['flat'])+2*int(fit['args']['no_prior'])
            assert i==0 or (flag==self.flags==0)
            self.flags=flag
            a=loc.read_bytes();w=(T*(len(a)//4)).from_buffer_copy(a)
            assert self.lib.append(w,len(w),int(i==0))==i+1

    def estimate(self,s,stock,order,first,protect):
        q=visible_subset(s)
        if q is None or len(q.tiles)>56 or q.kinds>24 or len(q.bar)>6 or len(q.past)>360:return {}
        if any(k<0 or k>=q.kinds for _,_,_,k in q.past):return {}
        raw=public(q,sum(BITS[k] for k in stock))
        packet=(c.c_short*len(raw)).from_buffer(raw)
        history=array('h',(v for x in q.past for v in x))
        if not history:history.append(0)
        past=(c.c_short*len(history)).from_buffer(history)
        n=self.lib.examine(packet,len(packet),past,len(q.past),q.last,first,protect,self.samples,self.flags,self.rows,96)
        if n<0:raise ValueError('invalid public history or action')
        return {int(self.rows[i]):self.rows[i:i+80] for i in range(0,80*n,80)}


class Player(Forecast):
    def __init__(self,cfg):
        self.voters=Recovery(cfg.library,cfg.weights,cfg.worlds)
