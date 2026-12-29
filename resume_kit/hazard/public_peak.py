"""Single-frame inference. No simulation engine, deck metadata or hindsight calls."""
from array import array
from ctypes import c_float,c_int,POINTER,CDLL
from itertools import chain
from math import exp,isfinite

KERNEL="publicPeak1"
COUNT=4
D=128
PER=(129*96+97*48+97*32+33+49*32+96*32+33)


def prob(a):
    e=exp(-abs(a))
    return 1/(1+e) if a>=0 else e/(1+e)


def value(entries,old,allowed=None):
    assert 0<=old<len(entries)
    n=len(entries[0])//2
    mix=[prob(v) for v in entries[0][::2]]
    rates=[sum(g*prob(x) for g,x in zip(mix,row[1::2],strict=True))/n for row in entries]
    assert all(isfinite(z) for z in rates)
    if allowed is None:allowed=range(len(entries))
    best=max(allowed,key=lambda i:(rates[i],i==old,-i),default=old)
    return best,rates[best]-rates[old]


def stopping(games):
    # games consists of a list of nonnegative scores for each trajectory.
    # A nonexistent next decision means zero payoff for that continuation.
    reached={}
    for i,values in enumerate(games):
        for j,v in enumerate(values):
            assert 0<=v<=1
            reached.setdefault(j,[]).append(i)
    future=[0.]*len(games)
    rules=[0.]*len(reached)
    for j in reversed(range(len(reached))):
        rows=reached[j]
        reservation=sum(future[i] for i in rows)/len(rows)
        rules[j]=reservation
        for i in rows:
            if games[i][j]>reservation:future[i]=games[i][j]
    assert all(next((v for j,v in enumerate(line) if v>rules[j]),0.)==t
               for line,t in zip(games,future,strict=True))
    return rules


class Public:
    def __init__(self,dll,raw,models=COUNT):
        self.lib=CDLL(str(dll))
        proc=self.fn=self.lib.estimate_peak
        p=POINTER(c_float)
        proc.argtypes=[c_int,c_int,POINTER(c_int),p,c_int,c_int,p,p]
        proc.restype=c_int
        self.w=array("f")
        self.w.frombytes(raw)
        self.models=models
        assert self.w.itemsize==4 and len(self.w)==2*D+models*PER
        self.p=(c_float*len(self.w)).from_buffer(self.w)

    def batch(self,sizes,matrix,destination):
        lens=array("i",sizes)
        n=sum(lens)
        assert len(matrix)==D*n and len(destination)==2*n*self.models
        sz=(c_int*len(lens)).from_buffer(lens)
        inp=(c_float*len(matrix)).from_buffer(matrix)
        out=(c_float*len(destination)).from_buffer(destination)
        assert self.fn(len(lens),n,sz,inp,self.models,len(self.w),self.p,out)==0

    def evaluate(self,view):
        n=len(view.ids)
        x=array("f",chain.from_iterable(view.features))
        row=2*self.models
        output=array("f",[0.])*(row*n)
        self.batch([n],x,output)
        return [output[i:i+row] for i in range(0,len(output),row)]
