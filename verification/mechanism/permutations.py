"""Seeded conditional permutation diagnostics. Only aggregate counters are written."""
import argparse
from collections import Counter
from itertools import combinations
from math import sqrt
import time
import torch
from evidence import complete, partial, prefix, read_recent, save
from structure import shape, direct, alignment

BASE = 202612270154
DEVICE = None


def ints(v):
    return torch.tensor(v,device=DEVICE,dtype=torch.long)


class Sampler:
    def __init__(self,values,groups):
        self.values = ints(values)
        self.z = ints(groups)
        self.order = self.z.argsort(stable=True)
        self.inv = self.order.argsort()

    def __call__(self,count,rng):
        key = torch.rand((count,len(self.values)),dtype=torch.float64,device=DEVICE,
                         generator=rng) + self.z
        sorted_keys,src = key.sort(1)
        collisions = (sorted_keys[:,1:]==sorted_keys[:,:-1]).any(1)
        # The callers assert zero ties. The group bands don't overlap.
        vals = self.values[src[:,self.inv]]
        return vals,collisions.sum()


class Measures:
    def __init__(self,a):
        pts,self.axes,self.edges = shape(a)
        self.c = [a[k] for k in pts]
        self.types = max(self.c)+1
        self.offset = {name:(ints(z)-1)*self.types for name,z in self.axes.items()}
        self.edges_gpu = {name:ints(pairs).T.contiguous() for name,pairs in self.edges.items()}
        self.sizes = {name:max(z) for name,z in self.axes.items()}

    def score(self,c):
        b = len(c)
        out = {}
        for name,off in self.offset.items():
            m = self.sizes[name]
            hist = c.new_zeros((b,m*self.types),dtype=torch.int32)
            hist.scatter_add_(1,c+off,torch.ones_like(c,dtype=torch.int32))
            out[name+'_pairs'] = (hist*(hist-1)).sum(1)//2
            out[name+'_triples'] = (hist//3).sum(1)
            prefix = hist.reshape(b,m,self.types).cumsum(1,dtype=torch.int32)
            out[name+'_residual'] = (prefix[:,:-1]%3).sum((1,2))
        for name,(j,k) in self.edges_gpu.items():
            out[name] = (c[:,j]==c[:,k]).sum(1)
        return out

    def verify(self,draws,fixed):
        obs = self.score(draws)
        vals = torch.stack(list(obs.values()),1).tolist()
        start = Counter(zip(self.c,fixed))
        for v,row in zip(vals,draws.tolist()):
            assert Counter(zip(row,fixed))==start
            exact = direct(row,self.axes,self.edges)
            assert [exact[k] for k in obs]==v


class Report:
    def __init__(self,scores):
        self.keys = list(scores)
        self.obs = torch.stack(list(scores.values()),1)
        self.stats = self.obs.new_zeros((4,len(scores)))
        self.count = 0

    def update(self,scores):
        assert list(scores)==self.keys
        v = torch.stack(list(scores.values()),1)
        self.stats += torch.stack((v.sum(0),(v*v).sum(0),(v<=self.obs).sum(0),(v>=self.obs).sum(0)))
        self.count += len(v)

    def produce(self):
        n = self.count
        out = {}
        for name,o,(s,q,lo,hi) in zip(self.keys,self.obs[0].tolist(),self.stats.T.tolist()):
            out[name] = dict(value=o, mean=round(s/n,6), sd=round(sqrt(max(0.,q/n-(s/n)**2)),6),
                             le=lo, ge=hi,p2=min(1.,2*(1+min(lo,hi))/(n+1)))
        return out


def batches(n,chunk):
    for j in range(0,n,chunk):
        yield min(n-j,chunk)


def board(a,seed,n,batch):
    measure = Measures(a)
    ans = {'reference':alignment(a)}
    for j,method in enumerate(['global','depth','height']):
        rng = torch.Generator(device=DEVICE).manual_seed(seed+j)
        z = [0]*len(a) if method=='global' else measure.axes[method]
        sample = Sampler(measure.c,z)
        ref = sample.values[None,:]
        report = Report(measure.score(ref))
        measure.verify(ref,z)
        collisions = ints(0)
        for k,b in enumerate(batches(n,batch)):
            draws,ties = sample(b,rng)
            collisions += ties
            if k==0:measure.verify(draws[:40],z)
            report.update(measure.score(draws))
        assert not collisions.item() and n==report.count
        out = report.produce()
        if method!='global':
            assert all(s['sd']==0 and s['value']==s['mean'] for t,s in out.items()
                       if t.startswith(method+'_'))
        else:
            c = Counter(a.values())
            p = sum(x*(x-1) for x in c.values())/(len(a)*(len(a)-1))
            for name,edges in measure.edges.items():
                stat = out[name]
                assert abs(p*len(edges)-stat['mean'])<8*stat['sd']/sqrt(n)+1e-5
        ans[method] = out
        print(len(a),method,[(k,v['value'],v['mean'],v['p2']) for k,v in out.items() if v['sd']],flush=True)
    return ans


def opening(maps,seed,n,batch):
    obs = [prefix(a,1) for a in maps.values()]
    points,_,edges = shape(obs[0])
    assert all(sorted(o)==points for o in obs)
    groups = [i for i in range(len(obs)) for _ in points]
    m = len(points)
    sample = Sampler([o[k] for o in obs for k in points],groups)
    u,v = ints(list(combinations(range(m),2))).T.contiguous()
    tests = {s:ints(x).T.contiguous() for s,x in edges.items()}
    def scores(c):
        blocks = c.reshape(len(c),len(obs),m)
        matches = (blocks[:,:,u]==blocks[:,:,v]).sum(1)
        answer = dict(shared=((matches*(matches-1))//2).sum(1))
        for name,(a,b) in tests.items():
            answer[name] = (blocks[:,:,a]==blocks[:,:,b]).sum((1,2))
        return answer
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    ref = scores(sample.values[None,:])
    assert ref['shared'].item()==sum(sum(i[x]==i[y] and j[x]==j[y] for x,y in combinations(points,2))
                                    for i,j in combinations(obs,2))
    report = Report(ref)
    collisions = ints(0)
    for k,b in enumerate(batches(n,batch)):
        draws,ties = sample(b,rng)
        collisions += ties
        if k==0:
            assert all(Counter(zip(row,groups))==Counter(zip(sample.values.tolist(),groups))
                       for row in draws[:24].tolist())
        report.update(scores(draws))
    assert not collisions.item() and n==report.count
    result = report.produce()
    print('recent',result,flush=True)
    return result


def adjust(tree):
    def leaves(node):
        if isinstance(node,dict):
            if 'p2' in node and 'sd' in node and node['sd']:
                yield node
            else:
                for v in node.values():
                    yield from leaves(v)
    cells = sorted(leaves(tree),key=lambda t:t['p2'])
    current = 0.
    for i,s in enumerate(cells):
        current = min(1.,max(current,(len(cells)-i)*s['p2']))
        s['holm'] = current
    return len(cells)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=1000000)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--name',default='permutations')
    args = p.parse_args()
    DEVICE = args.device
    assert __debug__ and args.n>=1024 and args.batch>0
    torch.set_num_threads(1)
    now = time.perf_counter()
    out = dict(n=args.n,batch=args.batch,seed=BASE,torch=str(torch.__version__),
               gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None)
    for i,a in complete().items():
        out[i] = board(a,BASE+10*i,args.n,args.batch)
    maps,_ = partial(read_recent())
    out['opening'] = opening(maps,BASE,args.n,args.batch)
    out['holm_tests'] = adjust(out)
    save(args.name,out)
    print('seconds',round(time.perf_counter()-now,2))
