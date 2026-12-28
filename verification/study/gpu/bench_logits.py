"""Direct 192-column actor. Compare the exported C++ and CUDA FP32 scores.
Compute from the same packed public matrices. Each host request waits for
the result, including packing into a pinned buffer, H2D, D2H and unpacking.
Resident requests are a separate diagnostic and omit the PCIe round trip.
"""
import argparse
import csv
import hashlib
import json
import statistics as stats
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open('rb') as f:
        chunks=[]
        while n:=f.read(4):
            k=int.from_bytes(n,'little')
            if not 0<k<=64:raise ValueError('bad action count')
            x=np.frombuffer(f.read(192*k*4),dtype='<f4').reshape(k,192)
            chunks.append(x)
    starts=np.cumsum([0]+list(map(len,chunks)))
    return starts,np.concatenate(chunks)


def cpu(args):
    subprocess.run([args.exe,args.player.with_suffix('.bin'),args.data,args.out/'gold.f32',
                    args.out/'cpu.csv',str(args.reps),*map(str,args.batch)],check=True)


def summary(args,device):
    with (args.out/f'{device}.csv').open() as f:
        data=list(csv.DictReader(f))
    all_rows=[]
    for engine,b in dict.fromkeys((r['engine'],int(r['batch'])) for r in data):
        records=[r for r in data if r['engine']==engine and int(r['batch'])==b]
        assert len(records)==args.reps
        times=[float(r['us'])/int(r['batches']) for r in records]
        med=stats.median(times)
        row=dict(engine=engine,batch=b,states=int(records[0]['frames']),candidates=int(records[0]['rows']),
                 us_per_batch=round(med,3),states_per_s=round(b*1e6/med),best_us=round(min(times),3),
                 worst_us=round(max(times),3))
        print(engine,b,'request us',row['us_per_batch'],'states/s',row['states_per_s'],flush=True)
        all_rows.append(row)
    return all_rows


# This actor is separable, so several ragged action lists can share one GEMM.
# Ignore the unused critic. The CPU scorer omits it as well.
class Actor:
    def __init__(self,path):
        p=torch.load(path,map_location='cpu',weights_only=True)
        assert p['first.weight'].shape==(64,192) and 'fuse.weight' not in p
        assert not any(k.startswith('links.') for k in p)
        assert not torch.any(p['prior'][80:])
        self.p={k:v.cuda() for k,v in p.items()}

    def __call__(self,x):
        p=self.p
        h=F.silu(F.linear(x,p['first.weight'],p['first.bias']))
        z=F.silu(F.linear(h,p['mid.weight'],p['mid.bias']))
        return F.linear(z,p['actor.weight'],p['actor.bias']).flatten()+F.linear(x,p['prior'][None]).flatten()


class Graph:
    def __init__(self,n,net,stream):
        self.n=n
        self.h=torch.zeros((n,192),pin_memory=True)
        self.v=torch.empty(n,pin_memory=True)
        self.host,self.result=self.h.numpy(),self.v.numpy()
        self.x=torch.zeros((n,192),device='cuda')
        self.net=net
        with torch.cuda.stream(stream):
            for _ in range(5):self.call(True)
        stream.synchronize()
        self.resident=torch.cuda.CUDAGraph()
        self.roundtrip=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.resident,stream=stream):
            self.y=self.call(False)
        with torch.cuda.graph(self.roundtrip,stream=stream):
            self.call(True)
        stream.synchronize()

    def call(self,host):
        if host:self.x.copy_(self.h,non_blocking=True)
        q=self.net(self.x)
        if host:self.v.copy_(q,non_blocking=True)
        return q

    def transfer(self,data,out,stream):
        self.host[:len(data)]=data
        self.roundtrip.replay()
        stream.synchronize()
        out[:]=self.result[:len(data)]


def check(starts,gold,result):
    assert len(gold)==len(result) and np.isfinite(result).all()
    delta=float(np.max(np.abs(gold-result)))
    disagree=0
    worst=0
    for a,b in zip(starts,starts[1:]):
        u,v=gold[a:b],result[a:b]
        i,j=u.argmax(),v.argmax()
        disagree+=int(i!=j)
        worst=max(worst,float(u[i]-u[j]))
    assert delta<.002 and worst<.001,(delta,worst)
    return dict(max_abs=delta,disagree=disagree,max_regret=worst)


@torch.inference_mode()
def cuda(args):
    torch.backends.cuda.matmul.allow_tf32=False
    net=Actor(args.player)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    starts,x=read(args.data)
    gold=np.fromfile(args.out/'gold.f32',dtype='<f4')
    assert int(starts[-1])==len(gold)
    take=min(len(starts)-1,args.limit or len(starts)-1)
    details={}
    out=np.empty_like(gold)
    with (args.out/'cuda.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('engine batch round frames rows batches us checksum'.split())
        for batch in args.batch:
            frames=take//batch*batch
            assert frames>0
            count=int(starts[frames])
            multiple=max(4,2**max(0,(batch.bit_length()-1)//2+2))
            ends=[(int(starts[i]),int(starts[i+batch])) for i in range(0,frames,batch)]
            bins=[((b-a+multiple-1)//multiple)*multiple for a,b in ends]
            graphs={n:Graph(n,net,stream) for n in sorted(set(bins))}
            tests=[(graphs[n],x[a:b],out[a:b]) for (a,b),n in zip(ends,bins)]
            print('cuda',batch,frames,count,'padded',sum(bins),'shapes',len(graphs),flush=True)
            with torch.cuda.stream(stream):
                # Single synchronous response, scores must be back in ordinary
                # host memory before submitting the next group of observations.
                for g in graphs.values():g.transfer(x[:g.n],out[:g.n],stream)
                for r in range(args.reps):
                    begin=time.perf_counter_ns()
                    for g,data,output in tests:g.transfer(data,output,stream)
                    us=(time.perf_counter_ns()-begin)*.001
                    w.writerow(['host',batch,r,frames,count,len(ends),us,float(out[:count].sum(dtype=np.float64))])
                    f.flush()
                    if r==0:
                        result=check(starts[:frames+1],gold[:count],out[:count])
                        details[batch]=dict(**result,frames=frames,actions=count,padded=sum(bins))
                        print(result,flush=True)
                    else:assert np.max(np.abs(gold[:count]-out[:count]))<.002
                # All inputs already in device memory. Device-side packing
                # from the same flat rows and collecting outputs are included.
                if not args.skip_resident:
                    d=torch.from_numpy(x[:count]).cuda()
                    result=torch.empty(count,device='cuda')
                    seq=[(graphs[n],d[a:b],result[a:b]) for (a,b),n in zip(ends,bins)]
                    stream.synchronize()
                    for r in range(args.reps):
                        begin=time.perf_counter_ns()
                        for g,part,output in seq:
                            g.x[:len(part)].copy_(part,non_blocking=True)
                            g.resident.replay()
                            output.copy_(g.y[:len(part)],non_blocking=True)
                        stream.synchronize()
                        us=(time.perf_counter_ns()-begin)*.001
                        score=result.cpu().numpy()
                        assert np.max(np.abs(gold[:count]-score))<.002
                        w.writerow(['resident',batch,r,frames,count,len(ends),us,float(score.sum(dtype=np.float64))])
                    del seq,d,result
            del graphs,tests,g
            torch.cuda.empty_cache()
    return details

def main(args):
    torch.set_num_threads(1)
    path=args.out
    if args.stage!='cuda':path.mkdir(parents=True,exist_ok=False)
    meta=path/'meta.json'
    files={'actor':args.player.with_suffix('.bin'),'inputs':args.data,'cpu_exe':args.exe}
    model={k:sha(v) for k,v in files.items()}
    print('torch',torch.__version__,'cuda',torch.version.cuda,flush=True)
    if args.stage!='cuda':
        info=dict(actor=model,device='CPU',reps=args.reps,batch=args.batch,torch=str(torch.__version__))
        cpu(args)
        info['cpu']=summary(args,'cpu')
        info['gold']=sha(path/'gold.f32')
        meta.write_text(json.dumps(info,indent=2)+'\n')
    if args.stage!='cpu':
        info=json.loads(meta.read_text())
        assert model==info['actor'] and info['gold']==sha(path/'gold.f32')
        assert args.reps==info['reps'] and args.batch==info['batch']
        info.update(device=torch.cuda.get_device_name(),cuda_version=torch.version.cuda,
                    limit=args.limit,precision='FP32',timed=not args.limit)
        info['check']=cuda(args)
        info['cuda']=summary(args,'cuda')
        meta.write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--exe',type=Path,default=Path('out/study/v31/logits.exe'))
    cli.add_argument('--data',type=Path,default=Path('out/study/scores80/vs16000n3-0/features.dat'))
    cli.add_argument('--player',type=Path,default=Path('out/study/vision1/player-16000.pt'))
    cli.add_argument('--stage',choices=('cpu','cuda','both'),default='both')
    cli.add_argument('--limit',type=int,default=0,help='CUDA smoke test only. Do not compare partial runs.')
    cli.add_argument('--reps',type=int,default=5)
    cli.add_argument('--batch',type=int,nargs='+',default=[1,8,16,64,256,1024,4096])
    cli.add_argument('--skip-resident',action='store_true')
    main(cli.parse_args())
