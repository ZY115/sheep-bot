"""Compare a fixed series of arithmetic means within single training runs.

Do not combine independent initializations. Buffers that decide the
model's input convention or the strength of protection remain fixed.
"""
from pathlib import Path
import json
import hashlib
import torch
from export import export


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mean(dst,name,model,begin,end):
    files={i:dst.parent/model/f'player-{i}.pt' for i in range(begin,end+1,500)}
    assert files and max(files)==end
    state=[torch.load(f,weights_only=True,map_location='cpu') for f in files.values()]
    assert all(s.keys()==state[0].keys() for s in state)
    out={}
    for key,value in state[0].items():
        weights=[s[key] for s in state]
        if key in ('prior','shield','supply'):
            assert all(torch.equal(value,u) for u in weights)
            out[key]=value.clone()
        else:
            assert value.is_floating_point() and all(torch.isfinite(x).all() for x in weights)
            out[key]=torch.stack(weights).double().mean(0).to(value.dtype)
        assert torch.isfinite(out[key]).all()
    path=dst/f'player-{name}.pt'
    torch.save(out,path)
    save=path.with_suffix('.bin')
    export(path,save)
    source={str(i):digest(f) for i,f in files.items()}
    end=files[end].with_suffix('.bin')
    if len(files)==1:assert save.read_bytes()==end.read_bytes()
    return dict(source=model,steps=source,output=digest(save),shape=list(out['first.weight'].shape))


def run():
    torch.set_num_threads(1)
    dst=Path('out/study/means1')
    dst.mkdir(exist_ok=False)
    settings=[
       ('room2',6500,6500),('room2',5500,7500),('room2',4500,8500),
       ('room2',6500,9500),('room2',9500,13500),('room2',11500,13500),
       ('room2',5500,13500),('room2',8000,11500),('room2',4500,13500),
       ('vision1',14000,16000),('vision1',12000,16000),('vision1',8000,16000),
       ('room5',3500,6000),('room4',4000,8500),('scatter1',500,4000)]
    config={i:mean(dst,i,*s) for i,s in enumerate(settings)}
    (dst/'args.json').write_text(json.dumps(config,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    run()
