"""Average saved parameters within one training run, strictly off-device."""
from pathlib import Path
import argparse
import json
import hashlib
import torch
from export import export

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def run(args):
    torch.set_num_threads(1)
    report=[]
    args.out.mkdir(exist_ok=False,parents=True)
    for i,source in enumerate(args.spans,1):
        start,end,step=map(int,source.split('-'))
        assert start>=0 and start<end and step>0 and (end-start)%step==0
        paths=[args.folder/f'player-{j}.pt' for j in range(start,end+1,step)]
        members=[torch.load(p,weights_only=True,map_location='cpu') for p in paths]
        keys=list(members[0].keys())
        assert all(list(m.keys())==keys and torch.equal(m['prior'],members[0]['prior']) for m in members)
        blend={k:torch.stack([m[k].double() for m in members]).mean(0).to(members[0][k]) for k in keys}
        dest=args.out/f'player-{i}.pt'
        torch.save(blend,dest)
        export(dest,dest.with_suffix('.bin'))
        report.append(dict(output=i,sha=digest(dest.with_suffix('.bin')),source=source,
                           members={p.as_posix():digest(p) for p in paths}))
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('spans',nargs='+')
    run(p.parse_args())
