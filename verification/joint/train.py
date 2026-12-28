"""Fit a public state value on synthetic continuations. Never read the test set."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]/'out/joint'
SAMPLES=WORK/'samples'
DEVICE='cuda'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(folder):
    meta=json.loads((SAMPLES/'meta.json').read_text())
    digest=hashlib.sha256()
    batches=[]
    for name,ids in [('fit',range(2880)),('validation',range(2880,3200))]:
        raw=folder/(name+'.raw')
        with raw.open('xb') as f:
            for i in ids:
                data=(SAMPLES/(str(i)+'.bin')).read_bytes()
                digest.update(hashlib.sha256(data).digest())
                f.write(data)
        dst=folder/(name+'.f32')
        subprocess.run([WORK/'features.exe',raw,dst],check=True)
        x=torch.from_numpy(np.fromfile(dst,np.float32).reshape(-1,132)).to(DEVICE)
        wins,more,left=x[:,128:131].T
        target=torch.stack([wins,*[torch.maximum(wins,(more>=n).float()) for n in (3,9,18)],
                            torch.exp(-left/13)],1)
        batches.append((x[:,:128],target,x[:,131]))
    assert digest.hexdigest()==meta['digest'] and sum(len(x) for x,_,_ in batches)==meta['samples']
    return meta,batches


def main():
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    folder=WORK/'critic'
    folder.mkdir()
    meta,((train,target,mask),(test,truth,extra))=encode(folder)
    seed=882301
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    mean=train.mean(0);scale=train.std(0).clamp(min=.5)
    train=(train-mean)/scale;test=(test-mean)/scale
    net=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,5)).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
    log=[]
    best=float('inf')
    # Less weight on near-identical opening states with all items available.
    weight=.45+.55*((mask.long()&7)!=7).float()
    for epoch in range(42):
        if epoch in (24,34):
            opt.param_groups[0]['lr']*=.35
        for i in torch.randperm(len(train),device=DEVICE).split(4096):
            opt.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(net(train[i]),target[i],reduction='none')
            (loss.mean(1)*weight[i]).mean().backward()
            opt.step()
        with torch.no_grad():
            p=net(test).sigmoid()
            errors=(p-truth).square()
            post=(extra.long()&7)!=7
            stat=dict(epoch=epoch+1,brier=float(errors[:,0].mean()),after=float(errors[post,0].mean()),
                      objective=float(errors.mean()+errors[post].mean()))
            log.append(stat)
            if epoch%6==0:print(stat,flush=True)
            if stat['objective']<best:
                best=stat['objective'];chosen=stat
                with (folder/'value.bin').open('wb') as file:
                    for v in (mean,scale):
                        v.cpu().numpy().tofile(file)
                    for layer in [net[0],net[2],net[4]]:
                        layer.weight.T.contiguous().cpu().numpy().tofile(file)
                        layer.bias.cpu().numpy().tofile(file)
    record=dict(episodes=meta,seed=seed,fit=len(train),validation=len(test),best=chosen,
                constant_brier=float(truth[:,0].var(unbiased=False)),epochs=log,torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,weights=sha(folder/'value.bin'),
                tools={p.name:sha(p) for p in (Path(__file__),HERE/'features.cpp',HERE/'frontier.hpp',WORK/'features.exe')})
    (folder/'fit.json').write_text(json.dumps(record,indent=2)+'\n',newline='\n')
    print('chosen',chosen,record['weights'])


if __name__=='__main__':
    main()
