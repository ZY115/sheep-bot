"""Verify all logits and all five promotion rules without outcome data."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from switches import Contrast,utility,signature


@torch.no_grad()
def verify(model,features,result):
    torch.set_num_threads(2)
    x=np.memmap(features,dtype='<f2',mode='c').reshape(-1,5,320)
    reference=torch.from_numpy(np.fromfile(result,dtype='<f4').reshape(-1,4,26))
    n=len(reference)
    assert 0<n<=len(x)
    net=Contrast()
    net.load_state_dict(torch.load(model,weights_only=True,map_location='cpu'))
    net.eval()
    data=torch.from_numpy(x[:n]).float()
    pred=torch.cat([net(a) for a in data.split(384)])
    change=torch.stack(list(utility(pred).values()),dim=2)
    assert torch.isfinite(pred).all() and torch.isfinite(reference).all()
    logit=(pred-reference[:,:,:21]).abs().max().item()
    native=reference[:,:,21:]
    score=(change-native).abs().max().item()
    valid=(data[:,1:,229]>0)|(data[:,1:,230]!=0)
    def select(a):
        return torch.nn.functional.pad(a.masked_fill(~valid[:,:,None],-10)[:,:3],(0,0,1,0)).argmax(1)
    selected=select(change)!=select(native)
    out=dict(samples=n,comparisons=int(valid.sum()),logit=logit,score=score,
             decisions_different=int(selected.sum()),weights=signature(model.with_suffix('.bin')))
    print(json.dumps(out),flush=True)
    assert score<5.e-4 and logit<.005
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for field in ('model','features','result'):cli.add_argument(field,type=Path)
    a=cli.parse_args()
    verify(a.model,a.features,a.result)
