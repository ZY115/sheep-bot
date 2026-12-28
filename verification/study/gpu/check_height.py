"""Match CPU height corrections and student action scores to CUDA."""
import argparse
from pathlib import Path
import numpy as np
import torch
from height import Estimator
from transfer import Cases,configure

@torch.no_grad()
def check(args):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    data=Cases(args.data,args.states)
    net=Estimator().cuda()
    net.load_state_dict(torch.load(args.height,weights_only=True,map_location='cuda'))
    student=configure(args.student,True)
    predicted=[]
    for x,_,mask in data.batches(384):
        scores,_=student(x,mask)
        corrected=x[:,:,:128].clone()
        corrected[:,:,net.index]=net(x,mask,True)
        predicted.append(torch.cat((corrected,scores.unsqueeze(2)),2)[mask].cpu().numpy())
    result=np.concatenate(predicted)
    cpu=np.fromfile(args.cpu,dtype='<f4').reshape(-1,129)
    assert cpu.shape==result.shape
    error=np.abs(cpu-result)
    print(len(result),'observations, max height field difference',error[:,:128].max(),
          'max score difference',error[:,128].max())
    assert error[:,:128].max()<.0001 and error[:,128].max()<.002

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','cpu','height','student'):p.add_argument(key,type=Path)
    p.add_argument('--states',type=int,default=4096)
    check(p.parse_args())
