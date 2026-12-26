"""每种图案共享权重。只用看得见的特征，未见图案合并成一类计分。"""
import torch, numpy as np,sys,time,os
from torch import nn
torch.manual_seed(981721)
torch.set_num_threads(3)
np.random.seed(981721)
def load(tag):
    q=np.memmap(tag+".all",mode="c",dtype="f4").reshape(-1,872)
    return torch.from_numpy(q)
def unpack(batch):
    data=batch[:,8:].reshape(-1,18,48)
    target=batch[:,4].long()
    seen=batch[:,3:4]
    idx=torch.arange(18)[None,:]
    bits=(idx==seen)*(batch[:,2:3]-seen).log()
    return data,target,bits.masked_fill(idx>seen,-1.e6)
def metrics(z,t):
    f=z.softmax(1)
    return torch.nn.functional.cross_entropy(z,t),float((f.argmax(1)==t).float().mean()),float((1.+(f*f).sum(1)-2*f[torch.arange(len(t)),t]).mean())
def fit():
    z=load('learn')
    dev=load('verify')
    print(len(z),len(dev))
    net=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1,bias=False))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,24,eta_min=.0006)
    best=100.
    start=time.perf_counter()
    def calc(batch):
        data,t,b=unpack(batch)
        return net(data).squeeze(2)+b,t
    for epoch in range(24):
        net.train()
        total=0.
        for idx in torch.randperm(len(z)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            f,t=calc(z[idx]);loss=torch.nn.functional.cross_entropy(f,t)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(t)
        schedule.step()
        net.eval()
        with torch.no_grad():
            val,correct,br=metrics(*calc(dev))
            if float(val)<best:
                best=float(val)
                np.savez('predict.npz',*(param.detach().numpy() for param in net.parameters()))
            print(f'{epoch+1:2} {time.perf_counter()-start:.1f}s train {total/len(z):.6f} test {float(val):.6f} acc {correct:.4f} brier {br:.6f}')
if __name__=="__main__":fit()
