from cadence import Cadence,unsupported
import torch, random
torch.set_num_threads(2)
rng=random.Random(1556028)
# histories with legal transitions and interrupted/restarted episodes
B=129
T=173
x=torch.zeros(T,B,5,224)
mask=torch.ones(T,B,5,dtype=torch.bool)
terminal=torch.zeros(T,B)
action=torch.zeros(T,B,dtype=torch.long)
expected=torch.zeros(T,B)
miss=torch.zeros(T,B)
for j in range(B):
    now=0.
    queue=[]
    slots=[0]*8
    for i in range(T):
        if sum(slots)==6 and max(slots)<2:raise RuntimeError('unreleased board')
        t=rng.choice([k for k,c in enumerate(slots) if sum(slots)<6 or c==2])
        k=action[i,j]=rng.randrange(5)
        clear=slots[t]==2
        open=rng.randrange(2)
        x[i,j,:,3]=sum(slots)/3
        x[i,j,k,18]=clear
        x[i,j,k,68]=open
        if rng.randrange(2):
            x[i,j,(k+2)%5,193]=1
            if rng.randrange(2):x[i,j,k,215]=1
            else:miss[i,j]=sum(slots)>=4
        before=now
        queue=[u for u in queue if u>now]
        while sum(slots)+3*len(queue)>=6+clear:now=queue.pop(0)
        slots[t]=(slots[t]+1)%3
        if clear:queue.append(now+1.18)
        now+=.41 if open else .17
        expected[i,j]=now-before
        if rng.randrange(80)==0 or (sum(slots)==6 and max(slots)<2):
            terminal[i,j]=-1
            queue=[];slots=[0]*8
a=Cadence(B,'cpu')
got=torch.cat([a.price(x[l:l+32].bfloat16(),action[l:l+32],terminal[l:l+32]) for l in range(0,T,32)])
print('steps',B*T,'max price error',float((got-expected).abs().max()))
assert torch.allclose(got,expected,atol=1.e-6)
assert torch.equal(unsupported(x.bfloat16(),mask,action),miss)
