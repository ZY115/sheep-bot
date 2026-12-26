"""三个期限的无道具风险模型。训练完全独立于对照牌和设备。"""
from pathlib import Path
import sys
import numpy as np

data = np.memmap(sys.argv[1], dtype=np.float32, mode="r").reshape(-1,40)
rows = 32768

def batches(validate):
    for i in range(0,len(data),rows):
        a = data[i:i+rows]
        b = a[a[:,36]==int(validate)]
        yield b[:,:36].astype(float),b[:,37:].astype(float)

def fit(k):
    # 小的 L2 正则，避免高相关的特征之间随意相抵。常数项不受约束。
    reg=np.full(36,20.);reg[0]=0.
    beta=np.zeros(36)
    for epoch in range(16):
        H=np.diag(reg)
        grad=-reg*beta
        for x,y in batches(False):
            p=1/(1+np.exp(-np.clip(x@beta,-30,30)))
            grad+=x.T@(y[:,k]-p)
            H+=x.T@((p*(1-p))[:,None]*x)
        update=np.linalg.solve(H,grad)
        beta+=update
        if np.max(np.abs(update))<.0001:break
    n=0; pos=0; loss=0.; brier=0.
    for x,y in batches(True):
        logit=x@beta
        p=1/(1+np.exp(-np.clip(logit,-30,30)))
        n+=len(x);pos+=y[:,k].sum()
        loss+=(np.logaddexp(logit,0)-y[:,k]*logit).sum()
        brier+=((p-y[:,k])**2).sum()
    base=pos/n
    naive=-(base*np.log(base)+(1-base)*np.log(1-base))
    print(k,n,round(base,5),round(naive,5),round(loss/n,5),round(brier/n,5),flush=True)
    return beta
print("head test_rows rate constant_NLL model_NLL brier",flush=True)
theta=np.array([fit(k) for k in range(3)])
with Path(sys.argv[2]).open("w") as file:
    file.write("// 由离线训练生成。36 步、72 步、整局三个目标。\n")
    file.write("static constexpr float weights[3][D] = {\n")
    for row in theta:
        file.write("  {")
        file.write(",".join(f"{v:.8e}f" for v in row))
        file.write("},\n")
    file.write("};\n")

