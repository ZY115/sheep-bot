"""把仅用于拟合的权重转成求解器直接读取的 C++ 常量。"""
from pathlib import Path
import numpy as np
import sys

def val(t):
    return format(float(t), ".9e")+"f"

def export(npz, include):
    with np.load(npz) as data, open(include,"w",encoding="utf-8") as f:
        print("// 由 export_net.py 导出。每个图案复用同一组参数。",file=f)
        for i,(name,shape) in enumerate(zip(("layer1","bias1","layer2","bias2","readout"),((32,48),(32,),(16,32),(16,),(1,16)))):
            arr=data[f"arr_{i}"]
            assert arr.shape==shape and np.isfinite(arr).all()
            arr=arr.T.squeeze()
            dims="".join(f"[{n}]" for n in arr.shape)
            print(f"alignas(64) inline constexpr float {name}{dims} = {{",file=f)
            for row in arr.reshape((-1,arr.shape[-1])):
                line=",".join(map(val,row))
                print(("  {"+line+"}," if arr.ndim==2 else "  "+line),file=f)
            print("};",file=f)
if __name__=="__main__":
    export(*sys.argv[1:])

