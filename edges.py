"""可选的本地筛选内核，缺失或版本不合时退回 OpenCV。构建用 python edges.py。"""
import ctypes
from pathlib import Path
import os
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parent/"solver"
SOURCE=ROOT/"edges.cpp"
LIB=ROOT/"build"/"edges.dylib"


def build():
    LIB.parent.mkdir(parents=True,exist_ok=True)
    tmp=LIB.with_suffix(f".{os.getpid()}.dylib")
    subprocess.run(["clang++","-dynamiclib","-std=c++17","-O3","-march=native","-Wall","-Wextra",
                    "-Werror","-o",str(tmp),str(SOURCE)],check=True)
    tmp.replace(LIB)


def load():
    try:
        if LIB.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
            return None
        fn=ctypes.CDLL(str(LIB)).sheep_edges_v1
        arr=np.ctypeslib.ndpointer(dtype=np.int32,ndim=2,flags=("C_CONTIGUOUS","ALIGNED"))
        fn.argtypes=[arr]+[ctypes.c_int]*10+[arr,ctypes.c_int]
        fn.restype=ctypes.c_int
        return fn
    except (OSError,AttributeError):
        return None


def candidates(total,w,h,top,end,a,b,c,d):
    if _filter is None or total.dtype!=np.int32 or not total.flags.c_contiguous or not total.flags.aligned:
        return None
    rows,cols=total.shape
    if max(rows,cols)>32768 or min(w,h)<8 or max(w,h)>32768 or not 4<=top<end<=rows:
        return None
    out=np.empty((4096,2),np.int32)
    n=_filter(total,rows,cols,w,h,top,end,a,b,c,d,out,len(out))
    return None if n<0 else out[:n].T


_filter=load()

if __name__=="__main__":
    build()

