"""Bounded local NVIDIA device measurements during the named experiment."""
import csv,sys,subprocess
from time import time,monotonic,sleep
from pathlib import Path

def trace(label,seconds):
    assert label.isalnum() and 1<=seconds<=7200
    root=Path(__file__).resolve().parents[2]/'out/foresight'
    start=monotonic()
    rows=[]
    names=['utilization.gpu','memory.used','power.draw','temperature.gpu']
    cmd=['nvidia-smi','--query-gpu='+','.join(names),'--format=csv,noheader,nounits']
    with (root/(label+'.csv')).open('x',newline='')as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['unix_utc',*names])
        while monotonic()-start<seconds:
            a=subprocess.check_output(cmd,text=True).splitlines()[0]
            row=[float(x) for x in a.split(',')]
            rows.append(row)
            w.writerow([int(time()),*row])
            f.flush()
            if len(rows)%20==0:print(len(rows),row,flush=True)
            remaining=seconds-monotonic()+start
            if remaining>0:sleep(min(1.,remaining))
    print(label,len(rows),[(k,round(sum(t)/len(t),2),max(t)) for k,t in zip(names,zip(*rows))])

if __name__=='__main__':trace(sys.argv[1],int(sys.argv[2]))
