"""完整底牌的独立求证，预算耗尽保留为未知。"""
import sys,csv,subprocess,time
from pathlib import Path
from collections import Counter
def get(path):
    return {int(r["case"]):r for r in csv.DictReader(open(path))}
def solve(tag,rows,passes,cap,threads,folder=None,start=0):
    p=Path(folder or tag)
    out=Path("proof."+tag+".csv")
    res=get(out) if out.exists() else {}
    for ix in range(start,start+passes):
        todo=[i for i in rows if i not in res or res[i]['status']=='unknown']
        if not todo:break
        ids=Path(f"prove.{tag}.ids")
        ids.write_text(''.join(f'{k}\n' for k in todo))
        work=Path(f"part.{tag}.csv")
        subprocess.run(['./oracle',str(p),str(ids),str(work),str(cap if ix else max(cap,2000)),str(threads),str(ix)],check=True)
        for i,r in get(work).items():
            if i not in res or r['status']!='unknown' or int(r['best'])>int(res[i]['best']):
                res[i]=dict(r,attempt=ix)
        with out.open('w') as f:
            w=csv.DictWriter(f,fieldnames=['case','n','status','states','best','path','attempt'])
            w.writeheader(); w.writerows(res[i] for i in sorted(res))
        print(tag,ix,len(todo),Counter(r['status'] for r in res.values()),flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    solve(tag,sorted(get(tag+'/manifest.csv')),*(map(int,sys.argv[2:])))

