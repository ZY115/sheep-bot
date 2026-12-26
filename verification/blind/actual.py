"""真机前瞻评估。只保留每次恰好接受一次点击的相邻局面。未揭开的图案不用于生成特征。"""
import json,sys,csv,subprocess
from pathlib import Path
from math import log
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from world import overlap
def cell(r):return r['x'],r['y']
def classes(v):return set([x[-1] for x in v['past'] if x[-1]>=0]+[x['kind'] for x in v['tiles'] if x['kind']>=0])
def examples(root):
    events=list(map(json.loads,(root/'对局.jsonl').open()))
    a={r['step']:r for r in events if r['event']=='plan'}
    acts={r['step']:r for r in events if r['event']=='accepted'}
    for step in sorted(a):
        if step+1 not in a or step+1 not in acts:continue
        cur=a[step];v=cur['situation'];nxt=a[step+1]['situation']
        if v['hidden']!=-1 or v['mixed'] or any(v.get('out',())) or any(v[x] for x in ('shuffles','undos','moves')):continue
        ids=classes(v);k=len(ids)
        if ids!=set(range(k)) or k<7 or k>17 or len(v['tiles'])==0:continue
        face=acts[step+1]['face'];g=cur['grid']
        anchor=(round((face['x']-g['x0'])/g['unit']),round((face['y']-g['y0'])/g['unit']))
        start=[i for i,x in enumerate(v['tiles']) if cell(x)==anchor and x['lit'] and x['kind']==face['kind']]
        if len(start)!=1:continue
        action=start[0]
        labels=[]
        for x in nxt['tiles']:
            c=cell(x);t=x['kind']
            if t<0 or not overlap(c,anchor):continue
            if any(i!=action and cell(y)==c and y['kind']>=0 for i,y in enumerate(v['tiles'])):continue
            if not x['lit']:
                # 新识别的暗牌必须在同一位置第一次亮起时复核。最终未亮的排除。
                exposed=next((z for j,r in sorted(a.items()) if j>step+1 for z in r['situation']['tiles'] if cell(z)==c and z['lit']),None)
                if not exposed or exposed['kind']!=t:continue
            labels.append((min(k,t),int(x['lit'])))
        if not labels:continue
        fields=[step,k,action,len(v['tiles'])]
        for x in v['tiles']:fields.extend([*cell(x),x['z'],x['kind'],x['pile'],int(x['lit'])])
        fields+=[len(v['past'])]
        for q in v['past']:fields.extend(q)
        fields+=[len(v['bar']),*v['bar'],v['last'],v['last_kind'],v['held'],len(v['fog'])]
        for f in v['fog']:fields.extend(f)
        yield fields,labels
def score(name,d,tool):
    batch=list(examples(d))
    data=''.join(' '.join(map(str,a))+'\n' for a,_ in batch)
    out=subprocess.run([str(tool.resolve())],input=data,text=True,capture_output=True,check=True).stdout.splitlines()
    assert len(out)==len(batch)
    rows=[]
    for (a,labels),s in zip(batch,out):
        p=list(map(float,s.split()))
        step,k,action=a[:3]
        assert int(p.pop(0))==step and len(p)==(k+1)*2
        for t,lit in labels:
            row=[name,step,action,lit,t]
            for f in (p[:k+1],p[k+1:]):
                assert abs(sum(f)-1)<1e-5 and min(f)>0
                row.extend([int(t==f.index(max(f))),-log(f[t]),1+sum(z*z for z in f)-2*f[t]])
            rows.append(row)
    for lit in (0,1,2):
        sub=[r[5:] for r in rows if lit==2 or r[3]==lit]
        if sub:print(name,lit,len(sub),*[round(sum(c)/len(sub),5) for c in zip(*sub)],flush=True)
    return rows
if __name__=='__main__':
    with open(sys.argv[2],'w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('record step action bright label previous_hit previous_log previous_brier new_hit new_log new_brier'.split())
        for folder in sys.argv[3:]:
            d=Path(folder);w.writerows(score(d.name,d,Path(sys.argv[1])))

