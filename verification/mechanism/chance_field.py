"""Fixed retrospective readout. No candidate is trained or chosen on these scores."""
from types import SimpleNamespace
import json
import sys
from evidence import HERE,WORK,digest,read_recent,before_change,save
from risk import position,Chance


def audit(model,e):
    s=SimpleNamespace(**e['situation'])
    s.tiles=[SimpleNamespace(**t) for t in s.tiles]
    ready=position(s)
    if ready is None:return dict(status='outside')
    ranking={(u[0] if isinstance(u,list) else u['tile']):j+1 for j,u in enumerate(e['answer']['options'])}
    result=dict(piles=sorted(ranking[i] for i,t in enumerate(s.tiles) if t.lit and t.pile>0),
                options=len(ranking),hand=len(s.bar),fog=len(s.fog))
    for prior in ('uniform','quota15','quota18','avoid','repeat'):
        status,p,n=model.rates(ready,prior)
        result['status']=status
        if status!='blind':continue
        assert set(p)==set(ranking)
        order={ranking[k]:round(v,9) for k,v in p.items()}
        result[prior]=dict(values=order,top=[k for k,v in order.items() if v==max(order.values())],
                           difference=max(order.values())-order[1],nodes=n)
    return result


def main():
    assert sys.platform=='win32' and __debug__
    model=Chance()
    checks=json.loads((WORK/'chance_check.json').read_bytes())
    assert checks['build']==model.build and checks['inputs']['risk.py']==digest(HERE/'risk.py')
    results=dict(source=digest(HERE/'chance_field.py'),checks=digest(WORK/'chance_check.json'),games={})
    games=read_recent()
    for i,step in [(2,147),(3,91),(4,104)]:
        event=next(e for e in before_change(games[i]) if e['step']==step)
        report=audit(model,event)
        print(i,step,report['status'],report.get('piles'))
        for k,v in report.items():
            if not isinstance(v,dict):continue
            print(k,v['top'],round(v['values'][1],5),round(max(v['values'].values()),5))
        results['games'][i]=dict(step=step,report=report)
    save('chance_field',results)


if __name__=='__main__':
    main()
