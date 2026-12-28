"""Fixed-tree diagnostics on historical observations. No simulator or outcome label."""
from collections import Counter
from types import SimpleNamespace
from joint_data import WORK, sha
from agent import Planner
from incomplete import visible_subset
import field
import solver


def describe(s,base,steps,planner,stock):
    item={-101:"移出",-102:"撤回",-103:"洗牌"}
    def action(code):
        if code in item:return item[code]
        return "原选牌" if code==base else "另选牌"
    output=[]
    for resources in [stock,stock|{"复活"}]:
        if base==-102:
            a=solver.Answer([])
            name,pick="撤回",None
        else:
            a=solver.Answer([solver.Option(base,0,0,1)],line=[base])
            name,pick=None,base
        log=Counter()
        result=planner.choose(s,resources,a,name,pick,steps,log)
        if not log["roots"]:
            output.append("回退")
        elif result is None:
            output.append(action(base))
        else:
            output.append(result[0] or action(result[1]))
    return output


def run():
    assert sha(WORK/'search.dll')=='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
    planner=Planner(SimpleNamespace(version='search',mode='broad',budget=240))
    for game,log in field.load().items():
        for i,e in enumerate(log):
            if e['event']!='rescue' or e['action']!='applied' or e['item']!='撤回':
                continue
            # Use the actual public decisions immediately around the event.
            before=next(v for v in reversed(log[:i]) if v['event']=='plan')
            after=next(v for v in log[i+1:] if v['event']=='plan')
            evidence=next(v for v in reversed(log[:i]) if v['event']=='rescue' and v['action']=='evaluate')
            assert set(evidence['available'])=={'撤回','洗牌'}
            for p,tag,stock in [(before,'before',{'撤回','洗牌'}),(after,'after',{'洗牌'})]:
                raw=p['situation']
                s=solver.Situation(**{**raw,'tiles':[solver.Tile(**t) for t in raw['tiles']]})
                assert p['step']==e['step'] and len(s.bar)==(6 if tag=='before' else 5)
                base=-102 if tag=='before' else p['answer']['line'][0]
                q=visible_subset(s)
                result=describe(s,base,p['step'],planner,stock)
                extra=describe(q,base,p['step'],planner,stock) if q is not None and q is not s else None
                print(game,tag,'unknown',sum(t.kind<0 for t in s.tiles),'frozen',result,'subset',extra)


if __name__=='__main__':
    run()
