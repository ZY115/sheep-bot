"""One-way check on predeclared historical observations after the policy freeze.

Read the existing local Git objects in place. No events, screenshots, tray
contents or positional histories are written out. Compare individual first
actions only. A different next action invalidates later recorded observations.
"""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import argparse
from types import SimpleNamespace
import json
from foundation import HERE,WORK,paired,solver,sha
from field_routes import field,state
from control import M,U,S,R,STOP,Action
import control,match,shield


def cases(games):
    for game,step,alt in ((2,147,0),(3,8,2),(4,117,3)):
        log=games[game]
        if game==3:
            i=next(i for i,e in enumerate(log) if e['event']=='rescue' and e['action']=='applied' and e['item']==M)
            log=log[i+1:]
        plan=next(e for e in log if e['event']=='plan' and e['step']==step)
        obs=state(plan)
        assert obs.tiles[alt].lit and (game==3 or obs.tiles[alt].pile>0)
        used=[] if game==2 else [M]
        yield game,'opening',plan,used,Action(None,plan['answer']['line'][0]),Action(None,alt)
    for game,log in games.items():
        for i,e in enumerate(log):
            if e['event']!='rescue' or e['action']!='applied' or e['item']!=U:continue
            before=next(v for v in reversed(log[:i]) if v['event']=='plan')
            after=next(v for v in log[i+1:] if v['event']=='plan')
            evidence=next(v for v in reversed(log[:i]) if v['event']=='rescue' and v['action']=='evaluate')
            assert set(evidence['available'])=={U,S}
            assert len(state(before).bar)==6 and len(state(after).bar)==5
            yield game,'before undo',before,[M],Action(U),None
            yield game,'after undo',after,[M,U],Action(None,after['answer']['line'][0]),None


def describe(s,result):
    if result.item:return result.item
    i=result.pick
    if i<0:return '暂存牌'
    t=s.tiles[i]
    assert t.lit and t.kind>=0
    if s.bar.count(t.kind)==2:return '立即消除'
    if t.pile>0:return '翻堆'
    return '普通选牌'


def run(cfg):
    match.initialize(cfg)
    with redirect_stdout(StringIO()) as stream:
        games=field.load()
    assert 'segments 17 ' in stream.getvalue()
    assert set(games)=={1,2,3,4}
    output=[]
    for game,point,p,used,recorded,alt in cases(games):
        s=state(p)
        stock={M,U,S}-set(used)
        if cfg.revival:stock.add(R)
        log=Counter()
        with paired.Process() as child:
            solver.warm(child)
            if shield.terminal(s,stock):
                base=selected=Action(STOP)
            else:
                a,base=control.proposal(s,stock,used,p['step'],child,cfg.mixed,cfg.shelf,cfg.undo_flow)
                anchor=control.advance_m(s,stock,a,base,cfg.anchor) if cfg.anchor else base
                selected=match.policy.choose(cfg,s,stock,used,p['step'],a,anchor,log)
                selected=control.timing(cfg,s,stock,a,selected,log)
                if match.probes:
                    selected=match.probes.choose(cfg,s,stock,a,selected,log)
                if getattr(cfg,'deeper',''):
                    selected=match.longer.choose(cfg,s,stock,a,base,selected,log)
                selected,_=shield.amend(s,stock,a,selected,cfg.shield)
        output.append(dict(game=game,point=point,revival=bool(cfg.revival),recorded=describe(s,recorded),
                  proposed=describe(s,base),selected=describe(s,selected),same=selected==recorded,
                  alternative=selected==alt if alt else None,unknown_dim=sum(t.kind<0 and not t.lit for t in s.tiles),
                  scored=bool(log['roots']),delayed=bool(log['later'])))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest')
    args=parser.parse_args()
    path=HERE/args.manifest
    plan=json.loads(path.read_text(encoding='utf-8'))
    print('frozen',sha(path))
    for grant in ['normal','revival']:
        print(json.dumps(run(SimpleNamespace(**plan[grant])),ensure_ascii=False,indent=2))
