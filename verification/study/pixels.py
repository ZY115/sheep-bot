"""Offline pixel/recognition challenge on the historical development puzzle.

The rendering environment alone knows the deck. Player sees the standard
simulated phone and the existing image recognizer. No account or device.
"""
import argparse
import hashlib
from device import (cv2, fakegame, Player, Stop, Timeline, Session, parameters, solver, sha,
                    windows_fonts, os, json, Path, replace)
from visibility import repair


def settings(policy,archived):
    cfg=parameters(policy)
    if policy.startswith('safe') and (archived or any(not Path(v).is_file()
                                                    for v in cfg.values() if v.endswith('.bin'))):
        root=Path(__file__).resolve().parent/'results'
        source=root/'102-bursts'
        stored=json.loads((source/'pixel.json').read_text(encoding='utf8'))['arm'][policy]
        catalog=json.loads((source/'coefficients.json').read_text(encoding='utf8'))
        if stored['cfg']!=cfg:
            raise ValueError('Archived parameters have changed')
        for key,value in cfg.items():
            if not value.endswith('.bin'):continue
            desc=catalog[value]
            ref=(root/desc['file']).resolve()
            if (not ref.is_relative_to(root) or ref.suffix!='.bin' or
                sha(ref)!=desc['sha256'] or sha(ref)!=stored['weights'][key]):
                raise ValueError('Invalid archived weight')
            cfg[key]=str(ref)
        return cfg
    if policy not in ('savepay50v1','align3t2'):
        if archived:raise ValueError('This demo has no packaged weights for '+policy)
        return cfg
    if archived or any(not Path(v).is_file() for v in cfg.values() if v.endswith('.bin')):
        from blind_demo import weights
        resolved=weights()
        if policy=='align3t2':resolved.update(STUDY_ORIENTATION='3',STUDY_LENS='2')
        if set(resolved)!=set(cfg) or any(resolved[k]!=v for k,v in cfg.items()
                                      if not v.endswith('.bin')):
            raise ValueError('Archived parameters have changed')
        return resolved
    return cfg


class LayerPlayer(Player):
    corrections=0
    def ask(self,sit,seconds,review=None):
        fixed=repair(sit,**self.layer_options)
        self.corrections+=fixed is not sit
        return super().ask(fixed,seconds,review)


class Screen(Timeline):
    def _enter_bar(self,i):
        super()._enter_bar(i)
        self.accepted.append(i)


def check(deck,taps):
    remaining=set(range(len(deck)))
    tray=[]
    for i in taps:
        x,y,z,k=deck[i]
        assert i in remaining and not any(deck[j][2]>z and abs(deck[j][0]-x)<8
                     and abs(deck[j][1]-y)<8 for j in remaining)
        remaining.remove(i)
        if tray.count(k)==2:tray=[s for s in tray if s!=k]
        else:tray.append(k)
        assert len(tray)<=6
    return len(remaining),len(tray)


def run(a,policy):
    source=Path(__file__).resolve().parents[1]/'blind'/'round234.json'
    records=json.loads(source.read_text())['cards']
    cards=[(x,y,-z,k) for _,x,y,k,z in records]
    assert len(cards)==234 and all(t<len(fakegame.ICONS) for x,y,z,t in cards)
    look=replace(fakegame.REAL,width=780,height=1712,unit=11.226,left=a.left,
                 top=355.7,bar_top=1387.,bar_gap=8.035)
    assert all(0<=look.left+look.unit*x<=look.width-look.unit*8 and
               0<=look.top+look.unit*y<=look.bar_top-look.unit*9 for x,y,z,t in cards)
    sim=Screen(cards,look,seed=a.seed,lag=.30,fly=.42,vanish=.46,deaf=0.)
    sim.accepted=[]
    sim.drop_clicks=a.drop
    controller=LayerPlayer if a.area is not None else Player
    agent=controller(sim,seconds=0,rollouts=240,threads=1,say=(print if a.verbose else lambda *x:None),
                 moves=0,undos=0,shuffles=0)
    agent.layer_options=dict(area=a.area,weighted=a.weighted,only_missing=a.only_missing,
                             all_unknown=not a.recognized)
    agent.review_mode='off'
    cfg=settings(policy,a.archived)
    note=''
    with Session(a.exe,solver.NET,cfg) as session:
        solver.warm(session)
        session.search=0;session.records.clear()
        agent.session=session
        try:result=agent.play(len(cards)+1)
        except Stop as err:result=type(err).__name__;note=str(err)[:140]
    sim.sleep(2.)
    remain,bar=check(cards,sim.accepted)
    assert remain==sim.left()
    assert not sim.sent and not agent.used and not agent.revived
    if result=='won':
        assert not remain and not bar and sim.status=='won'
    path=[records[i][0] for i in sim.accepted]
    row=dict(policy=policy,seed=a.seed,left=a.left,drop=a.drop,device=sim.status,result=result,
             steps=agent.steps,accepted=len(path),remaining=remain,bar=bar,
             corrections=getattr(agent,'corrections',0),layer_options=agent.layer_options,
             synchronized=agent.steps==len(path),clicks=sim.clicks,misses=sim.wasted,
             frames=sim.frames,requests=len(session.records),searches=session.search,
             path=hashlib.sha256(json.dumps(path).encode()).hexdigest(),
             stopped=note,source=sha(source),exe=sha(a.exe),
             weights={k:sha(v) for k,v in cfg.items() if v.endswith('.bin')})
    if a.trace:
        # Local diagnostics only. No images are captured or written here.
        with (a.out/(policy+'.local')).open('x',encoding='utf8') as f:
            json.dump(dict(actions=path,frames=session.records),f)
    with (a.out/(policy+'.json')).open('x',encoding='utf8') as f:
        json.dump(row,f,indent=2,ensure_ascii=False)
    print({k:v for k,v in row.items() if k not in ('source','exe','weights')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('policies',nargs='+')
    p.add_argument('--archived',action='store_true',help='Resolve demo weights from the tracked archive')
    p.add_argument('--trace',action='store_true')
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--drop',type=float,default=0.)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--left',type=float,default=30.8)
    p.add_argument('--area',type=int)
    p.add_argument('--weighted',action='store_true')
    p.add_argument('--only-missing',action='store_true')
    p.add_argument('--recognized',action='store_true')
    a=p.parse_args()
    if not 0<=a.drop<1:p.error('invalid drop rate')
    a.out.mkdir(exist_ok=False)
    if os.name=='nt':windows_fonts()
    cv2.setNumThreads(1)
    for name in a.policies:run(a,name)
