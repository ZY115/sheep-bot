"""Reproduce study arms from the repository root, with no implicit caching.
The confirmation cohort has a separate one-shot manifest. This runner cannot
select it. These exploratory comparisons may run alongside training jobs.
"""
import argparse
import json
from run import BASE, indexed, pair, run, summary, sha

P1='out/study/ppo1/player-4000.bin'
P2='out/study/ppo2/player-2500.bin'
P3='out/study/ppo2/player-12000.bin'
P4='out/study/ppo3/player-2800.bin'
S1='out/study/surface1/player-9000.bin'
C1='out/study/context1/player-500.bin'
V1='out/study/compact1/value-448.bin'
D1='out/study/density1/face-10.bin'
S2='out/study/distill2/player-3200.bin'
R0='out/study/free1/player-0.bin'
R1='out/study/free1/player-1000.bin'
F0='out/study/fork1/player-500.bin'

def model(actor=P1,mix=65,temp=235,count=4,mode=2,**kw):
    return dict(AGENT=actor,MODE=mode,WEIGHT=mix,TEMP=temp,LIMIT=count,**kw)

def paired(actor=R1,value=V1,worlds=12,plies=5,temp=190,maps=6,fan=3,**kw):
    return model(actor,100,temp,5,1,FREE=1,PLAN=worlds,PLIES=plies,MAPS=maps,FAN=fan,
                 VALUE=value,LEAF=0,GUARD=0,**kw)

ARMS={
 'stock':{},
 'guide1':model(),
 'precise':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0),
 'chance':dict(WORLDS=48,PRESSURE=14,SLOT=3),
 'belief':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,WORLDS=48,PRESSURE=14,SLOT=3),
 'belief2':model(P2,65,340,4,WORLDS=64,PRESSURE=28,SLOT=3,FOLD=80,GAP=20),
 'obs':dict(OBS=2),
 'split1':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,OBS=1,OBS_DEPTH=6),
 'split2':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,OBS=2),
 'split3':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,OBS=3,OBS_DEPTH=2,OBS_WARM=10),
 'half':dict(HALVE=80,REG=18),
 'half2':model(P1,28,150,2,3,SURVIVAL=0,HALVE=80,REG=12),
 'half3':model(P2,46,290,4,SURVIVAL=22,OBS=1,HALVE=45,REG=7,SUCCESS=45),
 'fresh':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,MOST=1),
 'p3':model(P3,28,150,2,3,QUOTA=4,SURVIVAL=0),
 'p4':model(P4,28,150,2,3,QUOTA=4,SURVIVAL=0),
 'c1':model(C1,28,150,2,3,QUOTA=4,SURVIVAL=0),
 's1':model(S1,28,150,2,3,QUOTA=4,SURVIVAL=0,SURFACE=1),
 's2':model(S2,28,150,2,3,QUOTA=4,SURVIVAL=0,SURFACE=1),
 's3':model(S2,66,245,1,2,SURFACE=1,VALUE=V1,LEAF=3,HEAD=3,ODDS=75,PROBE=0),
 'face':dict(FACE=D1,DEGREE=2),
 'face1':dict(FACE=D1,RATE=90,SOFT=91),
 'face2':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,FACE=D1,DEGREE=2),
 'face3':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,FACE=D1,DEGREE=2,VALUE=V1,LEAF=0,SAMPLES=12,SCALE=34),
 'face4':model(P3,48,240,3,2,VALUE=V1,LEAF=3,HEAD=3,ODDS=75,PROBE=0,FACE=D1,RATE=80,DEGREE=2),
 'face5':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,FACE=D1,RATE=98,DEGREE=2,SOFT=80),
 'wait1':dict(DELAY=1),
 'wait2':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,DELAY=1),
 'wait3':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,DELAY=3),
 'wait4':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,DELAY=4),
 'bank':dict(BANK=1),
 'bankall':dict(BANK=7),
 'banktree':dict(BANK=6),
 'unlock0':model(R0,28,150,3,3,QUOTA=4,SURVIVAL=0,FREE=1,FLEX=1,FLEX_AT=0),
 'unlock1':model(R1,28,150,3,3,QUOTA=4,SURVIVAL=0,FREE=1,FLEX=1,FLEX_AT=0),
 'unlock2':model(R1,38,240,3,3,FREE=1,FLEX=2,FLEX_AT=10,BANK=7),
 'unlock3':model(R1,48,220,3,2,FREE=1,FLEX=1,FLEX_AT=0,VALUE=V1,LEAF=3,HEAD=3,ODDS=74,PROBE=0),
 'unlock4':model(R1,0,180,4,3,FREE=1,FLEX=1,FLEX_AT=20),
 'unlock5':model(R1,55,220,3,2,FREE=1,FLEX=1,FLEX_AT=0,FACE=D1,DEGREE=2,RATE=80),
 'guidedbank':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,BANK=7),
 'greedy0':model(R0,100,100,5,1,FREE=1,GUARD=0),
 'greedy1':model(R1,100,100,5,1,FREE=1,GUARD=0),
 'plainagent':model(P3,100,100,5,1,GUARD=0),
 'pair0':paired(FACE=D1),
 'pair1':paired(),
 'pair2':paired(worlds=24,plies=10,fan=4,maps=12,FACE=D1,DEGREE=2,ERROR=15,PENALTY=11),
 'pair3':paired(worlds=18,plies=4,temp=320,fan=5,FACE=D1,ERROR=0,PENALTY=8),
 'fork0':model(F0,28,150,2,3,QUOTA=4,SURVIVAL=0),
 'c2':model(C1,38,420,3,3,QUOTA=4,SURVIVAL=0,PROBE=0),
 'p3fast':model(P3,28,150,2,3,QUOTA=4,SURVIVAL=0,PROBE=0,VALUE=V1,LEAF=3,HEAD=3),
 'q4':model(P3,28,150,2,3,QUOTA=4,SURVIVAL=0,VALUE=V1,LEAF=0,SAMPLES=12,SCALE=34),
 'q5':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,VALUE=V1,LEAF=0,SAMPLES=24,SCALE=48,PROBE=0),
 'guide2':model(P2,65,340),
 'guide3':model(P2,42,260,3,SURVIVAL=15,QUOTA=4),
 'guide4':model(P2,35,400,4,3,PROBE=0),
 'val':dict(VALUE=V1),
 'val-win':dict(VALUE=V1,ODDS=88,HEAD=3),
 'val-net':dict(VALUE=V1,LEAF=2,BLEND=60,ODDS=72,HEAD=3),
 'val-mix':model(P2,65,340,4,VALUE=V1,LEAF=1,HEAD=3,ODDS=77),
 'val-fast':model(P2,62,290,4,VALUE=V1,LEAF=3,HEAD=3,ODDS=65,PROBE=0),
 'supervised':dict(NET='out/study/fit131/epoch-10.bin'),
 'q1':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,VALUE=V1,LEAF=0,SAMPLES=12,SCALE=34),
 'q2':model(P2,50,300,3,VALUE=V1,LEAF=0,SAMPLES=20,SCALE=26,PROBE=0),
 'q3':model(P1,28,150,2,3,QUOTA=4,SURVIVAL=0,VALUE=V1,LEAF=0,SAMPLES=16,SCALE=17,
            PROBE=0,PLAYER=1,DEPTH=4,KEEP=5),
}

def by_group(dataset,data):
    cases=indexed(BASE/dataset/'manifest.csv')
    return {g:sum(int(r['win']) for i,r in data.items() if cases[i]['group']==g)
            for g in sorted({r['group'] for r in cases.values()})}

def compare(out,dataset,build,names,jobs=16,reference=None):
    root=BASE/out
    ref=None
    if reference:
        ref=indexed(BASE/reference/'games.csv')
        assert json.loads((BASE/reference/'meta.json').read_text())['manifest']==sha(BASE/dataset/'manifest.csv')
    for key in names:
        knobs=ARMS[key]
        config={'STUDY_'+k:v for k,v in knobs.items()}
        direct={'GUARD','LATE','SIMS','HARD','MOST','MILLIS','PROFILE'}
        for k in direct:
            if k in knobs:config[k]=config.pop('STUDY_'+k)
        d=run(out+'/'+key,dataset,'agent',build=build,jobs=jobs,**config)
        if key=='stock':ref=d
        stats=dict(arm=key,summary=summary(d),groups=by_group(dataset,d))
        if ref and ref is not d:stats['paired']=pair(ref,d)
        print('stats',stats,flush=True)
        (root/key/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('arms',nargs='+',choices=ARMS.keys())
    p.add_argument('--dataset',default='dev',choices=['dev','pilot','hold'])
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--build',default='v5')
    p.add_argument('--reference')
    a=p.parse_args()
    compare(a.out,a.dataset,a.build,a.arms,a.jobs,a.reference)
