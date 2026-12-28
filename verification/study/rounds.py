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
R5='out/study/free1/player-5000.bin'
T1='out/study/plus1/player-1500.bin'
V2='out/study/compact2/value-640.bin'
T3='out/study/plus1/player-3000.bin'
W1='out/study/warp1/player-500.bin'
H1='out/study/h1/height-36.bin'
B1='out/study/bridge1/player-24.bin'
HS1='out/study/hs1/height-24.bin'
HS2='out/study/hs2/height-20.bin'
SK1='out/study/student1/player-16.bin'
F0='out/study/fork1/player-500.bin'

def model(actor=P1,mix=65,temp=235,count=4,mode=2,**kw):
    return dict(AGENT=actor,MODE=mode,WEIGHT=mix,TEMP=temp,LIMIT=count,**kw)

def paired(actor=R1,value=V1,worlds=12,plies=5,temp=190,maps=6,fan=3,**kw):
    return model(actor,100,temp,5,1,FREE=1,PLAN=worlds,PLIES=plies,MAPS=maps,FAN=fan,
                 VALUE=value,LEAF=0,GUARD=0,**kw)

def visible(actor=T3,cutoff=600,guard=0,**kw):
    return model(actor,100,130,1,1,FREE=1,GUARD=guard,PROJECT=3,QUICK=cutoff,**kw)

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
 'r5':model(R5,100,125,5,1,FREE=1,GUARD=0),
 'rp':model(R5,100,125,5,1,FREE=1,GUARD=0,PROJECT=2),
 'rm':model(R5,100,125,5,1,FREE=1,GUARD=0,PROJECT=1),
 'tp':model(T1,100,135,5,1,FREE=1,GUARD=0,PROJECT=2),
 'tm':model(T1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1),
 'height':model(T1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,HEIGHT=H1),
 'alt':model(T1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,HEIGHT=H1,RESTORE=1),
 'level':model(T3,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,HEIGHT=H1),
 'level2':model(R5,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,HEIGHT=H1),
 'warp':model(W1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1),
 'bridge':model(B1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1),
 'bridge2':paired(B1,V2,12,4,190,6,4,PROJECT=1,FACE=D1,UTILITY=67,PENALTY=22),
 'pheight':paired(T3,V2,14,5,210,7,4,PROJECT=1,HEIGHT=H1,FACE=D1,UTILITY=67),
 'palt':paired(T3,V2,12,4,250,6,4,PROJECT=1,HEIGHT=H1,RESTORE=1,ERROR=12,PENALTY=10),
 'tall':model(T3,45,235,5,2,QUOTA=4,SURVIVAL=0,FREE=1,PROJECT=1,HEIGHT=H1),
 'sky0':visible(R5),
 'sky1':visible(),
 'sky2':visible(W1),
 'sky3':visible(T3,HEIGHT=HS1),
 'sky4':visible(T3,HEIGHT=HS1,RESTORE=1),
 'sky5':visible(R5,HEIGHT=HS1),
 'sky6':visible(SK1),
 'sky7':visible(SK1,guard=4),
 'sky8':visible(T3,guard=4,HEIGHT=HS1),
 'sky9':visible(T1,HEIGHT=HS1),
 'narrow':model(T3,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,HEIGHT=H1,GUESSES=5),
 'narrow2':model(B1,100,135,5,1,FREE=1,GUARD=0,PROJECT=1,GUESSES=5),
 'short':paired(T3,V2,14,5,210,7,4,PROJECT=1,HEIGHT=H1,FACE=D1,UTILITY=67,GUESSES=7),
 'paired5':paired(R5,V2,16,5,220,8,4,FACE=D1,PROJECT=2),
 'pt':paired(T1,V2,16,5,240,8,4,FACE=D1,PROJECT=2),
 'mt':paired(T1,V2,16,5,240,8,4,FACE=D1,PROJECT=1),
 'pt2':paired(T1,V2,12,4,265,6,4,PROJECT=2,ERROR=10,PENALTY=6,CERTAINTY=97),
 'pt3':paired(T1,V2,16,6,240,8,4,PROJECT=2,FACE=D1,UTILITY=25,PENALTY=10),
 'pt4':model(T1,35,220,3,3,QUOTA=4,SURVIVAL=0,FREE=1,PROJECT=2),
 'pt5':model(T1,55,240,3,2,QUOTA=4,SURVIVAL=0,FREE=1,PROJECT=2,VALUE=V2,HEAD=3,LEAF=3,PROBE=0),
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

for checkpoint in (1500,3000,4500,7500,9000,12000):
    for geometry,knobs in [('ha',dict(HEIGHT=HS2)),('hz',dict(HEIGHT=HS2,RESTORE=1))]:
        ARMS[geometry+str(checkpoint)]=visible(f'out/study/plus1/player-{checkpoint}.bin',**knobs)
for checkpoint in range(0,17,2):
    ARMS['sk'+str(checkpoint)]=visible(f'out/study/student2/player-{checkpoint}.bin')
    ARMS['st'+str(checkpoint)]=visible(f'out/study/student3/player-{checkpoint}.bin')
for checkpoint in range(0,21,2):
    ARMS['su'+str(checkpoint)]=visible(f'out/study/student4/player-{checkpoint}.bin',HEIGHT=HS2,RESTORE=1)
    ARMS['pf'+str(checkpoint)]=visible(f'out/study/student5/player-{checkpoint}.bin',FLOW=1)
for checkpoint in range(0,18001,500):
    ARMS['vs'+str(checkpoint)]=visible(f'out/study/vision1/player-{checkpoint}.bin',HEIGHT=HS1,RESTORE=1)
    ARMS['vt'+str(checkpoint)]=visible(f'out/study/vision2/player-{checkpoint}.bin')
    ARMS['vp'+str(checkpoint)]=visible(f'out/study/vision3/player-{checkpoint}.bin',FLOW=1)
    ARMS['speed'+str(checkpoint)]=visible(f'out/study/vision5/player-{checkpoint}.bin',HEIGHT=HS1,RESTORE=1,FLOW=1)

def with_flow(name,**opts):
    return {**ARMS[name],'FLOW':1,**opts}

def flow_variants(name,prefix):
    for mode in range(6):
        ARMS[prefix+str(mode)]=with_flow(name,CHAIN=mode,SPAN=6)
    for mode in (3,4):
        for gap in (0,20,45,70):
            ARMS[f'{prefix}{mode}g{gap}']=with_flow(name,CHAIN=mode,MARGIN=gap,SPAN=4)
        for end in (4,5):
            ARMS[f'{prefix}{mode}s{end}']=with_flow(name,CHAIN=mode,STOP=end,SPAN=6)
    for mode in (1,2,3):
        for start in (3,4,5):
            ARMS[f'{prefix}v{mode}b{start}']=with_flow(name,VETO=mode,BEGIN=start)

flow_variants('sky6','batch')
flow_variants('hz9000','roll')
flow_variants('sk16','step')
flow_variants('sk6','tap')
flow_variants('sk12','clip')
flow_variants('st16','pack')
flow_variants('st8','send')
flow_variants('st2','zip')
flow_variants('st10','feed')
flow_variants('vs3000','go')
flow_variants('vt2000','set')
for i,leader in enumerate(('sky4','hz9000','ha3000','sk16','hz7500','ha9000')):
    for j,alternate in enumerate(('sky6','sk16')):
        for method in range(3):
            ARMS[f'mix{i}{j}{method}']=with_flow(leader,OTHER=ARMS[alternate]['AGENT'],MERGE=method)
    for method in range(3):
        ARMS[f'mix{i}2{method}']=with_flow(leader,OTHER=SK1,THIRD=ARMS['sk16']['AGENT'],MERGE=method)

flow_variants('mix301','duet')
for base in ('tap3','step3','zip3','set3','go3','send3','feed3','duet3','pack3'):
    for burst in (0,1,2,3):
        for sense in range(6):
            ARMS[f'{base}b{burst}e{sense}']=with_flow(base,BURST=burst,SENSE=sense)
for base in ('pf2','pf4','pf6','pf8','su2','su4'):
    flow_variants(base,base+'f')
for family in ('vs','vt','vp','vr','speed'):
    for step in range(0,20001,500):
        name=family+str(step)
        if family=='vr':
            ARMS[name]=visible(f'out/study/vision4/player-{step}.bin',HEIGHT=HS1,RESTORE=1,FLOW=1)
        if name not in ARMS:continue
        for suffix,options in [
                ('a',{}),('b',dict(STOP=5)),('c',dict(SENSE=3)),('d',dict(SENSE=1)),
                ('e',dict(BURST=1)),('f',dict(SENSE=4)),('g',dict(BURST=1,SENSE=3)),
                ('h',dict(MARGIN=45)),('i',dict(MARGIN=70)),('j',dict(SENSE=5))]:
            ARMS[name+suffix]=with_flow(name,CHAIN=3,SPAN=6,**options)
        for count in (3,4,5):
            ARMS[name+'p'+str(count)]=with_flow(name,CHAIN=3,SPAN=count)
def with_frontier(base):
    for depth in (1,2,3,4,5):
        for mode in (1,2,3,4,5):
            for bonus in (50,180,600,3000):
                ARMS[f'{base}r{mode}d{depth}k{bonus}']=with_flow(base,FRONT=depth,RULE=mode,BONUS=bonus)

for base in ('vs4500','vs4500a','vs4500c','vs4500f','vt2000','vs7000','vs7000c','pf2'):
    with_frontier(base)

def continuation(base):
    for depth in (2,3,4,5,6):
        ARMS[f'{base}n{depth}']=with_flow(base,FRONT=depth,RULE=1,BONUS=3000)
        for start in (0,2,3,4,5):
            ARMS[f'{base}n{depth}p{start}']=with_flow(base,FRONT=depth,RULE=1,BONUS=3000,PRESSURE=start,WORK=2048)
    for bonus in (300,600,1000,1800,5000):
        ARMS[f'{base}k{bonus}']=with_flow(base,FRONT=3,RULE=1,BONUS=bonus)
for step in range(3000,18001,500):
    for suffix in ('','a','c','e','f','g','j'):
        continuation('vs'+str(step)+suffix)
for step in range(0,18001,500):
    for family in ('speed','vr','vp'):
        for suffix in ('','a','c','e','g'):
            name=family+str(step)+suffix
            ARMS[name+'n3']=with_flow(name,FRONT=3,RULE=1,BONUS=3000)
for base in ('vt2000','vt4500','st2','su2','sk6','pf2','pf4','pf6','pf2f3','tap3','zip3'):
    continuation(base)
def vision_variants(base):
    for mask in range(1,4):ARMS[f'{base}l{mask}']=with_flow(base,LENS=mask)

for base in ('step3','vs4500c','vs4500a','vs4500cn3','vs4500cn4p2','vs4500en4p2',
             'vs4500cn5p0','vs4500cn5p3','vs4500fn3','vs4500n3','vs7000cn3'):
    vision_variants(base)
def rerank(base,series='risk1'):
    for epoch in (1,2,4,6,8,10,12,14,16):
        for criterion in (1,2,3):
            for gain in (5,15,45,90,150):
                label=f'{base}q{epoch}m{criterion}w{gain}'
                ARMS[label]=with_flow(base,RISK=f'out/study/{series}/risk-{epoch}.bin',
                                      CRITERION=criterion,PREFERENCE=gain*100)
for base in ('vs4500cn3','vs4500cn3l3','vs4500an3','vs4500n3','vs4500en3','vs8000cn3'):
    rerank(base)
def pace_variants(base):
    for rule in range(1,7):
        for strength in (50,100,200,400,800,1500,3000):
            for tail in (0,1):
                ARMS[f'{base}t{rule}w{strength}x{tail}']=with_flow(base,PACE=rule,FORCE=strength,CONTINUE=tail)
for base in ('vs4500cn3','vs4500an3','vs4500en3','vs4500cn3l3','vs4500fn3','vs8000cn3'):
    pace_variants(base)
for base in ('vs4500cn3','vs4500an3','vs4500en3','vs4500cn3l3'):
    for rule in range(1,7):
        for strength in (800,1500,3000):
            for tail in (0,1):
                origin=f'{base}t{rule}w{strength}x{tail}'
                for order in (3,4):
                    ARMS[f'{origin}o{order}']=with_flow(origin,ORDER=order)
    for order in (3,4):
        ARMS[f'{base}o{order}']=with_flow(base,ORDER=order)
for base in ('tap3','step3','zip3','send3','st2','feed3','duet3','pack3','step3s5'):
    for order in (1,2):
        ARMS[f'{base}o{order}']=with_flow(base,ORDER=order)
for base in ('st2','st8','sk16','sk6','st10','vs3000','vt2000'):
    for count in (3,4,5,8,10):
        ARMS[f'{base}x{count}']=with_flow(base,CHAIN=3,SPAN=count,ORDER=1)

def blend_variants(anchor):
    for suffix,chain,opts in (('',0,{}),('c',3,dict(SENSE=3)),('a',3,{}),('e',3,dict(BURST=1))):
        root=anchor+suffix+'n3'
        ARMS[root]=with_flow(anchor,CHAIN=chain,SPAN=6,FRONT=3,RULE=1,BONUS=3000,**opts)
        for gain in (20,40,60,70,80,90):
            ARMS[f'{root}h{gain}']=with_flow(root,GAIN=gain)
        for pace in (0,1,2):
            for force in ((800,1500) if pace else (0,)):
                ARMS[f'{root}t{pace}w{force}']=with_flow(root,ORDER=3,PACE=pace,FORCE=force,LENS=3)

for step in range(1,13):
    name='swa'+str(step)
    ARMS[name]=with_flow('vs4500',AGENT=f'out/study/smooth1/player-{step}.bin')
    blend_variants(name)
for i,(anchor,support) in enumerate([('vs4500','vs10500'),('vs4500','vs7000'),('vs4500','swa11'),
                                      ('swa1','swa7'),('swa6','swa11'),('vs4500','vr2000'),
                                      ('vs4500','vt4500'),('vs4500','swa6'),('vs10500','vr2000')]):
    for weight in (35,100,200):
        name=f'avg{i}w{weight}'
        ARMS[name]=with_flow(anchor,OTHER=ARMS[support]['AGENT'],RATIO=weight,
                             CORRECT_ALL=0 if support.startswith('vt') else 1)
        blend_variants(name)

for base in ('vs11500cn3','vs11500n3','vs11500en3','vs11500an3','vs12500cn3','vs12500n3',
             'vr500cn3','vr500n3','swa6cn3','swa6n3','swa2cn3','swa1n3'):
    rerank(base)
    for lens in (0,3):
        label=base+f'l{lens}'
        ARMS[label]=with_flow(base,LENS=lens,ORDER=3)
        for rule in (1,2,3,4,5,6):
            for strength in (400,800,1200,1500,2000,3000):
                for tail in (0,1):
                    ARMS[f'{label}t{rule}w{strength}x{tail}']=with_flow(label,PACE=rule,FORCE=strength,CONTINUE=tail)

def coupled(label):
    for stage in (4,12,16):
        for scale in (15,45,90):
            ARMS[f'{label}z{stage}w{scale}']=with_flow(
                label,RISK=f'out/study/risk1/risk-{stage}.bin',CRITERION=2,PREFERENCE=scale*100)

for base in ('vs11500cn3','vs11500an3','vs11500en3','swa6cn3','vr500cn3'):
    for lens in (0,3):
        for suffix in ('','t2w800x0','t1w1500x0','t1w1500x1','t6w1500x0','t4w800x0'):
            coupled(base+f'l{lens}'+suffix)

for step in (12,*range(0,18001,500)):
    run_name='vision6' if step!=12 else 'relative-smoke'
    entry=f'out/study/{run_name}'
    for suffix,options in [('',dict(CHAIN=0)),('a',{}),('c',dict(SENSE=3)),('e',dict(BURST=1))]:
        opts=dict(AGENT=f'{entry}/player-{step}.bin',LINKS=f'{entry}/links-{step}.bin',CHAIN=3,SPAN=6)
        opts.update(options)
        root=f'graph{step}{suffix}'
        ARMS[root]=with_flow('vs4500',**opts)
        for gain in (0,50,100,140):
            label=root+'n3'+('' if gain==100 else 'w'+str(gain))
            ARMS[label]=with_flow(root,FRONT=3,RULE=1,BONUS=3000,ATTENTION=gain)

for step in range(500,18001,500):
    for suffix in ('','c'):
        base=f'vt{step}{suffix}'
        if base in ARMS:
            ARMS[base+'n3']=with_flow(base,FRONT=3,RULE=1,BONUS=3000)
for base in ('vs16000n3','vs16000cn3'):
    rerank(base)
    for series in range(1,6):
        for stage in (1,2,4,6,8,10,12,16):
            for mode in (2,4,5,6,7,8):
                for scale in (5,15,45,100,240):
                    key=f'{base}v{series}d{stage}r{mode}w{scale}'
                    ARMS[key]=with_flow(base,RISK=f'out/study/choice{series}/risk-{stage}.bin',
                                        CRITERION=mode,PREFERENCE=scale*100)

for version,stage in [(1,6),(2,8),(3,6),(3,10),(4,8),(5,10)]:
    src=f'out/study/reader{version}/symbol-{stage}.bin'
    for aim in range(1,7):
        for weight in (0,3,10,30,80,1000):
            for dim in (0,25):
                base='vs16000n3'
                arm=f'{base}b{version}h{stage}a{aim}g{weight}d{dim}'
                ARMS[arm]=with_flow(base,READER=src,AIM=aim,BELIEVE=weight*100,UNLIT=dim)
                ARMS[arm+'u']=with_flow(arm,DIARY=0)
                ARMS[arm+'c']=with_flow('vs16000cn3',READER=src,AIM=aim,BELIEVE=weight*100,UNLIT=dim,DIARY=0)

# New checkpoints leave the original actor, risk and renderer arms intact.
for name in ('vs16000n3','vs16000cn3'):
    ARMS[name+'mask']=with_flow(name,LENS=2)
    ARMS[name+'camera']=with_flow(name,LENS=1)
    ARMS[name+'trim']=with_flow(name,LENS=3)
for family,target,checkpoints in [
        ('vr','vision4',range(18500,20001,500)),
        ('mate','cohort1',range(0,3001,200)),
        ('return','cohort2',range(0,3201,200)),
        ('corner','vision7',range(0,16001,500)),
        ('adapt','vision8',range(0,16001,500))]:
    for step in checkpoints:
        for suffix in ('','c','a','e'):
            root=f'{family}{step}{suffix}n3'
            ARMS[root]=with_flow('vs16000'+suffix+'n3',AGENT=f'out/study/{target}/player-{step}.bin')

for series in range(1,11):
    for epoch in (1,2,4,6,8,10,12,16):
        for rule in range(5):
            for cut in (0,10,30,75,1000):
                for guard in range(4):
                    label=f'cx{series}e{epoch}r{rule}c{cut}g{guard}'
                    ARMS[label]=with_flow('vs16000n3',SWITCH=f'out/study/compare{series}/switch-{epoch}.bin',
                                          TARGET=rule,DEBT=guard,MARGIN_MIN=cut)

for series in (4,5,6,7,8):
    for epoch in (2,4,6,8,10,12):
        for width in (2,4):
            for cut in (10,30,75,125,200):
                for start in (0,3,5,6):
                    label=f'gate{series}e{epoch}w{width}c{cut}s{start}'
                    ARMS[label]=with_flow('vs16000n3',SWITCH=f'out/study/compare{series}/switch-{epoch}.bin',
                                          TARGET=4,DEBT=3,COMPARE=width,MARGIN_MIN=cut,FROM=start)

for kind in (1,2,3,4,5):
    for cut in (0,2,3,4):
        for price in (0,10,30,75,150,300,1000):
            key=f'stockroom{kind}p{price}c{cut}'
            ARMS[key]=with_flow('vs16000n3',FRONT=0,CAPACITY=kind,SPARE=price,PRESSURE=cut)
for series,key in enumerate(('width','slack','allow','space','keep','flex'),1):
    for step in (8,12,*range(0,24001,500)):
        for suffix in ('','c'):
            label=f'{key}{step}{suffix}'
            ARMS[label]=with_flow('vs16000'+suffix+'n3',AGENT=f'out/study/room{series}/player-{step}.bin',FRONT=0)
            ARMS[label+'n3']=with_flow(label,FRONT=3)

for series,key in enumerate(('stores','local','ratio','stocked','depths','both'),1):
    for step in (8,12,*range(0,24001,500)):
        for suffix in ('','c'):
            root=f'{key}{step}{suffix}'
            ARMS[root]=with_flow('vs16000'+suffix+'n3',AGENT=f'out/study/stock{series}/player-{step}.bin',FRONT=0)
            ARMS[root+'n3']=with_flow(root,FRONT=3)

for series in range(1,5):
    for step in (2,4,6,8,10,12,16):
        for target,cuts in [(0,(10,30,60,100,150,250,400,650,1000,2000,4000)),
                            (1,(5,10,20,50,100,200,300,500,1000,2000)),
                            (2,(1,5,10,20,50,100,200,300,500,1000)),
                            (3,(1,2,5,10,20,30,50,100,200))]:
            for cut in cuts:
                for method in (0,1):
                    base='vs16000an3'
                    arm=f'wait{series}e{step}d{target}c{cut}a{method}'
                    ARMS[arm]=with_flow(base,PAUSE=f'out/study/lag{series}/pause-{step}.bin',
                                        DIVERGE=target,CHANCE=cut,ACCUMULATE=method)

for action,from_arm in (('six','stockroom1p0c0'),('narrow','stockroom1p0c3'),
                        ('direct','vs16000n3'),('strict','space0')):
    for stop in ('wait2e12d1c100a1','wait2e12d0c400a0','wait2e12d0c150a0'):
        extra={k:ARMS[stop][k] for k in ('CHAIN','SPAN','PAUSE','DIVERGE','CHANCE','ACCUMULATE')}
        ARMS[action+stop]=with_flow(from_arm,**extra)

for rule in range(1,21):
    for window in (7,8,10,11,13):
        for start in (0,2,3,4,5):
            for price in (25,60,120,250,500,1000,2800):
                key=f'owe{rule}w{window}s{start}p{price}'
                ARMS[key]=with_flow('stockroom1p0c0',SETTLE=rule,WINDOW=window,SETTLE_FROM=start,
                                    SETTLE_BONUS=price,SETTLE_NODES=768)

for rule in (2,3,4,13,17,18,19,20):
    for price in (120,250,500,1000):
        for guard in (0,1,2,4,5,6,8,9,16,32,33):
            for rank in (0,3):
                key=f'keep{rule}p{price}g{guard}r{rank}'
                ARMS[key]=with_flow(f'owe{rule}w11s3p{price}',SETTLE_GUARD=guard,SETTLE_RANK=rank)

for name,control in (('up','vs16000n3'),('judge','stockroom1p0c0'),('trim','owe3w11s3p500'),
                     ('trimlow','owe3w11s3p250'),('trimmax','owe2w11s0p500'),('trimmenu','owe14w11s3p500')):
    mode=1 if name in ('up','judge') else 2
    for guard in (0,1,3):
        for width in (2,4):
            for level in (100,200,300,350,400,450,475,500,525,550,575,600):
                key=f'{name}g{guard}w{width}p{level}'
                ARMS[key]=with_flow(control,CONTRAST='out/study/sign-test/direction-4.bin',
                                    CONTEST=mode,RIVALS=width,PROTECT=guard,ODD_MIN=level)

for prefix,base in [('menu','owe14w11s3p500'),('debts','owe3w11s3p500')]:
    for stop in ('wait2e12d1c100a1','wait2e12d0c150a0','wait2e12d0c400a0'):
        opts={k:ARMS[stop][k] for k in ('CHAIN','SPAN','PAUSE','DIVERGE','CHANCE','ACCUMULATE')}
        ARMS[prefix+stop]=with_flow(base,**opts)

for stem,base in [('tip','stockroom1p0c0'),('flip','owe14w11s3p500'),('peek','owe3w11s3p500')]:
    for rule in range(1,6):
        for depth,paid in [(2,0),(2,1),(3,0),(3,1),(3,4),(3,8),(4,1)]:
            for prior in (0,1,2):
                for gain in (100,300,600,1200,2400,6000):
                    label=f'{stem}{rule}h{depth}c{paid}d{prior}p{gain}'
                    ARMS[label]=with_flow(base,PEEK=rule,PEEK_DEPTH=depth,PEEK_PAID=paid,
                                          PEEK_PRIOR=prior,PEEK_GAIN=gain,PEEK_GUARD=1,
                                          PEEK_TOP=4,PEEK_FROM=3,PEEK_STOCK=2,PEEK_WORK=1536)

for stem,base in [('aid','owe14w11s3p500'),('dry','flip2h3c1d0p2400')]:
    for rule in range(1,7):
        for depth in (2,3,4):
            for guard in (0,1,2,3,4):
                for price in (0,50,100,200,400):
                    for gain in (100,300,600,1200,3000,6000,12000):
                        key=f'{stem}{rule}h{depth}g{guard}k{price}p{gain}'
                        ARMS[key]=with_flow(base,AID=rule,AID_DEPTH=depth,AID_GUARD=guard,AID_PRICE=price,
                                            AID_GAIN=gain,AID_STOCK=1,AID_FROM=3,AID_WORK=1024)

for guard in range(5,10):
    for price,gain in [(0,3000),(0,6000),(0,12000),(50,6000),(50,12000)]:
        for formula in (1,3,4):
            arm=f'strand{guard}r{formula}k{price}p{gain}'
            ARMS[arm]=with_flow('owe14w11s3p500',AID=formula,AID_DEPTH=3,AID_GUARD=guard,
                                AID_PRICE=price,AID_GAIN=gain,AID_STOCK=1,AID_FROM=3,AID_WORK=1024)

for tag,base in [('buffer','owe14w11s3p500'),('bothways','strand9r3k0p6000'),
                 ('probe','flip2h3c1d0p2400'),('bothsafe','strand6r3k0p6000')]:
    for flags in (1,2,3,4,5,6,7,9,11,13,15):
        for start in (4,5):
            for spare in (0,1):
                for gain in (300,900,2400,6000,12000):
                    key=f'{tag}{flags}b{start}r{spare}p{gain}'
                    ARMS[key]=with_flow(base,CUSHION=flags,CUSHION_FROM=start,CUSHION_STOCK=2,
                                        CUSHION_SPARE=spare,CUSHION_GAIN=gain)

for tag,base in [('twice','owe14w11s3p500'),('ask','strand6r3k0p6000')]:
    for rule in (1,2,3):
        for depth in (2,3,4):
            for credit,room,end in [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(1,0,16),(0,0,32)]:
                for prior,guard in [(0,1),(1,1),(2,1),(0,2),(0,3)]:
                    for gain in (200,600,1200,2400,6000):
                        key=f'{tag}{rule}h{depth}c{credit}m{room}e{end}d{prior}g{guard}p{gain}'
                        ARMS[key]=with_flow(base,TWO=rule,TWO_DEPTH=depth,TWO_PAID=credit,TWO_ROOM=room,
                            TWO_BONUS=end,TWO_PRIOR=prior,TWO_GUARD=guard,TWO_GAIN=gain,TWO_TOP=4,
                            TWO_FROM=3,TWO_STOCK=2,TWO_WORK=3072)

for rule in range(1,13):
    for begin in (0,2,3,4,5):
        for done in (0,60,100,120,150,180):
            key=f'recall{rule}b{begin}a{done}'
            ARMS[key]=with_flow('owe14w11s3p500',RECALL=rule,RECALL_FROM=begin,RECALL_AFTER=done)

for series in (1,2,3,4,5,6):
    for step in (1,2,3,4,5,6,8,9,10,12):
        for metric,guard in [(0,3),(0,2),(0,7),(0,0),(0,11),(1,3),(2,3),(3,3),(4,3),(6,3)]:
            for cut in (0,10,30,50,70,100,150,250,1000):
                arm=f'proof{series}e{step}m{metric}g{guard}c{cut}'
                ARMS[arm]=with_flow('owe14w11s3p500',EXPOSURE=f'out/study/danger{series}/risk-{step}.bin',
                    EXPOSURE_MODE=metric,EXPOSURE_WIDTH=6,EXPOSURE_GUARD=guard,EXPOSURE_CUT=cut)
for series in (1,2,3,4):
    for step in range(1,11):
        for mode in (0,1,2,3,4):
            for cut in (0,10,30,60,120):
                arm=f'hint{series}e{step}m{mode}c{cut}'
                ARMS[arm]=with_flow('vs16000n3',SWITCH=f'out/study/future{series}/switch-{step}.bin',
                    TARGET=mode,DEBT=3,MARGIN_MIN=cut)

# Keep the input normalization common to both predictors. Only the capacity
# policy uses the 32 clearance columns. The older LN05 weights ignore them.
for stem in ('slack6500','slack7500','slack8000','slack8500','slack9000',
             'slack9500','slack10000','slack11000','slack12000','slack13500',
             'space6000','space9000','space12000','keep6000','keep9000','keep12000'):
    for label,base in [('d','owe14w11s3p500'),('t','twice2h3c1m0e0d0g1p2400'),
                       ('g','twice1h3c1m0e0d0g1p600'),('v','stockroom1p0c0')]:
        ARMS[stem+label]=with_flow(base,AGENT=ARMS[stem]['AGENT'])
    for rule in (3,14):
        for gain in (125,250,500,750,1000):
            ARMS[f'{stem}j{rule}p{gain}']=with_flow(stem,SETTLE=rule,WINDOW=11,SETTLE_FROM=3,
                                                     SETTLE_BONUS=gain,SETTLE_NODES=768)
    for ratio in (25,50,100,200,400):
        for mode in (0,1,2):
            root=f'{stem}u{ratio}z{mode}'
            ARMS[root]=with_flow(stem,OTHER=ARMS['vs16000n3']['AGENT'],RATIO=ratio,
                                 CORRECT_ALL=1,MERGE=mode)
            if mode==0:
                ARMS[root+'d']=with_flow('owe14w11s3p500',AGENT=ARMS[stem]['AGENT'],
                    OTHER=ARMS['vs16000n3']['AGENT'],CORRECT_ALL=1,MERGE=mode,RATIO=ratio,
                    SETTLE_BONUS=385,BONUS=2308)

for tag,host in [('map','owe14w11s3p500'),('seek','slack6500'),('chart','slack6500j14p125')]:
    for rule in (1,2):
        for prior,center,dim,update in [(0,0,0,0),(0,0,0,100),(1,0,0,0),(2,0,0,0),
              (0,2,0,0),(0,4,0,0),(0,4,30,0),(0,4,100,0),(0,4,30,100),(1,4,30,0),(2,4,30,0),
              (3,0,0,0),(3,4,30,0),(4,0,0,0),(4,4,30,0),(5,0,0,0),(5,4,30,0),(6,0,0,0),(6,4,30,0)]:
            for weight in (200,600,1200,2400,4800):
                key=f'{tag}{rule}r{prior}b{center}d{dim}u{update}p{weight}'
                ARMS[key]=with_flow(host,TWO=rule,TWO_DEPTH=3,TWO_PAID=1,TWO_ROOM=0,TWO_BONUS=0,
                    TWO_PRIOR=0,TWO_GUARD=1,TWO_GAIN=weight,TWO_TOP=4,TWO_FROM=3,TWO_STOCK=2,TWO_WORK=3072,
                    SCOUT='out/study/reader4/symbol-8.bin',SCOUT_MODE=prior,SCOUT_CENTER=center,
                    SCOUT_DIM=dim,SCOUT_UPDATE=update,SCOUT_MIN=25)

for series in range(1,7):
    for step in range(0,16001,500):
        actor=f'out/study/scatter{series}/player-{step}.bin'
        for suffix,host in [('', 'slack6500'),('d','slack6500d'),('n3','slack6500n3'),('j','slack6500j14p125')]:
            ARMS[f'mist{series}e{step}{suffix}']=with_flow(host,AGENT=actor)

for series in ('test',*range(1,7)):
    for step in (8,*range(0,16001,500)):
        path=f'out/study/route{series}/mix-{step}.bin'
        for suffix in ('','d'):
            ARMS[f'blend{series}e{step}{suffix}']=with_flow('slack6500u50z0'+suffix,ROUTER=path)

for series,host in [('due','slack6500u50z0d'),('need','slack6500u50z0'),('bill','owe14w11s3p500')]:
    for trigger in (1,2,3,6,7,8,9,10,11):
        for begin in (3,4):
            ARMS[f'{series}r{trigger}b{begin}']=with_flow(host,RECALL=trigger,RECALL_FROM=begin)
    for cost in range(1,6):
        for flags in (0,1,2,3,4,5,8,9,10,11,13,16,17,25,33,37,41):
            for minimum in (0,50,100):
                base=with_flow(host,TIGHT=cost,TIGHT_FLAGS=flags,TIGHT_MARGIN=minimum)
                root=f'{series}{cost}f{flags}m{minimum}'
                ARMS[root]=base
                ARMS[root+'r']=dict(base,RECALL=13)

for key,base in [('carry','due3f1m0'),('wait','need3f1m0'),('saved','bill3f1m0'),
                 ('rare','due1f3m0'),('strict','due3f1m100')]:
    for length in (0,2,4,7,10,16,17,18,19,20,21,22,23,24,40,80,240):
        for flags in (1,2,3,4,6,7,11,15,19,23,31,35,39):
            ARMS[f'{key}{length}m{flags}']=with_flow(base,MAINTAIN=flags,PROLONG=length)
        if length:
            for stop in (0,3,4):
                ARMS[f'{key}{length}r{stop}']=with_flow(base,RECALL=13,PROLONG=length,RELAX=stop)

for key,base in [('finish','due3f1m0'),('follow','need3f1m0'),('cover','bill3f1m0'),
                 ('clean','due1f3m0'),('promise','due3f1m100')]:
    for length in (4,7,10,16,24,40,80,240):
        for flags in (0,1,2,3,4,6,7,11,15,19,23,31,35,39):
            ARMS[f'{key}{length}m{flags}']=with_flow(base,COMPLETE=1,MAINTAIN=flags,PROLONG=length)

for series in range(1,6):
    for epoch in range(1,11):
        model=f'out/study/judge{series}/pivot-{epoch}.bin'
        for head in range(6):
            for threshold in (3,10,25,50,100,200):
                for guard in (0,1,4):
                    tag=f'judge{series}e{epoch}h{head}t{threshold}g{guard}'
                    ARMS[tag]=with_flow('slack6500u50z0',PIVOT=model,PIVOT_HEAD=head,
                                        PIVOT_RULE=guard,PIVOT_CUT=threshold)

for prefix,host in [('watch','slack6500u50z0d'),('note','slack6500u50z0'),('mind','owe14w11s3p500')]:
    for trigger in range(14,27):
        for begin in (3,4):
            for after in (0,60,100,120,150):
                for period,stop in ((0,0),(7,0),(16,3),(24,3),(24,0),(40,3)):
                    key=f'{prefix}{trigger}b{begin}a{after}n{period}r{stop}'
                    ARMS[key]=with_flow(host,RECALL=trigger,RECALL_FROM=begin,RECALL_TO=5,
                                        RECALL_AFTER=after,PROLONG=period,RELAX=stop)

for step in range(7500,13501,500):
    for ratio in (25,50,100):
        for suffix in ('','d'):
            ARMS[f'late{step}u{ratio}{suffix}']=with_flow('slack6500u50z0'+suffix,
                           AGENT=f'out/study/room2/player-{step}.bin',RATIO=ratio)
for label,host in [('draw','slack6500u50z0d'),('flip','slack6500u50z0'),('look','owe14w11s3p500'),
                   ('extra','carry16r0'),('over','carry10m3'),('reach','finish10m3')]:
    for mode in range(1,7):
        for flags in (0,1,2,3,4,5,8,9,16):
            for threshold in (0,100,300,500,1000):
                for begin in (3,4):
                    name=f'{label}{mode}f{flags}m{threshold}b{begin}'
                    ARMS[name]=with_flow(host,DRAW=mode,DRAW_FLAGS=flags,DRAW_FROM=begin,
                                         DRAW_MARGIN=threshold)

for i in (*range(9),12,13,14):
    for j in (0,9,10,11):
        for suffix in ('','d'):
            opts={'AGENT':f'out/study/means1/player-{i}.bin'}
            if j:opts['OTHER']=f'out/study/means1/player-{j}.bin'
            ARMS[f'mean{i}v{j}{suffix}']=with_flow('slack6500u50z0'+suffix,**opts)
    ARMS[f'mean{i}']=with_flow('slack6500',AGENT=f'out/study/means1/player-{i}.bin')

# A saturated visible closure can lead to a state where new information
# is necessary. Let the no-known-exit test handle that distinct case.
for stem in ('clean','finish','promise','follow','cover'):
    for period in (4,7,10,16,24,40):
        for flags in (0,1,2,3,4,6,7,11,15,19,23,31,35,39):
            for mode in (1,2):
                host=f'{stem}{period}m{flags}'
                ARMS[host+f'p{mode}']=with_flow(host,DRAW=mode,DRAW_FLAGS=0,
                                               DRAW_FROM=3,DRAW_MARGIN=0)

for stem,host in [('reserve','clean16m7p1'),('spare','draw1f0m0b3'),
                  ('save','slack6500u50z0d'),('float','late12500u50d')]:
    for h in (1,2,3,4):
        for flag in (0,1,3,7,15,16,17,19,23,31,48,49,51,55,63,127,144,147,159,176,179,191,255):
            ARMS[f'{stem}{h}f{flag}']=with_flow(host,RESERVE=h,RESERVE_FLAGS=flag)

for tag in ('reserve','spare','save','float'):
    for horizon in (1,2):
        for flag in (0,1,3,7,15):
            host=f'{tag}{horizon}f{flag}'
            for ready in (1,2,3,4,5,6,7):
                ARMS[f'{host}b{ready}']=with_flow(host,RESERVE_READY=ready)

for stem,host in [('budget','draw1f0m0b3'),('pair','draw1f16m0b3'),
                  ('finishdraw','clean16m7p1'),('savepay','reserve1f15b7'),
                  ('holdpay','reserve1f15b5'),('cost','draw1f1m0b3')]:
    for bonus in (1,10,25,50,75,100,150,200,300,500,1000):
        for mode in (1,2,3,4,5,6):
            ARMS[f'{stem}{bonus}v{mode}']=with_flow(host,DRAW_BONUS=bonus,DRAW=mode)

for stem,host in [('align','savepay50v1'),('posed','slack6500u50z0d'),
                  ('turn','late12500u50d'),('cleanframe','clean16m7p1')]:
    for rule in (0,1,2,3):
        for lens in (0,1,2,3):
            ARMS[f'{stem}{rule}t{lens}']=with_flow(host,ORIENTATION=rule,LENS=lens)
for eight_series in (1,2,3,4):
    for step in range(0,6501,500):
        for suffix,host in [('', 'slack6500'),('b','slack6500u50z0d'),('d','slack6500d'),
                            ('r','savepay50v1'),('o','align1t0')]:
            ARMS[f'eight{eight_series}e{step}{suffix}']=with_flow(host,
                  AGENT=f'out/study/eight{eight_series}/player-{step}.bin')

# Screen requests are counted along complete trajectories. A pause
# score can truncate an existing plan, never add a hidden action.
for tag,host in (('screened','slack6500u50z0d'),('stream','late12500u50d'),
                 ('average','mean4v0d'),('steady','slack6500u50z0')):
    ARMS[tag+'0']=with_flow(host,CHAIN=3,SPAN=6)
    for head,cutoffs in ((0,(150,250,400,550,750,1000,1600)),
                         (1,(50,100,150,200,350,500,750)),
                         (2,(20,50,100,150,200)),(3,(3,5,10,20))):
        for point in cutoffs:
            for rolling in (0,1):
                ARMS[f'{tag}{head}c{point}a{rolling}']=with_flow(host,CHAIN=3,SPAN=6,
                         PAUSE='out/study/lag2/pause-12.bin',DIVERGE=head,
                         CHANCE=point,ACCUMULATE=rolling)

for prefix,host in [('safe','savepay50v1'),('slow','clean16m7p1'),
                    ('live','late12500u50d'),('early','slack6500u50z0d')]:
    for cap in range(2,8):
        for label,source in [('p','stream2c200a1'),('q','stream1c350a1'),('r','stream0c400a0'),
                             ('s','stream3c5a0'),('t','stream0c150a0'),('u','stream0')]:
            extra={k:v for k,v in ARMS[source].items()
                   if k in ('PAUSE','CHANCE','DIVERGE','ACCUMULATE','CHAIN','SPAN')}
            key=f'{prefix}{cap}{label}'
            ARMS[key]=with_flow(host,BATCH_CAP=cap,**extra)
            for modifier,opts in [('a',dict(BURST=1)),('b',dict(SENSE=3)),('c',dict(SPAN=2)),
                                  ('d',dict(SENSE=2)),('e',dict(BURST=3)),('f',dict(MARGIN=10))]:
                ARMS[key+modifier]={**ARMS[key],**opts}

for step in range(0,6501,500):
    for style,host in [('b','late12500u50d'),('p','stream2c200a1'),('r','savepay50v1')]:
        ARMS[f'fused{step}{style}']=with_flow(host,AGENT=f'out/study/room6/player-{step}.bin')
    if step<=5000:
        for suffix in ('','a','n3','an3'):
            ARMS[f'links{step}{suffix}']=with_flow('graph500'+suffix,
                 AGENT=f'out/study/vision9/player-{step}.bin',LINKS=f'out/study/vision9/links-{step}.bin')

# Compare snapshots with the total relative weight of the generic player fixed.
# The arena supplies only the public board, never a type or case identifier.
for marker,host in [('one','savepay50v1'),('few','safe7q'),('run','safe7p'),
                    ('mixstage','late12500u50d'),('pausemix','stream2c200a1')]:
    for x in [0,10,20,30,40,50,60,70,80,90,100]:
        coeff={'AGENT':ARMS['slack6500' if x<100 else 'late12500u50d']['AGENT']}
        if 0<x<100:
            coeff.update(THIRD=ARMS['late12500u50d']['AGENT'],
                         THIRD_WEIGHT=round(100*x/(100-x)),RATIO=round(5000/(100-x)))
        ARMS[f'consensus{marker}{x}']=with_flow(host,**coeff)

for series in range(0,7):
    for step in (8,*range(0,10001,500)):
        src=f'out/study/duet{series}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('q','safe7q'),('r','savepay50v1')]:
            ARMS[f'duet{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                          OTHER=f'{src}/partner-{step}.bin')

for series in range(0,5):
    for step in (8,*range(0,6501,500)):
        src=f'out/study/credit{series}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('q','safe7q')]:
            ARMS[f'credit{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                            OTHER=f'{src}/partner-{step}.bin')

for series in range(6):
    for step in (8,*range(0,6001,500)):
        src=f'out/study/sharp{series}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('q','safe7q')]:
            ARMS[f'sharp{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                           OTHER=f'{src}/partner-{step}.bin')

for series in range(0,6):
    for step in (8,*range(0,10001,500)):
        src=f'out/study/district{series}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('q','safe7q')]:
            ARMS[f'district{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                              OTHER=f'{src}/partner-{step}.bin')

# Per-offer supervision recomputed with the later capacity player.
for label,host in [('glance','stream'),('joint','live7'),('brief','safe7'),('ceil','live5')]:
    for recipe in ('p','q','r','s','t','pc','pe'):
        source=host+recipe if host!='stream' else 'live7'+recipe
        base=dict(ARMS[source])
        if host=='stream':
            base.pop('BATCH_CAP')
        ARMS[label+recipe]={**base,'PAUSE':'out/study/lag3/pause-14.bin'}
    for head,cutoffs in ((0,(200,400,800)),(1,(150,350,600)),(2,(100,200,400)),(3,(2,5,10,20))):
        for point in cutoffs:
            for rolling in (0,1):
                ARMS[f'{label}{head}c{point}a{rolling}']=with_flow(label+'p',DIVERGE=head,
                                              CHANCE=point,ACCUMULATE=rolling)

# Require a common legal continuation until observations distinguish
# the possible orders. Optimistic variants solve each order separately.
for label,host in [('agree','safe7q'),('could','live7p'),('robust','late12500u50d'),
                   ('both','savepay50v1'),('waitboth','briefq')]:
    for horizon in (1,2,3,4):
        for flags in (0,1,2,3,4,5):
            for trigger in (0,3,4):
                ARMS[f'{label}{horizon}v{flags}s{trigger}']=with_flow(host,AMBIGUITY=horizon,
                   AMBIG_EDGES=4,AMBIG_WORK=512,AMBIG_FROM=trigger,AMBIG_FLAGS=flags)

for label,host in [('faces','safe7q'),('clearfaces','savepay50v1'),
                   ('light','live7p'),('litorder','late12500u50d')]:
    for d in (1,2,3,4):
        for match in (1,2,4,8):
            for flags in (0,1,4,5):
                for margin in (0,10,25,50):
                    ARMS[f'{label}{d}m{match}f{flags}t{margin}']=with_flow(host,AMBIGUITY=d,
                        AMBIG_EDGES=4,AMBIG_WORK=1024,AMBIG_FROM=3,AMBIG_FLAGS=flags,
                        AMBIG_MATCH=match,AMBIG_MARGIN=margin)

OBSERVABLE={1:(6,8,10,12,14,16,18,22,26), 2:(1,2,3,4,5,6),
            3:(12,16,20,24,28,32,40,48), 4:(0,24,48,72,96,120,144,168,192,216,500),
            5:(1,2,3,4), 6:(1,4,8,12,16,20), 7:(4,8,12,16,20,24,32),
            8:(1,2,3,4), 9:(1,2,3,4,5,6,8)}
for label,host in [('adapt','safe7q'),('stance','savepay50v1'),('phased','live7p'),
                   ('array','late12500u50d'),('duo','briefq')]:
    for feature,levels in OBSERVABLE.items():
        for level in levels:
            for flip in (0,1):
                ARMS[f'{label}{feature}v{level}r{flip}']=with_flow(host,
                          AGENT=ARMS['slack6500']['AGENT'],THIRD=ARMS['late12500u50d']['AGENT'],
                          STAGE=feature,STAGE_AT=level,STAGE_REVERSE=flip)

# Compare stop-on-clear, lag and risk rules with matched ranking gates.
for label,host in [('resolve','briefpe'),('hush','safe7pe'),('focus','briefs'),
                   ('pilotage','jointpe'),('glimpse','glances')]:
    for feature,levels in OBSERVABLE.items():
        for level in levels:
            for flip in (0,1):
                ARMS[f'{label}{feature}v{level}r{flip}']=with_flow(host,
                          AGENT=ARMS['slack6500']['AGENT'],THIRD=ARMS['late12500u50d']['AGENT'],
                          STAGE=feature,STAGE_AT=level,STAGE_REVERSE=flip)


for label,host in [('subLive','live7p'),('subBrief','briefp'),('subLate','late12500u50d'),
                   ('subSafe','safe7q'),('subAdapt','adapt4v48r0'),('subRisk','joints'),
                   ('subHigh','adapt8v1r0'),('subClear','briefpe')]:
    for depth in (1,2,3,4):
        for flags in (0,1,2,3,4,5,6,7,8,9,10,11,16,17,18,19,32,33,49,50,51,64,65,66,80,
                      81,82,84,88,96,98,112,114,128,129,130,131,145,147,176,192,208,256,
                      257,258,259,272,273,275,304,320,336,384,385,448):
            assert f'{label}{depth}f{flags}' not in ARMS
            ARMS[f'{label}{depth}f{flags}']=with_flow(host,SUBSTITUTE=depth,SUB_FLAGS=flags)


for series in range(0,9):
    for step in (3,*range(0,3001,100)):
        src=f'out/study/mirror{series}'
        for suffix,host in [('d','late12500u50d'),('l','live7p'),('q','safe7q'),('s','glances'),
                            ('p','stream2c200a1')]:
            ARMS[f'mirror{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                            OTHER=f'{src}/partner-{step}.bin')


for label,host in [('ahead','late12500u50d'),('aheadLive','live7p'),('aheadSafe','safe7q'),
                   ('aheadAdapt','adapt4v48r0'),('aheadClear','briefpe')]:
    for gain in (1,2,3,5):
        for flags in (0,1,2,3,4,5,6,7,8,9,16,17,32,33,34,35,64,66,128,129,130,131):
            for odds in (0,100,500,900):
                key=f'{label}{gain}f{flags}r{odds}'
                assert key not in ARMS
                ARMS[key]=with_flow(host,EXTRA_COVERS=gain,COVER_CONDITIONS=flags,COVER_RATIO=odds)


# Minimum unavoidable cards among all schedules with the same first tap.
for label,host in [('paths','late12500u50d'),('opens','focus4v48r0'),('trails','array4v48r0'),
                   ('pathq','safe7q'),('steps','glimpse4v48r0')]:
    for scope in range(6):
        for depth,begin in [(1,3),(2,3),(3,2),(3,3),(3,4),(3,5)]:
            for flags in (0,1,2,4,5,8,10,16,32):
                for price in (80,200,500,1200,3000):
                    key=f'{label}{scope}d{depth}b{begin}f{flags}p{price}'
                    assert key not in ARMS
                    ARMS[key]=with_flow(host,ROUTE_PRICE=price,ROUTE_SCOPE=scope,ROUTE_DEPTH=depth,
                                        ROUTE_FROM=begin,ROUTE_FLAGS=flags,ROUTE_WORK=8192)


# Small head corrections learned only from pairs of public observations.
for series in range(0,7):
    src=f'out/study/rfit{series}'
    for step in range(1,25):
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('s','glances')]:
            ARMS[f'rfit{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                          OTHER=f'{src}/partner-{step}.bin')

# Matched interventions. Bit 0 controls the full saturated-tray rule and
# its continuation, bit 1 the last draw, bit 2 the reserve; keep the exact
# same phase switch, pause and burst settings for all eight cells.
for mode,host in [('focus','focus4v48r0'),('resolve','resolve4v48r0'),('adapt','adapt4v48r0')]:
    for bits in range(8):
        key=f'split{mode}{bits}'
        assert key not in ARMS
        x=dict(ARMS[host])
        for bit,keys in [(1,'TIGHT TIGHT_FLAGS TIGHT_MARGIN COMPLETE MAINTAIN PROLONG'),
                         (2,'DRAW DRAW_FLAGS DRAW_FROM DRAW_MARGIN DRAW_BONUS'),
                         (4,'RESERVE RESERVE_FLAGS RESERVE_READY')]:
            if not bits&bit:
                for name in keys.split():x.pop(name)
        ARMS[key]=x
        if bits&1:
            for turns in (2,4,6,8,10,12,14,18,20,24):
                ARMS[key+f'w{turns}']={**x,'PROLONG':turns}


# Same-deal alternative returns applied to both player's nonlinear layers.
for series in range(1,9):
    for step in range(1,13):
        src=f'out/study/tune{series}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('s','glances')]:
            ARMS[f'tune{series}e{step}{suffix}']=with_flow(host,AGENT=f'{src}/player-{step}.bin',
                                                          OTHER=f'{src}/partner-{step}.bin')

# Only the partner of this pair was updated. Test one component swap
# under unchanged stopping rules, with and without the phase switch.
for trained in ['duet2e4000d','duet2e500d','duet2e5000d']:
    trained_pair=ARMS[trained]
    for marker,base in [('g','glances'),('b','live7pc'),('t','live4p'),
                       ('x','paths0d3b3f4p500'),('y','paths2d3b3f0p200'),
                       ('a','array4v48r0'),('m','glimpse4v48r0'),
                       ('f','focus4v48r0'),('v','resolve4v48r0'),
                       ('u','adapt4v48r0'),('z','phased4v48r0'),
                       ('i','pilotage4v48r0'),('l','splitfocus6'),('k','splitresolve6')]:
        name=trained[:-1]+marker
        assert name not in ARMS
        ARMS[name]=with_flow(base,OTHER=trained_pair['OTHER'])


# A matched variant with three or four sequential observations of
# blind stacks, and an explicit second-clear objective.
for stem,host in [('twice','late12500u50d'),('twiceD','duet2e4000d'),('twiceA','array4v48r0')]:
    ARMS[stem+'First']=with_flow(host,DRAW=1,DRAW_FLAGS=0,DRAW_FROM=3,DRAW_MARGIN=0)
    for depth in [2,3,4]:
        for start in [3,4,5]:
            for bonus in [0,50,100,200,400]:
                for flags in [0,1,3,4,8,9,11]:
                    for mode in range(5):
                        key=f'{stem}{depth}s{start}b{bonus}f{flags}m{mode}'
                        assert key not in ARMS
                        ARMS[key]=with_flow(host,FUTURE=depth,FUTURE_FROM=start,FUTURE_BONUS=bonus,
                                            FUTURE_FLAGS=flags,FUTURE_MODE=mode,FUTURE_WORK=100000)

for n in range(1,4):
    for it in range(0,5001,500):
        src=f'out/study/partner{n}'
        for suffix,host in [('d','late12500u50d'),('p','stream2c200a1'),('a','array4v48r0'),
                            ('s','glances'),('q','safe7q')]:
            tag=f'partner{n}e{it}{suffix}'
            assert tag not in ARMS
            ARMS[tag]=with_flow(host,OTHER=f'{src}/partner-{it}.bin')


# Change both public models together using the existing phase gate.
# A threshold of 0 at mode 4 selects the second pair throughout. 500
# leaves it dormant, covering both limits without inspecting a deal.
for label,host in [('bothD','array4v48r0'),('bothR','resolve4v48r0'),('bothF','focus4v48r0'),
                   ('bothP','phased4v48r0'),('bothM','glimpse4v48r0'),
                   ('bothC','splitfocus6'),('bothB','splitresolve6'),('bothU','adapt4v48r0')]:
    for n,end in [('d','duet2e4000d'),('w','duet1e3000d'),('k','credit3e4000d'),
                  ('s','rfit5e12d'),('r','late12500u50d')]:
        assert ARMS[host]['STAGE']==4 and ARMS[host]['STAGE_AT']==48
        for level in (0,24,48,72,96,120,144,168,500):
            key=f'{label}{n}{level}'
            assert key not in ARMS
            ARMS[key]=with_flow(host,THIRD=ARMS[end]['AGENT'],LATER=ARMS[end]['OTHER'],STAGE_AT=level)


# Logistic contrast restricted to interventions that change the ending.
for dataset in (1,2):
    folder=f'out/study/odds{dataset}'
    for trial in range(1,25):
        for suffix,host in [('d','late12500u50d'),('g','glances'),('p','stream2c200a1')]:
            key=f'odds{dataset}e{trial}{suffix}'
            assert key not in ARMS
            ARMS[key]=with_flow(host,AGENT=f'{folder}/player-{trial}.bin',
                                OTHER=f'{folder}/partner-{trial}.bin')


# Expected end result for each entire prefix of the current tap plan.
for letter,host in [('d','duet2e4000g'),('l','glances'),('r','bothRd48'),('f','bothFd48'),
                    ('v','bothUd48'),('c','bothBd48'),('m','bothMd48')]:
    template=dict(ARMS[host])
    for prop in ('PAUSE','CHANCE','DIVERGE','ACCUMULATE'):
        template.pop(prop)
    assert template['CHAIN']==3 and template['SPAN']==6
    for series in range(4):
        for epoch in (2,6,10,14):
            binary=f'out/study/buttons{series}/batch-{epoch}.bin'
            for credit in (50,100,200,350,500,800,1500,2500,5000,10000,1000000):
                for rebate in (0,50,100):
                    key=f'plan{letter}{series}e{epoch}p{credit}r{rebate}'
                    assert key not in ARMS
                    ARMS[key]=dict(template,BATCH_PLAN=binary,BATCH_PRICE=credit,BATCH_REBATE=rebate)


# Verify the public space left at successive attainable clears.
for label,host in [('r','bothRd48'),('f','bothFd48'),('h','savepay50v1'),
                   ('a','planf1e14p500r0'),('b','planf1e14p800r0'),
                   ('c','planf1e14p1500r0'),('d','planr1e14p1500r0')]:
    assert ARMS[host]['RESERVE']>0
    for depth in (2,3,4,5):
        for cost in (0,1,6):
            for minimum in (1,2):
                for scope in (0,1,2):
                    key=f'cover{label}{depth}c{cost}n{minimum}s{scope}'
                    assert key not in ARMS
                    ARMS[key]=dict(ARMS[host],ROOM_DEPTH=depth,ROOM_COST=cost,ROOM_MIN=minimum,
                                   ROOM_SCOPE=scope,ROOM_NODES=4096)


# Specialize the late pair using states sampled from a fixed opening.
for experiment in (1,2,3,4):
    source='out/study/relay3a' if experiment==3 else f'out/study/relay{experiment}'
    for iteration in range(0,3001,500):
        for letter,host in [('d','bothDd48'),('r','bothRd48'),('f','bothFd48'),('m','bothMd48'),
                            ('p','planf1e14p500r0'),('q','planf1e14p800r0'),('v','planr1e14p1500r0')]:
            prefix=f'relay{experiment}e{iteration}{letter}'
            assert prefix not in ARMS and ARMS[host]['STAGE']==4 and ARMS[host]['STAGE_AT']==48
            ARMS[prefix]=dict(ARMS[host],THIRD=f'{source}/player-{iteration}.bin',
                              LATER=f'{source}/partner-{iteration}.bin')


# Test whether using a blind pile ahead of a sole available match needs
# to be extended to cases with an extra ready triple or to a full tray.
for letter,host in [('p','planf1e14p500r0'),('q','planf1e14p800r0'),('f','bothFd48'),
                    ('r','bothRd48'),('w','planr1e14p1500r0')]:
    for ready in (0,7):
        for flags in (15,79):
            for trigger in (3,4,5):
                for tight in (0,1):
                    key=f'only{letter}{ready}f{flags}b{trigger}t{tight}'
                    assert key not in ARMS
                    x=dict(ARMS[host],RESERVE_READY=ready,RESERVE_FLAGS=flags,DRAW_FROM=trigger)
                    if not tight:
                        for field in 'TIGHT TIGHT_FLAGS TIGHT_MARGIN COMPLETE MAINTAIN PROLONG'.split():
                            x.pop(field)
                    ARMS[key]=x


# Intervene only when there is no surplus recognized copy in one or
# both complete groups. Also test limiting changes to a five-card tray.
for letter,host in [('p','planf1e14p500r0'),('f','bothFd48'),('r','bothRd48'),
                    ('w','planr1e14p1500r0'),('a','relay2e500p'),('b','relay2e2000p')]:
    assert ARMS[host]['RESERVE_READY']==7
    for mask in range(16):
        for trigger in (3,4):
            key=f'exact{letter}{mask}b{trigger}'
            assert key not in ARMS
            ARMS[key]=dict(ARMS[host],RESERVE_DISTINCT=mask,DRAW_FROM=trigger)


# Leave an immediate hit available while completing another held group.
for ident,host in [('p','planf1e14p500r0'),('a','relay2e500p'),('b','relay3e3000p'),
                   ('s','relay4e3000p'),('f','bothFd48')]:
    assert ARMS[host]['COMPLETE']==1
    for mask in range(64):
        if mask and not (mask&3):continue
        key=f'defer{ident}{mask}'
        assert key not in ARMS
        ARMS[key]=dict(ARMS[host],DEFER=mask)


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
