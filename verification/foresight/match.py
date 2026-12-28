"""Matched offline trials. The player never receives the Board, seed, deck ID or layout label."""
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import csv
from hashlib import sha256
import json
import subprocess
import sys
from foundation import HERE,ROOT,WORK,SETS,FLAGS,JOBS,rows,board,paired,plan48,sha,solver
import control
import conditions
import shield
from control import M,U,S,R,CODES,STOP


def initialize(cfg):
    global config,policy,longer,probes
    paired.initialize()
    config=cfg
    longer=None
    probes=None
    if getattr(cfg,"posterior",None):
        from faceprobe import Controller
        probes=Controller(cfg)
    if cfg.deeper:
        from defer import Alternative
        longer=Alternative(cfg)
    if cfg.mode in ('full','items','protected','basic','tactic','open','shadow'):
        from strategy import Player
        policy=Player(cfg)
    elif cfg.mode in ('mirror','forecast','forecastitems','forecastbase'):
        if cfg.library.startswith('duel'):
            from duelist import Player
        else:
            from analog import Player
        policy=Player(cfg)
    else:policy=control
    if getattr(cfg,"actor",None):
        from blend import Blend
        policy=Blend(cfg,policy)


def apply_item(b,item):
    if item!=M or len(b.tray)==6:
        b.item(item)
        return
    # Same left-three rule as fakegame.use_move_out, with at least three cards.
    assert M not in b.used and 3<=len(b.tray)<6 and all(not p for p in b.aside)
    for stack,i in zip(b.aside,b.tray[:3]):
        stack.append(i)
    b.tray=b.tray[3:]
    b.last=b.held=None
    b.used.append(M)
    b.path.append(M)
    b.mind=[]


@lru_cache(maxsize=8)
def edge_model(name,rule):
    from pile_count import Estimate
    return Estimate(name,rule)


def episode(row):
    b=board(row,config.dataset)
    conditions.initialize(b,config)
    log=Counter()
    changes=[]
    items=[]
    first=-1
    inventory={v for v in (M,U,S) if CODES[v] in config.inventory}
    with paired.Process() as child:
        solver.warm(child)
        while b.remaining():
            b.check()
            log['calls']+=1
            assert log['calls']<=b.n+24
            s,ids=b.observe() if config.mask=='default' else conditions.observe(b,config.mask)
            if config.edge:
                assert config.mask in ('binary','limited')
                s=edge_model(config.edge,config.edge_rule).correct(s)
            stock=inventory-set(b.used)
            if config.revival and R not in b.used:stock.add(R)
            terminal=shield.terminal if config.shield else control.proof
            if (config.guard or config.tight or config.shield) and terminal(s,stock):
                log['proven']+=1
                log['entry_stop']+=1
                if len(s.bar)==5:log['five_stop']+=1
                if len(s.bar)==6 and first<0:first=b.steps
                break
            if config.mode=='bare':
                a,base=control.bare(s,child,b.steps)
            else:
                a,base=control.proposal(s,stock,list(b.used),b.steps,child,config.mixed,config.shelf,config.undo_flow)
            b.mind=a.mind
            if not a.options and first<0:first=b.steps
            if len(s.bar)==5 and base.item is None:
                log['proposed_six']+=control.six_distinct(s,base.pick)
            anchor=control.advance_m(s,stock,a,base,config.anchor) if config.anchor else base
            chosen=policy.choose(config,s,stock,list(b.used),b.steps,a,anchor,log)
            chosen=control.timing(config,s,stock,a,chosen,log)
            if probes:
                chosen=probes.choose(config,s,stock,a,chosen,log)
            if longer:
                chosen=longer.choose(config,s,stock,a,base,chosen,log)
            chosen,block=shield.amend(s,stock,a,chosen,config.shield)
            if block:log['amend_'+block]+=1
            if config.shadow_policy:
                chosen=base if config.shadow_policy=='carry' else control.advance_m(s,stock,a,base,5)
                log.pop('pending',None);log.pop('once',None)
            item,pick=chosen
            if chosen!=base:
                changes.append(f'{b.steps}.{len(s.bar)}.{CODES[base.item]}{CODES[item]}')
            if item==STOP:break
            if not item:
                assert pick is not None
                force_one=bool(log.pop('once',0))
                line=a.line if chosen==base and not force_one else [pick]
                assert line and line[0]==pick
                if len(s.bar)==5:
                    log['chose_six']+=control.six_distinct(s,pick)
                    if not stock&{U,M,R}:
                        log['trap_pick']+=control.six_distinct(s,pick)
                if len(s.bar)==5 and control.forced(s):
                    log['forced_pick']+=1
                    if control.proof(s,stock):log['dead_pick']+=1
                if config.tight or config.shield:line=control.safe_prefix(s,line)
                for offset,tile in enumerate(line):
                    if tile>=len(ids):
                        assert offset
                        break
                    assert offset or tile<0 or tile!=s.held
                    if offset and len(b.tray)>=5:
                        # Judge-only audit. The policy may ask for a fresh observation
                        # before entering the danger zone, never for tomorrow's faces.
                        if config.guard:
                            log['rescan']+=1
                            break
                        # Reading another observation here would change label assignment.
                        log['tight_batch']+=1
                    b.take(b.resolve(tile,ids))
                    # Judge-side audit on every tap, including batched ones.
                    # Only colors already in the tray are counted here.
                    if len(b.tray)==6 and len({b.colors[i] for i in b.tray})==6:
                        log['six_total']+=1
                        if not stock&{M,R} and (U not in stock or b.last is None):
                            log['no_return']+=1
                continue
            assert item in stock and (item!=U or s.last>=0)
            if item==R:
                assert not (stock-{R}-({U} if s.last<0 else set()))
                assert control.jammed(s) and 0<=pick<len(ids) and s.tiles[pick].x<1000
                b.take(b.resolve(pick,ids),seventh=True)
            items.append(f'{b.steps}.{len(s.bar)}.{CODES[item]}.{sum(b.cleared.values())//3}')
            apply_item(b,item)
    b.check()
    remaining=b.remaining()
    return dict(case=row['case'],group=row['group'],n=b.n,win=int(not remaining),left=remaining,steps=b.steps,
                requests=log['calls'],first=first,order=''.join(CODES[x] for x in b.used),
                roots=log['roots'],joint=log['joint'],arms=log['arms'],delay=log['delay'],probe=log['probe'],
                early=log['early'],proven=log['proven'],dead=log['dead_pick'],forced=log['forced_pick'],items=' '.join(items),edits=' '.join(changes),
                tight_batch=log['tight_batch'],rescan=log['rescan'],entry_stop=log['entry_stop'],
                alternative_pair=log['amend_pair'],alternative_back=log['amend_back'],
                alternative_move=log['amend_move'],alternative_mix=log['amend_mix'],
                later=log['later'],checked=log['checked'],advantage=log['advantage'],
                no_return=log['no_return'],six_total=log['six_total'],
                proposed_six=log['proposed_six'],chose_six=log['chose_six'],trap_pick=log['trap_pick'],
                timing=log['timing'],face_roots=log['face_roots'],face_arms=log['face_arms'],face_edits=log['face_edits'],
                deferred=log['deferred'],returned=log['returned'],follow=log['follow'],
                miss_back=log['miss_back'],face_pmax=log['face_pmax'],
                policy_calls=log['policy_calls'],policy_actions=log['policy_actions'],policy_both=log['policy_both'],
                policy_changes=log['policy_changes'],policy_resources=log['policy_resources'],policy_late=log['policy_late'],
                five_stop=log['five_stop'],path=sha256(json.dumps(b.path).encode()).hexdigest())


def fingerprints(cfg):
    paths=[ROOT/'plan48/inventory.py',ROOT/'plan48/terminal.py',ROOT/'lifeline.py',
           ROOT/'verification/items/paired.py',ROOT/'verification/items/table.py',ROOT/'solver/net.bin',
           ROOT/'solver/__init__.py',ROOT/'verification/study/visibility.py',ROOT/'verification/joint/bridge.py',
           ROOT/'verification/joint/joint_data.py',HERE/'foundation.py',HERE/'control.py',HERE/'shelf.py',HERE/'shield.py',HERE/'conditions.py',Path(__file__)]
    if cfg.mode in ('full','items','protected','basic','tactic','open','shadow'):
        from predict import load_path
        paths.extend([HERE/'strategy.py',HERE/'predict.py',ROOT/'verification/joint/incomplete.py',
                      load_path(cfg.weights),WORK/(cfg.library+'.dll')])
    if cfg.mode in ('mirror','forecast','forecastitems','forecastbase'):
        from predict import load_path
        paths.extend([HERE/'strategy.py',HERE/'predict.py',HERE/'duelist.py',HERE/'analog.py',ROOT/'verification/joint/incomplete.py',
                      WORK/(cfg.library+'.dll'),*(load_path(k) for k in cfg.weights.split('+'))])
    if cfg.library.startswith(('duelwide','duelwindow','duelrelay','duelplus')):
        from predict import load_path
        for w in cfg.weights.split('+'):
            data=load_path(w).parent/'fit.json'
            spec=json.loads(data.read_text())['projection']
            paths.extend([data,load_path(spec.get('actor') or spec['face'])])
    if getattr(cfg,"actor",None):
        from predict import load_path
        model=load_path(cfg.actor)
        paths.extend([HERE/'blend.py',HERE/'swift.py',HERE/'strategy.py',HERE/'predict.py',
                      ROOT/'verification/joint/incomplete.py',WORK/(cfg.actor_lib+'.dll'),model,model.parent/'fit.json'])
    if getattr(cfg,'edge',None):
        from pile_count import lookup
        paths.extend([HERE/'pile_count.py',lookup(cfg.edge)])
    if cfg.deeper:paths.extend([HERE/'defer.py',WORK/(cfg.deeper+'.dll')])
    if cfg.posterior:
        from predict import load_path
        paths.extend([HERE/'faceprobe.py',HERE/'predict.py',ROOT/'verification/joint/incomplete.py',
                      WORK/(cfg.posterior+'.dll'),load_path(cfg.face)])
    return {path.relative_to(ROOT).as_posix():sha(path) for path in paths}


def run(cfg):
    assert sys.platform=='win32' and __debug__ and cfg.name.isalnum()
    assert sha(paired.EXE)==paired.MODEL and paired.SIMS==240
    if cfg.mode=='bare':
        assert cfg.inventory=='none' and not any((cfg.revival,cfg.guard,cfg.tight,cfg.shield,cfg.mixed,cfg.anchor,cfg.posterior,cfg.deeper,cfg.actor))
    if cfg.inventory!='none':assert set(cfg.inventory)<=set('MUS')
    plan48.sources()
    folder=WORK/cfg.dataset
    batch=rows(folder)
    assert len(batch)==SETS[cfg.dataset][1] and (cfg.count is None or cfg.dataset=='pilot')
    batch=batch[:cfg.count]
    if cfg.dataset in ('test','second'):raise ValueError('freeze before confirmation')
    dest=WORK/'trials'/cfg.name
    dest.mkdir(parents=True)
    meta=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              args=vars(cfg),manifest=sha(folder/'manifest.csv'),files=fingerprints(cfg),
              backend=paired.MODEL,policy=plan48.LOCK,rollouts=paired.SIMS,threads=1,jobs=JOBS,millis=0,
              compiler='Zig 0.15.2',flags=FLAGS,python=sys.version.split()[0])
    (dest/'meta.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    start=perf_counter()
    wins=0
    with ProcessPoolExecutor(JOBS,initializer=initialize,initargs=(cfg,)) as pool,(dest/'games.csv').open('x',newline='') as f:
        for n,r in enumerate(pool.map(episode,batch),1):
            if n==1:
                writer=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)
            wins+=r['win']
            if n%160==0:
                f.flush()
                print(cfg.name,n,wins,round(perf_counter()-start,1),flush=True)
    assert n==len(batch) and fingerprints(cfg)==meta['files']
    print(cfg.name,'complete',wins,n,sha(dest/'games.csv'),flush=True)


def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('mode')
    p.add_argument('--dataset',choices=SETS,default='pilot')
    p.add_argument('--revival',action='store_true')
    p.add_argument('--mixed',action='store_true')
    p.add_argument('--guard',action='store_true')
    p.add_argument('--tight',action='store_true')
    p.add_argument('--shield',type=int,default=0,choices=range(4))
    p.add_argument('--shelf',action='store_true')
    p.add_argument('--undo-flow',action='store_true')
    p.add_argument('--count',type=int)
    p.add_argument('--inventory',default='MUS')
    p.add_argument('--priority',type=int,choices=(0,3,4,5,6),default=0)
    p.add_argument('--close',type=int,choices=(0,1,2),default=0)
    p.add_argument('--anchor',type=int,choices=(0,3,4,5,6),default=0)
    p.add_argument('--shadow-policy',choices=('carry','move5'))
    from faceprobe import options as probe_options
    probe_options(p)
    from strategy import arguments
    arguments(p)
    from analog import options
    options(p)
    import blend
    blend.options(p)
    conditions.options(p)
    p.add_argument('--edge')
    p.add_argument('--edge-rule',choices=('mode','median','mean','constant'),default='median')
    import defer
    defer.options(p)
    cfg=p.parse_args(argv)
    if cfg.mode=='mixed':cfg.mixed=True
    return cfg


if __name__=='__main__':
    run(parse())
