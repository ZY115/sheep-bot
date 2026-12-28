"""Fast exploratory paired panels; never used on sequestered confirmation sets.

Only the stateless paired network may share results for identical visible
inputs on the same deal. The executable retains its own publicTrail, so even
identical proposals must be requested separately in each player's process.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from time import perf_counter
import json,sys,csv,subprocess,shlex
from pathlib import Path
from foundation import WORK,ROOT,JOBS,SETS,FLAGS,paired,plan48,sha,rows
import match


def observation(s):
    return (tuple((v.x,v.y,v.z,v.kind,v.pile,v.lit) for v in s.tiles),tuple(s.past),tuple(s.bar),
            s.kinds,tuple(s.cleared),tuple(s.out),s.hidden,s.moves,s.shuffles,s.undos,
            s.mixed,s.last,s.last_kind,s.held,tuple(s.fog),tuple(s.mind))


def initialize(batch):
    global list_of_players,cache,sizes
    cache={}
    sizes=[0,0]
    list_of_players=[]
    for i,cfg in enumerate(batch):
        match.initialize(cfg)
        if hasattr(match.policy,'voters'):
            engine=match.policy.voters
            def cached(s,stock,order,first,protect,engine=engine,cfg=cfg):
                k=('joint',cfg.library,cfg.weights,cfg.worlds,observation(s),frozenset(stock),
                   tuple(order),first,protect)
                sizes[0]+=1
                sizes[1]+=k in cache
                if k not in cache:
                    cache[k]=engine_estimates[id(engine)](s,stock,order,first,protect)
                return cache[k]
            engine_estimates[id(engine)]=engine.estimate
            engine.estimate=cached
        list_of_players.append((cfg,match.policy,match.longer,match.probes))
    cache.clear()


engine_estimates={}


def play(row):
    cache.clear()
    sizes[:]=[0,0]
    res=[]
    for match.config,match.policy,match.longer,match.probes in list_of_players:
        res.append(match.episode(row))
    return res,sizes.copy()


def validate(batch):
    assert sys.platform=='win32' and __debug__
    assert sha(paired.EXE)==paired.MODEL and paired.SIMS==240
    plan48.sources()
    assert 1<=len(batch)<=16 and len({c.name for c in batch})==len(batch)
    assert len({(c.dataset,c.count)for c in batch})==1
    weights={}
    for c in batch:
        assert c.name.isalnum() and c.dataset in ('pilot','select')
        assert c.count is None or c.dataset=='pilot'
        assert c.mode not in ('bare','shadow')
        assert c.inventory=='none' or set(c.inventory)<=set('MUS')
        for library,model in [(c.library,c.weights),(c.posterior,c.face),(c.actor_lib if c.actor else None,c.actor)]:
            if library:assert weights.setdefault(library,model)==model


def main(batch):
    validate(batch)
    start=perf_counter()
    name=batch[0].dataset
    path=WORK/name
    games=rows(path)
    assert len(games)==SETS[name][1]
    games=games[:batch[0].count]
    assert games
    scores=[0 for _ in batch]
    fp=[match.fingerprints(c) for c in batch]
    dest=[WORK/'trials'/c.name for c in batch]
    assert not any(t.exists() for t in dest)
    meta=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              backend=paired.MODEL,policy=plan48.LOCK,rollouts=paired.SIMS,threads=1,jobs=JOBS,millis=0,
              compiler='Zig 0.15.2',flags=FLAGS,python=sys.version.split()[0],manifest=sha(path/'manifest.csv'),
              panel=[v.name for v in batch],panel_code=sha(Path(__file__)))
    requests=hits=0
    with ExitStack() as stack,ProcessPoolExecutor(JOBS,initializer=initialize,initargs=(batch,)) as pool:
        files=[];writers=[]
        for i,t in enumerate(dest):
            t.mkdir(parents=True)
            info=dict(meta,args=vars(batch[i]),files=fp[i])
            (t/'meta.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n',newline='\n')
            files.append(stack.enter_context((t/'games.csv').open('x',newline='')))
        for j,(rs,(m,k)) in enumerate(pool.map(play,games),1):
            requests+=m;hits+=k
            for i,r in enumerate(rs):
                if j==1:
                    w=csv.DictWriter(files[i],fieldnames=list(r),lineterminator='\n');w.writeheader()
                    writers.append(w)
                writers[i].writerow(r)
                scores[i]+=r['win']
            if j%160==0:
                for f in files:f.flush()
                print(j,scores,'shared',round(hits/max(requests,1),3),round(perf_counter()-start,1),flush=True)
    assert j==len(games) and fp==[match.fingerprints(c) for c in batch]
    for c,t,w in zip(batch,dest,scores):
        print(c.name,'complete',w,j,sha(t/'games.csv'),flush=True)


if __name__=='__main__':
    main([match.parse(shlex.split(arg))for arg in sys.argv[1:]])
