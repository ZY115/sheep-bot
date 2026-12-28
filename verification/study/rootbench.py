"""P1. Paired whole games and separately labelled public-prefix replays."""
import argparse
import os
from pathlib import Path
from run import indexed, BASE, run, rows, pair, CASES, summary, sha


def reference(base):
    orig=indexed(base/'games.csv')
    for i,r in orig.items():
        taps=rows(base/f'{i}.taps.csv')
        assert len(taps)==int(r['steps'])
        s=''.join(f"{int(t['after'])} {int(t['tile'])}\n" for t in taps)
        (base/f'{i}.public.csv').write_text(s)


def same(a,b,force=False):
    keys=['win','path','looks','steps']
    if not force:keys+=['review','change','visits_incl_review','blocked','guard']
    for i,r in b.items():
        for k in keys:
            assert a[i][k]==r[k],(i,k,a[i][k],r[k])


def exercise(build,tag,arms,jobs,millis=0,follow=None,audit=True,ids=None,**options):
    if follow:
        assert audit and not millis
        reference(BASE/follow)
        options.update(STUDY_FOLLOW=(BASE/follow).as_posix())
    base=None
    for label in arms:
        target=tag+label
        data=run(target,variant='roots',build=build,jobs=jobs,ids=ids,MILLIS=millis,
                 STUDY_ROOT='ABCD'.index(label),STUDY_AUDIT=int(audit),**options)
        if follow:same(indexed(BASE/follow/'games.csv'),data,True)
        elif not millis and not options and label=='A':same(indexed(BASE/'dev-stock/games.csv'),data)
        if base is not None and not follow:print(pair(base,data),flush=True)
        else:base=data


def frames(build,tag,arms='ABCD'):
    from prefix import solver, Pipe, load_start, focus
    exe=BASE/build/'audit.exe'
    output=BASE/tag
    output.mkdir(parents=True,exist_ok=False)
    print('audit',sha(exe),flush=True)
    for arm in arms:
        os.environ['STUDY_ROOT']=str('ABCD'.index(arm))
        for variant in ['situation','corrected']:
            v=load_start(variant)
            prefix=output/(variant+'-'+arm)
            os.environ['STUDY_FILE']=str(prefix)
            with Pipe(exe,solver.NET) as pipe:
                ans=solver.decide(v,seconds=0,threads=1,rollouts=240,seed=157,most=12,session=pipe)
            os.environ.pop('STUDY_FILE')
            rs=rows(str(prefix)+'.roots.csv')
            print(arm,variant,'line',ans.line,'left',ans.left,'runs',sum(int(r['runs']) for r in rs))
            for r in sorted(rs,key=lambda r:int(r['rank'])):
                print(*(r[x] for x in ['tile','x','y','kind','rank','reason','prior','reserved','runs','win','value','paired']))
        with Pipe(exe,solver.NET) as pipe:
            focus(pipe)
    os.environ.pop('STUDY_ROOT')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('arms',nargs='?',default='ABCD')
    cli.add_argument('--build',default='v30')
    cli.add_argument('--frames',action='store_true')
    cli.add_argument('--jobs',type=int,default=16)
    cli.add_argument('--millis',type=int,default=0)
    cli.add_argument('--follow')
    cli.add_argument('--no-log',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    o=cli.parse_args()
    if o.frames:frames(o.build,o.tag,o.arms)
    else:exercise(o.build,o.tag,o.arms,o.jobs,o.millis,o.follow,not o.no_log,CASES if o.smoke else None)
