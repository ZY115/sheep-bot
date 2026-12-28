"""Isolate the dark tiles missing from the public observation before step 157.
Every variant is assembled exclusively from the two archived public views.
"""
from dataclasses import replace
import os
from prefix import load_start, solver, Pipe
from run import BASE, rows, sha
from record import write


def combine(insert,identify):
    v=load_start('situation')
    correct=load_start('corrected')
    unknown=next(t for t in v.tiles if (t.x,t.y)==(0,48))
    seen=next(t for t in correct.tiles if (t.x,t.y)==(0,48))
    tiles=list(correct.tiles) if insert else list(v.tiles)
    for i,t in enumerate(tiles):
        if (t.x,t.y)==(0,48):
            tiles[i]=replace(t,kind=(seen if identify else unknown).kind)
    return replace(v,tiles=tiles)


def investigate(build,tag):
    exe=BASE/build/'audit.exe'
    output=BASE/tag
    output.mkdir(parents=True,exist_ok=False)
    all_rows=[]
    for insert,identify in [(0,0),(1,0),(0,1),(1,1)]:
        v=combine(insert,identify)
        if insert==identify:assert v==load_start('corrected' if insert else 'situation')
        for k,arm in enumerate('ABCD'):
            name=output/f'frame{insert}{identify}{arm}'
            os.environ['STUDY_ROOT']=str(k)
            os.environ['STUDY_FILE']=str(name)
            with Pipe(exe,solver.NET) as pipe:
                ans=solver.decide(v,seconds=0,threads=1,rollouts=240,seed=157,most=12,session=pipe)
            os.environ.pop('STUDY_FILE')
            os.environ.pop('STUDY_ROOT')
            data=rows(str(name)+'.roots.csv')
            top=data[0]
            result=dict(extra_52=insert,kind_48=identify,arm=arm,shown=ans.left,
                        **{key:top[key] for key in ('view','seed','mean','top','ahead','guard','final','paired')})
            valid={(0,64,4),(48,56,4),(0,56,10),(0,28,10)}
            def ok(r):return tuple(int(r[j]) for j in ('x','y','kind')) in valid
            result.update(kept=sum(int(r['keep']) for r in data if ok(r)),total=sum(int(r['runs']) for r in data),
                          safe_runs=sum(int(r['runs']) for r in data if ok(r)),safe=int(any(ok(r) and r['tile']==top['final'] for r in data)))
            all_rows.append(result)
            print(insert,identify,arm,top['mean'],top['top'],top['guard'],result['safe_runs'],result['safe'],flush=True)
    write(output/'results.csv',all_rows)
    print(sha(exe))

if __name__=='__main__':
    import sys
    investigate(*sys.argv[1:])
