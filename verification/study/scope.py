"""Observe the value of one extra recognized quadrant on identical deals.

An observation study, kept separate from v1 blind results. The client only
gets the resulting visible input. The renderer must still be tested separately.
"""
import argparse
import json
from run import BASE,run,summary,indexed,pair
from rounds import ARMS,by_group


def execute(a):
    teacher='vs16000n3'
    ref=None
    for code in a.quadrants:
        compare=None
        for key in a.arms:
            knobs=ARMS[key]
            settings={('' if k in ('GUARD','LATE','SIMS','HARD','MOST') else 'STUDY_')+k:v
                      for k,v in knobs.items()}
            tag=a.out+'/'+key+'qtr'+str(code)
            d=run(tag,a.dataset,'scope',jobs=a.jobs,build=a.build,STUDY_QUADRANTS=code,**settings)
            if code==0 and key==teacher and a.dataset=='pilot':
                base=indexed(BASE/'pilot24/vs16000n3/games.csv')
                assert d.keys()==base.keys()
                assert all(d[i][k]==base[i][k] for i in d for k in ('n','win','steps','path'))
            if not ref:ref=d
            if not compare:compare=d
            marks=dict(arm=tag,scope=code,summary=summary(d),groups=by_group(a.dataset,d),
                       first=pair(ref,d),same_scope=pair(compare,d))
            (BASE/tag/'stats.json').write_text(json.dumps(marks,indent=2)+'\n')
            print(marks,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('arms',nargs='+',choices=ARMS.keys())
    p.add_argument('--quadrants',type=int,nargs='+',choices=range(17),default=[0,15])
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--dataset',choices=('dev','pilot'),default='dev')
    p.add_argument('--build',default='v36')
    execute(p.parse_args())
