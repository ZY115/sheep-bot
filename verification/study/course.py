"""P4 prior on winning courses. All original simulation budgets are retained."""
import argparse
from build import edit
from rootstudy import setup as instrument


def setup(folder):
    instrument(folder)
    src=folder/'race.cpp'
    tree=folder/'tree.hpp'
    driver=folder/'driver.hpp'
    edit(tree,'#include "phase.hpp"','#include "phase.hpp"\n#include "course.hpp"')
    anchor='  roots::Tickets tickets(c,can,road!=nullptr,paired,bud.threads);'
    edit(tree,anchor,anchor+'\n  course::Pool priorDraws(bud.seed,road!=nullptr,bud.threads);')
    edit(tree,'sim.salt = r.next(); study::sample(sim);',
         'sim.salt = r.next(); priorDraws.sample(table[w],sim,k); study::sample(sim);')
    anchor='study::plan(result,round); roots::log->end(result);'
    edit(src,anchor,'''if(roots::logging)course::log->flush(int(v.past.size()),round,roots::log->at[round].hash);
    '''+anchor)
    edit(driver,'    roots::Log trace;roots::log=&trace;', '''    course::Log draws;course::log=&draws;
    if(roots::logging)draws.open((out/std::to_string(i)).string());
    roots::Log trace;roots::log=&trace;''')
    edit(driver,'    trace.close();roots::log=nullptr;', '''    trace.close();roots::log=nullptr;
    if(roots::logging)draws.close();
    course::log=nullptr;''')


ARMS=dict(normal=(0,640,0),guided=(100,640,0),blend=(35,640,0),late=(50,115,2))


def execute(tag,build,arms,jobs,follow=None,smoke=False):
    from run import run,indexed,BASE,pair,CASES
    from rootbench import same,reference
    ref=indexed(BASE/'dev-stock/games.csv')
    if follow:reference(BASE/follow)
    for name in arms:
        rate,cap,slot=ARMS[name]
        settings=dict(STUDY_ROUTE=rate,STUDY_ROUTE_LIMIT=cap,STUDY_ROUTE_SLOT=slot)
        if follow:settings.update(STUDY_FOLLOW=(BASE/follow).as_posix())
        data=run(tag+name,variant='course',build=build,jobs=jobs,ids=CASES if smoke else None,
                 STUDY_ROOT=0,STUDY_AUDIT=1,**settings)
        if name=='normal':same(ref,data)
        if follow:same(indexed(BASE/follow/'games.csv'),data,True)
        elif not smoke:print(pair(ref,data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--build',default='v35')
    p.add_argument('--follow')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    execute(a.tag,a.build,a.arms,a.jobs,a.follow,a.smoke)
