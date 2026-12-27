"""P2: total prior, support for tower height, negative evidence, warm memory."""
import argparse
from build import edit
from rootstudy import setup as instrument


def setup(folder):
    instrument(folder)
    src,driver=folder/'race.cpp',folder/'driver.hpp'
    h=folder/'guess.hpp'
    edit(src,'#include "roots.hpp"','#include "roots.hpp"\n#include "heights.hpp"')
    edit(src,'#include "policy.hpp"','#include "policy.hpp"\n#include "progress.hpp"')
    edit(src,'  std::vector<Tower> memory;','  Progress display;\n  std::vector<Tower> memory;')
    edit(src,'    Muse muse(v,budget.seed,budget.threads,&memory,law);','''    heights::warm=false;
    if(!heights::reuse)memory.clear();
    Muse muse(v,budget.seed,budget.threads,&memory,law);''')
    edit(src,'    return result;','''    if(!round&&roots::logging)heights::record->measure(v,display,result,muse);
    return result;''')
    edit(driver,'    roots::Log trace;roots::log=&trace;', '''    heights::Record stages;heights::record=&stages;
    if(roots::logging)stages.open((out/std::to_string(i)).string());
    roots::Log trace;roots::log=&trace;''')
    edit(driver,'    trace.close();roots::log=nullptr;', '''    if(roots::logging)stages.close();
    heights::record=nullptr;
    trace.close();roots::log=nullptr;''')

    # Do not move the skew-detection threshold when testing the total prior.
    edit(h,'double usual = TYPICAL, spread = SIGMA;', 'double usual = TYPICAL, spread = heights::sigma;')
    edit(h,'spread=SIGMA;', 'spread=heights::sigma;')
    edit(h,'w * 3 + tail + 1', 'w * (2*heights::radius+1) + tail + heights::radius')
    edit(h,'slot(Tower::HIGH + 1, -1,', 'slot(Tower::HIGH + 1, -heights::radius,')
    edit(h,'for (int tail = -1; tail <= 1;', 'for (int tail = -heights::radius; tail <= heights::radius;')
    edit(h,'std::abs(t.tail) <= 1', 'std::abs(t.tail) <= heights::radius')
    edit(h,'settle(t, r, trust, 3, [](Tower& q, int e) { q.tail = e - 1;',
         'settle(t, r, trust, 2*heights::radius+1, [](Tower& q, int e) { q.tail = e - heights::radius;')
    # Same initialization and one RNG call per proposal as baseline. A remote
    # height should require more support than the original two adjacent ones.
    edit(h,'if (t.tail) sum -= t.tail > 0 ? 1.5 : 3;',
         'if (t.tail) sum -= (t.tail > 0 ? 1.5 : 3) + (std::abs(t.tail)-1)*.7;')
    edit(h,'  const bool warm = matching >= CROWD / 2;', '''  const bool warm = matching >= CROWD / 2;
  heights::warm=warm;''')
    edit(h,'        worth[size_t(odd)][k][c] =', '''        if(heights::floor){
          const int last=w+TOWER+tail-((TOWER+tail-1-odd)&1);
          // Three sightings two levels apart identify a recurring shaft. A
          // definite empty location below it is soft evidence of its end.
          for(int l=w+11+odd;l<=levels;l+=2){
            if(!((got[l].r[k]&got[l-2].r[k]&got[l-4].r[k])>>c&1))continue;
            if(l>last)sum-=2;
            if(none[std::min(l+2,levels)].r[k]>>c&1)
              sum+=l==last?1.5f:l<last?-2.f:0.f;
          }
        }
        worth[size_t(odd)][k][c] =''')


ARMS=dict(original={},broad={'SIGMA':60},deeper={'RANGE':3},evidence={'RANGE':3,'FLOOR':1},
          anchored={'FLOOR':1},cold={'REUSE':0},shorter={'RANGE':5,'FLOOR':1})


def execute(tag,build,arms,jobs,follow=None,smoke=False):
    from run import run,indexed,BASE,pair,CASES
    from rootbench import same,reference
    ref=indexed(BASE/'dev-stock/games.csv')
    if follow:reference(BASE/follow)
    for name in arms:
        settings={'STUDY_'+k:v for k,v in ARMS[name].items()}
        if follow:settings.update(STUDY_FOLLOW=(BASE/follow).as_posix())
        data=run(tag+name,variant='priors',build=build,jobs=jobs,ids=CASES if smoke else None,
                 STUDY_ROOT=0,STUDY_AUDIT=1,**settings)
        if name=='original':same(ref,data)
        if follow:same(indexed(BASE/follow/'games.csv'),data,True)
        elif not smoke:print(pair(ref,data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--build',default='v32')
    p.add_argument('--follow')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    execute(a.tag,a.build,a.arms,a.jobs,a.follow,a.smoke)
