"""Targeted ablations for the study build only."""
from build import edit


def tune(folder):
    tree=folder/'tree.hpp'
    src=folder/'race.cpp'
    edit(tree, '#include "phase.hpp"', '''#include "phase.hpp"
#include "finish.hpp"
#include "variants.hpp"''')
    edit(tree, 'if (bud.adapt & BELIEF) bud.ruled = .66;',
         'if (bud.adapt & BELIEF) bud.ruled = variations::ruled;')
    edit(tree, 'const Policy p = policyFor(bud);',
         '''variations::configure(bud);
  const Policy p = policyFor(bud);''')
    edit(tree, 'if (!clear && (bud.adapt & (RISK | INFO))) probe',
         'if (variations::probe && !clear && (bud.adapt & (RISK | INFO))) probe')
    edit(tree, '.70 * sigmoid(y[1]) + .30 * sure',
         'variations::survival * sigmoid(y[1]) + variations::victory * sure')
    edit(tree,'  else a.line = ahead(gs, table, a.c[0], types, p, net, bud, road);',
         '''  else {
    const int alt = a.left<=variations::cutoff && road.path.empty() ?
      compareFinishes(a.c,table,p,bud,variations::draws,variations::nodes,
                      variations::top,variations::threshold) : -1;
    if(alt>=0){
      std::rotate(a.c.begin(),a.c.begin()+alt,a.c.begin()+alt+1);
      a.line={a.c.front().tile};
    }else a.line = ahead(gs,table,a.c[0],types,p,net,bud,road);
  }''')
    edit(src,'const int guesses=round ? 64 : 32;',
         'const int guesses=(round?2:1)*variations::guesses;')
    edit(src,'if(mode && ((triple', 'if(variations::review && mode && ((triple')
    edit(tree,'const int a = tree.start(can[size_t(k) % many]);',
         '''int a=-1;
    if(variations::quota && paired && k<variations::quota*int(c.size()))a=k%int(c.size());
    if(a<0)a=tree.start(can[size_t(k) % many]);''')
    edit(tree,'const bool paired = (bud.adapt & RISK)', 'const bool paired = variations::paired && (bud.adapt & RISK)')
    edit(tree,'if (bud.afterItem) net=nullptr;', 'if (bud.afterItem || variations::rollout) net=nullptr;')


def guided(folder):
    tree=folder/'tree.hpp'
    edit(tree,'#include "variants.hpp"','#include "variants.hpp"\n#include "gpu/guide.hpp"')
    edit(tree,'  if (c.empty() || bud.rollouts <= 0) return c;',
         '  if (c.empty() || bud.rollouts <= 0) return c;')
    edit(tree,'  const Policy p = policyFor(bud);\n  // 第一次只改',
         '''  const Policy p = policyFor(bud);
  if(lane::config.mode==1 && std::any_of(gs.front().s.type.begin(),gs.front().s.type.end(),
        [](int t){return t==UNKNOWN;}) && lane::direct(gs,types,p,bud,a.c,lane::config)){
    a.line={a.c.front().tile};
    return a;
  }
  // 第一次只改''')
    edit(tree,'  std::stable_sort(c.begin(), c.end(), [](auto& x, auto& y) { return x.prior > y.prior; }); if (int(c.size())',
         '''  if(!clear && lane::config.mode>=2)lane::priors(gs,types,p,bud,c,lane::config);
  std::stable_sort(c.begin(), c.end(), [](auto& x, auto& y) { return x.prior > y.prior; }); if (int(c.size())''')
    edit(folder/'race.cpp','#include "driver.hpp"','namespace { const bool loaded=(lane::config.configure(),true); }\n#include "driver.hpp"')
