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
    edit(folder/'race.cpp','study::begin(v,budget,round);','study::begin(v,budget,round);lane::bind(v);')
    edit(tree,'#include "variants.hpp"','#include "variants.hpp"\n#include "gpu/options.hpp"\n#include "branch.hpp"')
    edit(tree,'#include "branch.hpp"','#include "branch.hpp"\n#include "outcomes.hpp"')
    edit(tree,'#include "outcomes.hpp"','#include "outcomes.hpp"\n#include "halving.hpp"')
    edit(tree,'  auto once = [&](int id, int k) {',
         '''  halving::Pool halve(int(c.size()),bud.rollouts,paired&&nt==1&&!clear&&bud.blindMode);
  auto once = [&](int id, int k) {''')
    edit(tree,'    int a=-1;\n    if(variations::quota && paired',
         '''    int a=halve.next(tree,c,wins[size_t(id)]);
    if(a<0 && variations::quota && paired''')
    edit(tree,'      if(dry)sim.dryStep(pick);else sim.step(pick);',
         '''      const int openStart=sim.d.nopen-1;
      if(dry)sim.dryStep(pick);else sim.step(pick);
      if(outcomes::mode && enableEstimate && dry && pick>=0 && depth<=outcomes::layers &&
         openStart>=0 && sim.d.nopen>openStart && at->n.load(lax)>=outcomes::warm){
        if(uint64_t obs=outcomes::event(sim,openStart)){
          uint64_t tag=h+obs;
          if(tag)if(auto node=tb.make(tag)){enter(path,node);at=node;h=tag;}
        }
      }''')
    edit(tree,'  Tree tree(bud, c);','  Tree tree(bud, c); tree.enableEstimate=!clear;')
    edit(tree,'  struct Trail {','  bool enableEstimate=false;\n  struct Trail {')
    edit(tree,'    auto finish = [&](int i) {', '''    const bool guidedLeaf=enableEstimate && dry && lane::useLeaf(sim,bud,eye!=nullptr);
    const double weight=eye ? lane::config.blend : 1.;
    auto evaluate=[&](){
      const auto& guide=lane::config;
      if(guide.compact){
        auto e=guide.forecast.predict(sim);
        double aux=guide.head==1?e.progress:guide.head==2?e.shortTerm:e.longTerm;
        double score=guide.odds*e.win+(1-guide.odds)*aux;
        sure=e.win*weight+(1-weight)*sure;
        rest=score*weight+(1-weight)*rest;
        return;
      }
      double score=lane::predict(sim,guide.model);
      sure=score*weight+(1-weight)*sure;
      rest=score*weight+(1-weight)*rest;
    };
    auto finish = [&](int i) {
      if(guidedLeaf){
        if(weight<1. && eye){float y[Net::OUT];eye->look(sim);eye->value(sim,i,y);guess(y);}
        sim.dryStep(i);evaluate();return;
      }
      ''')
    edit(tree, 'at->grown.store(1, lax); if (!eye)',
         '''at->grown.store(1, lax);
        if(guidedLeaf && lane::config.leaf!=4 && weight>=1.){evaluate();goto done;}
        if (!eye)''')
    edit(tree, 'enter(path, tb.find(id[b])); guess(best); goto done;',
         '''enter(path, tb.find(id[b])); guess(best);
        if(guidedLeaf && lane::config.leaf!=4)evaluate();
        goto done;''')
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
  if(!clear)lane::look.apply(table,p,bud,c);
  if(!clear)branch::risk.apply(table,p,bud,c);
  std::stable_sort(c.begin(), c.end(), [](auto& x, auto& y) { return x.prior > y.prior; }); if (int(c.size())''')
    edit(folder/'race.cpp','#include "driver.hpp"','namespace { const bool loaded=(lane::config.configure(),lane::look.read(),branch::risk.read(),true); }\n#include "driver.hpp"')
