// Compare root actions on the same sampled worlds. Greedy continuations
// consume only the faces exposed in their own rollouts. Estimates in this
// file are relative action scores. A board-level test is still required.
#pragma once
#include "options.hpp"
#include "reweight.hpp"

namespace lane {
struct Compare {
  int worlds=0,layers=8,maximum=4,maps=8,condition=1;
  double distance=.02,threshold=.04,certainty=.89,variance=.25,utility=.77;
  void load(){
    const auto get=variations::get;
    worlds=get("STUDY_PLAN",0);layers=get("STUDY_PLIES",8);
    maximum=get("STUDY_FAN",4);maps=get("STUDY_MAPS",8);
    condition=get("STUDY_DISTRIBUTION",1);
    distance=.001*get("STUDY_PENALTY",20);threshold=.01*get("STUDY_FLOOR",4);
    certainty=.01*get("STUDY_CERTAINTY",89);
    variance=.01*get("STUDY_ERROR",25);utility=.01*get("STUDY_UTILITY",77);
    if(worlds&&(worlds<2||maps<1||layers<1||maximum<2||maximum>32||
        config.mode!=1||config.surface||!config.compact))
      throw std::runtime_error("invalid paired planning setup");
  }
  struct Future {
    double score=0,success=0;
  };
  Future estimate(const Sim& s,int left)const{
    if(!s.d.left)return s.d.slot?Future{}:Future{1.,1.};
    auto y=config.forecast.predict(s);
    // Normalize progress to the same reference length, including early
    // failure. No action gains by merely reaching the evaluation horizon.
    double progress=1.-s.d.left*(1.-y.progress)/left;
    return {utility*y.win+(1.-utility)*progress,y.win};
  }
  Future extend(Sim& s,int act,const Guess& g)const{
    const int base=s.d.left;
    for(int j=0;j<layers;++j){
      if(j>0)act=greedy(config.model,s,nullptr,config.relaxed,&g);
      if(act<0||!s.dryStep(act))return {(1.-utility)*(1.-double(s.d.left)/base),0.};
      if(s.done())break;
    }
    return estimate(s,base);
  }
  void plan(const std::vector<Guess>& gs,int kinds,const Policy& policy,
            const Budget& budget,std::vector<Candidate>& c)const{
    if(!worlds||c.size()<2||!budget.blindMode||budget.afterItem||!config.compact||
        c.front().prior>=certainty||budget.rollouts<4)return;
    int k=2;
    while(k<std::min(maximum,int(c.size()))&&c[k].prior>=threshold)++k;
    int target=std::min(worlds,budget.rollouts/k);if(target<2)return;
    const int n=std::min({target,maps,int(gs.size())});
    Rng r(budget.seed*775013ull+171);
    int start=r.below(int(gs.size()));
    std::vector<Dealer> table;table.reserve(n);
    for(int i=0;i<n;++i){
      const Guess& g=gs[(start+i*int(gs.size())/n)%gs.size()];
      Sim s(g.b,policy);table.emplace_back(g,kinds,s);
    }
    if(condition){
      Spacing cluster(gs,budget);
      for(auto& d:table){
        Rng draft(r.next());
        if(budget.phase>.15){
          const auto seen=Dealer::seenIn(d.g,d.kinds);
          Change shift(seen);
          if(shift.allocate(d,draft)){
            d.study(4,shift.concentration(seen,draft,float(budget.neat)*.78f),false,draft);
            continue;
          }
        }
        cluster.sample(d,4,budget,draft);
      }
    }else for(auto& d:table)d.stock();
    face::update.prepare(table);
    struct Account{double win=0,value=0,sum=0,square=0;};
    Account stats[32]{};
    int used=0;
    for(int w=0;w<target;++w){
      const auto& d=table[w%n];
      if(d.kinds>K||d.slow)continue;
      Sim s(d.g.b,policy);
      d.deal(s,r);
      const auto base=s.d;
      bool valid=true;
      for(int j=0;j<k;++j){
        int i=c[j].tile;
        if(i<0||i>=d.g.b.n||base.where[i]<0||base.where[i]>=base.nopen||
           base.open[base.where[i]]!=i){valid=false;break;}
      }
      if(!valid)continue;
      ++used;
      double ref=0;
      for(int j=0;j<k;++j){
        s.d=base;
        const auto y=extend(s,c[j].tile,d.g);
        if(!j)ref=y.score;
        const double v=y.score-ref;
        stats[j].sum+=v;stats[j].square+=v*v;
        stats[j].win+=y.success;stats[j].value+=y.score;
      }
    }
    if(used<2)return;
    int best=0;double top=0;
    for(int j=0;j<k;++j){
      const auto& t=stats[j];auto& a=c[j];
      a.runs=used;a.win=t.win/used;a.value=t.value/used;
      double avg=t.sum/used;
      double noise=std::sqrt(std::max(0.,t.square/used-avg*avg)/(used-1));
      const double bonus=distance*std::log((a.prior+.002)/(c.front().prior+.002));
      const double delta=avg+bonus-variance*noise;
      if(delta>top)best=j,top=delta;
    }
    if(best)std::rotate(c.begin(),c.begin()+best,c.begin()+best+1);
  }
};
inline Compare compare;
} // namespace lane
