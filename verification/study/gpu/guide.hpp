// Public decision, with only *estimated* geometry. Vote across guesses.
// No training dataset or CUDA dependencies in this path.
#pragma once
#include "player.hpp"
namespace lane {
using namespace sheep;
struct Config {
  Player model{};
  int mode=0,limit=8,minimum=0,maximum=100;
  double strength=1.,temperature=1.;
  void configure(){
    const char* path=std::getenv("STUDY_AGENT");
    if(!path || !*path)return;
    if(!model.load(path))throw std::runtime_error("invalid lane model");
    const auto get=variations::get;
    mode=get("STUDY_MODE",1);limit=get("STUDY_LIMIT",8);
    strength=.01*get("STUDY_WEIGHT",100);
    temperature=.01*get("STUDY_TEMP",100);
    minimum=get("STUDY_MIN",0);maximum=get("STUDY_MAX",100);
    if(temperature<=0||limit<=0||strength<0)throw std::runtime_error("invalid guide configuration");
  }
};
inline Config config;
struct Vote {
  int tile,n=0;
  double score=0,prob=0;
};
inline std::vector<Vote> rank(const std::vector<Guess>& gs,int kinds,const Policy& p,
                               const Budget& bud,const Config& cfg){
  std::vector<Vote> options;
  if(!cfg.mode || !bud.blindMode || bud.afterItem || gs.empty() ||
      kinds>K || gs[0].s.mixed || gs[0].s.held>=0 || gs[0].s.moves || gs[0].s.shuffles ||
      gs[0].s.undos || std::any_of(gs[0].s.out.begin(),gs[0].s.out.end(),[](int x){return x!=0;}))return options;
  const auto& base=gs.front();
  const int taken=std::accumulate(base.s.used.begin(),base.s.used.end(),0);
  if(100*taken<cfg.minimum*(base.b.n+taken) || 100*taken>cfg.maximum*(base.b.n+taken))return options;
  int bar[MAXT]{};
  for(int t:base.s.bar)++bar[t];
  bool hits=false;
  for(size_t i=0;i<base.lit.size();++i){
    const int t=base.s.type[i];
    if(t<0 || t>=kinds || !base.lit[i] || base.s.gone[i])continue;
    if(bar[t]==2&&!hits){options.clear();hits=true;}
    if(bar[t]==2 || (!hits&&base.s.bar.size()<CAP-1))options.push_back({int(i)});
  }
  if(options.empty())return options;
  if(options.size()==1){options[0].prob=1;options[0].n=1;return options;}
  const int count=std::min(cfg.limit,int(gs.size()));
  std::vector<float> score(options.size());
  int valid=0;
  for(int w=0;w<count;w++){
    const auto& g=gs[w*gs.size()/count];
    Sim sim(g.b,p);Dealer table(g,kinds,sim);
    Rng r(bud.seed+40387+w);table.deal(sim,r);
    Input view;
    if(!view.prepare(sim))continue;
    float best=-1e30f;
    bool ok=true;
    for(size_t j=0;j<options.size();++j){
      float x[D];
      if(!view.features(sim,options[j].tile,x)){ok=false;break;}
      best=std::max(best,score[j]=cfg.model.evaluate(x));
    }
    if(!ok)continue;
    ++valid;
    double total=0;
    for(float s:score)total+=std::exp((s-best)/cfg.temperature);
    for(size_t j=0;j<options.size();++j){
      auto& o=options[j];
      ++o.n;
      o.prob+=std::exp((score[j]-best)/cfg.temperature)/total;
      o.score+=score[j]-best;
    }
  }
  if(!valid)return {};
  for(auto& o:options)o.prob/=valid,o.score/=valid;
  std::stable_sort(options.begin(),options.end(),[](auto& a,auto& b){return a.prob>b.prob;});
  return options;
}
inline bool direct(const std::vector<Guess>& gs,int kinds,const Policy& p,const Budget& bud,
                   std::vector<Candidate>& result,const Config& cfg){
  if(cfg.mode!=1)return false;
  auto votes=rank(gs,kinds,p,bud,cfg);
  if(votes.empty())return false;
  for(auto& o:votes)result.push_back({o.tile,float(o.prob)});
  return true;
}
inline void priors(const std::vector<Guess>& gs,int kinds,const Policy& p,const Budget& bud,
                   std::vector<Candidate>& choices,const Config& cfg){
  if(cfg.mode<2||choices.size()<2)return;
  auto votes=rank(gs,kinds,p,bud,cfg);
  if(votes.empty())return;
  double total=0;
  for(auto& c:choices){
    double prob=0;
    for(auto& o:votes)if(o.tile==c.tile)prob=o.prob;
    if(cfg.mode==2)c.prior=float((1-cfg.strength)*c.prior+cfg.strength*prob);
    else c.prior*=float(std::pow(.002+prob,cfg.strength));
    total+=c.prior;
  }
  if(total>0)for(auto& c:choices)c.prior/=float(total);
}
} // namespace lane
