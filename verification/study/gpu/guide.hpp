// Public decision, with only *estimated* geometry. Vote across guesses.
// No training dataset or CUDA dependencies in this path.
#pragma once
#include "value.hpp"
#include "public.hpp"
namespace lane {
using namespace sheep;
struct Config {
  Player model{};
  Forecast forecast{};
  bool compact=false;
  bool surface=false;
  bool relaxed=false;
  int head=1;
  double odds=.65;
  int mode=0,limit=8,minimum=0,maximum=100, leaf=0, valueLeft=640;
  double blend=1.;
  double strength=1.,temperature=1.;
  void configure(){
    const char* path=std::getenv("STUDY_AGENT");
    const char* value=std::getenv("STUDY_VALUE");
    compact=value&&*value;
    const bool hasActor=path&&*path;
    if(!hasActor && !compact)return;
    if(hasActor&&!model.load(path))throw std::runtime_error("invalid lane model");
    if(compact&&!forecast.load(value))throw std::runtime_error("invalid value model");
    const auto get=variations::get;
    mode=get("STUDY_MODE",hasActor?1:0);limit=get("STUDY_LIMIT",8);
    strength=.01*get("STUDY_WEIGHT",100);
    temperature=.01*get("STUDY_TEMP",100);
    minimum=get("STUDY_MIN",0);maximum=get("STUDY_MAX",100);
    leaf=get("STUDY_LEAF",compact?1:0);valueLeft=get("STUDY_VALUE_LEFT",640);
    blend=.01*get("STUDY_BLEND",100);
    head=get("STUDY_HEAD",1);odds=.01*get("STUDY_ODDS",65);
    surface=get("STUDY_SURFACE",0)!=0;
    relaxed=get("STUDY_FREE",0)!=0;
    if((surface&&(!hasActor||(leaf&&!compact)))||
       temperature<=0||limit<=0||strength<0||mode<0||mode>3||(mode==2&&strength>1)||
       (!hasActor&&mode)||head<1||head>3||odds<0||odds>1||
       leaf<0||leaf>4||blend<0||blend>1)throw std::runtime_error("invalid guide configuration");
  }
};
inline Config config;
inline thread_local Public scene;
inline thread_local bool available=false;
inline void bind(const View& v){
  if(!config.surface)return;
  scene=Public{};available=scene.read(v);
}

// Evaluate a new tree state after selecting an action and revealing only what
// it uncovers within one hypothesis. 1=all, 2=replace old neural leaves,
// 3=replace rule-based rollouts, 4=score initial visits only.
inline bool useLeaf(const Sim& s,const Budget& budget,bool neural){
  if(!config.leaf||!budget.blindMode||budget.afterItem||s.d.nout||s.d.held>=0||
     s.kinds>K||s.d.left>config.valueLeft)return false;
  return (config.leaf!=2||neural)&&(config.leaf!=3||!neural);
}
inline double predict(const Sim& s,const Player& model){
  if(s.done())return s.d.slot?0.:1.;
  Input input;
  if(!input.prepare(s))return 0.;
  float pool[128]={};
  for(int j=0;j<s.d.nopen;++j){
    float x[D];
    if(input.features(s,s.d.open[j],x))model.evaluate(x,pool);
  }
  // PPO predicts a signed discounted return. This is a bounded search score,
  // not a calibrated estimate of the probability of success on real games.
  return std::clamp(.5+.5*model.value(pool),0.,1.);
}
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
    if(bar[t]==2&&!hits&&!cfg.relaxed){options.clear();hits=true;}
    if(bar[t]==2 || (!hits&&base.s.bar.size()<CAP-1))options.push_back({int(i)});
  }
  if(options.empty())return options;
  if(options.size()==1){options[0].prob=1;options[0].n=1;return options;}
  std::vector<float> score(options.size()),vectors(cfg.model.context?64*options.size():0);
  auto infer=[&](const auto& feature){
    float pool[128]={};
    for(size_t j=0;j<options.size();++j){
      float x[D];
      if(!feature(options[j].tile,x))return false;
      score[j]=cfg.model.context?cfg.model.evaluate(x,pool,vectors.data()+64*j):cfg.model.evaluate(x);
    }
    cfg.model.rescore(pool,vectors.data(),score.data(),int(options.size()));
    return true;
  };
  if(cfg.surface){
    if(!available||scene.options.size()!=base.lit.size()||
       std::any_of(base.s.gone.begin(),base.s.gone.begin()+base.lit.size(),[](auto c){return c!=0;}))return {};
    if(!infer([&](int i,float* x){return scene.features(i,x,cfg.relaxed);}))return {};
    for(size_t i=0;i<options.size();++i){options[i].n=1;options[i].score=score[i];}
    std::stable_sort(options.begin(),options.end(),[](auto& a,auto& b){return a.score>b.score;});
    double sum=0;
    for(auto& o:options)sum+=o.prob=std::exp((o.score-options.front().score)/cfg.temperature);
    for(auto& o:options)o.prob/=sum;
    return options;
  }
  const int count=std::min(cfg.limit,int(gs.size()));
  int valid=0;
  for(int w=0;w<count;w++){
    const auto& g=gs[w*gs.size()/count];
    Sim sim(g.b,p);Dealer table(g,kinds,sim);
    Rng r(bud.seed+40387+w);table.deal(sim,r);
    Input view;
    if(!view.prepare(sim))continue;
    if(!infer([&](int i,float* x){return view.features(sim,i,x,cfg.relaxed);}))continue;
    const float best=*std::max_element(score.begin(),score.end());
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
