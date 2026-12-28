// Paired short-horizon lookahead before the normal tree. Every root option
// receives the same draw and geometry. Its continuation can see the newly
// exposed faces, and only those. Low-support hypotheses do not change odds.
#pragma once
#include "guide.hpp"
namespace lane {
struct Options {
  int count=0,depth=1,neural=0,keep=8;
  double scale=0,spread=0,weight=.7;
  void read(){
    auto get=variations::get;
    count=get("STUDY_SAMPLES",0);depth=get("STUDY_DEPTH",1);neural=get("STUDY_PLAYER",0);
    keep=get("STUDY_KEEP",8);scale=get("STUDY_SCALE",24);
    spread=.01*get("STUDY_RISK",0);weight=.01*get("STUDY_CREDIT",70);
    if(count<0||count>1024||depth<1||depth>256||keep<1||keep>64||
       weight<0||weight>1||scale>500||scale<0||
       (count&&(!config.compact||(neural&&!std::getenv("STUDY_AGENT")))))
      throw std::runtime_error("invalid paired lookahead configuration");
  }
  double rollout(Sim& sim,int action,const Guess& g) const{
    for(int j=0;j<depth;++j){
      if(j>0){
        if(neural){
          action=greedy(config.model,sim,nullptr,config.relaxed,&g);
          if(action<0)return 0;
        }else if(!sim.best(action))return 0;
      }
      if(!sim.dryStep(action))return 0;
      if(sim.done())return sim.d.slot==0?1:0;
    }
    auto y=config.forecast.predict(sim);
    return y.win*weight+(1-weight)*y.longTerm;
  }

  void apply(const std::vector<Dealer>& table,const Policy& p,const Budget& budget,
             std::vector<Candidate>& c)const{
    if(!count || c.size()<2 || !budget.blindMode || budget.afterItem || table.empty())return;
    const auto& g=table.front().g;
    if(g.s.held>=0 || g.s.moves || g.s.shuffles || g.s.undos || g.s.mixed ||
       std::any_of(g.s.out.begin(),g.s.out.end(),[](int x){return x!=0;}))return;
    std::stable_sort(c.begin(),c.end(),[](auto& a,auto& b){return a.prior>b.prior;});
    const int width=std::min(keep,int(c.size()));
    if(width<2)return;
    std::vector<double> diff(width),sq(width),score(width);
    Rng gen(37596473+budget.seed*63687ull);
    const int offset=gen.below(int(table.size()));
    int used=0;
    for(int w=0;w<count;++w){
      const Dealer& dealer=table[(offset+w)%table.size()];
      if(dealer.kinds>K)continue;
      Sim sim(dealer.g.b,p);
      dealer.deal(sim,gen);
      const auto state=sim.d;
      bool ok=true;
      double mean=0;
      for(int k=0;k<width;++k){
        const int act=c[k].tile;
        if(act<0||act>=dealer.g.b.n||state.where[act]<0||state.where[act]>=state.nopen){ok=false;break;}
        sim.d=state;
        mean+=score[k]=rollout(sim,act,dealer.g);
      }
      if(!ok)continue;
      ++used;
      mean/=width;
      for(int j=0;j<width;j++){
        double advantage=score[j]-mean;
        diff[j]+=advantage;sq[j]+=advantage*advantage;
      }
    }
    if(used*2<count)return;
    double mass=0;
    for(int j=0;j<int(c.size());++j){
      double delta=-1.;
      if(j<width){
        double mean=diff[j]/used;
        double uncertainty=std::sqrt(std::max(0.,sq[j]/used-mean*mean)/used);
        delta=scale*(mean-spread*uncertainty);
      }
      c[j].prior*=float(std::exp(std::clamp(delta,-3.5,3.5)));
      mass+=c[j].prior;
    }
    if(mass>0)for(auto& item:c)item.prior/=float(mass);
  }
};
inline Options look;
} // namespace lane
