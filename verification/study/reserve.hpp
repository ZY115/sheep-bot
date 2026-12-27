// Reserve inert exposed tiles for a later decision. A reserve is inert only
// if removing it does not reveal any information or unlock another tile.
// In the blind root require agreement from every generated hypothesis.
// The exchange result is exact inside each fixed, accurate geometry.
#pragma once
namespace sheep::reserve {
inline const int mode=variations::get("STUDY_BANK",0);
inline const int neural=variations::get("STUDY_FLEX",0);
inline const float minimum=.01f*variations::get("STUDY_FLEX_AT",45);

inline bool alone(const Sim& s,int take){
  return take>=0&&s.d.nopen>1&&s.d.slot<CAP-1&&!s.d.nout&&s.d.held<0&&
         s.d.cnt[int(s.d.type[take])]==2&&s.b.under[take].empty();
}
inline int spare(const Sim& s,int old){
  if(!(mode&4)||!alone(s,old))return old;
  int pick=old;float high=-1.e30f;
  s.scores([&](int i,float score){
    if(i>=0&&i!=old&&score>high)pick=i,high=score;
  });
  return pick;
}

struct Rule {
  int stock[MAXT]{},bar[MAXT]{};
  bool locked(int t)const{
    // Singles that cannot clear from the reserve can wait. When two
    // already occupy the tray, also delay a lone exposed third copy.
    return stock[t]+bar[t]<=2||(stock[t]==1&&bar[t]==2);
  }
};

inline bool reduce(const std::vector<Guess>& gs,const Budget& budget,int types,const Policy& policy,
                   bool root,std::vector<Candidate>& choices){
  if(!root||!budget.blindMode||budget.afterItem||gs.empty()||choices.empty()||
       (!(mode&1)&&!neural))return false;
  auto& g=gs[0];auto& s=g.s;
  if(s.bar.size()>=CAP-1||s.mixed||s.held>=0||s.moves||s.undos||s.shuffles||
     std::any_of(s.out.begin(),s.out.end(),[](int i){return i!=0;}))return false;
  int n=int(g.lit.size());if(n>=MAXN)return false;
  Rule rule;
  for(int t:s.bar)++rule.bar[t];
  bool stock[MAXN]={};
  int count=0,hits=0;
  for(int i=0;i<n;++i)if(g.lit[i]&&!s.gone[i]){
    const int t=s.type[i];if(t<0||t>=MAXT)return false;
    bool idle=true;
    for(auto& x:gs){
      if(i>=int(x.lit.size())||!x.lit[i]||x.s.gone[i]||x.s.type[i]!=t)return false;
      if(!x.b.under[i].empty())idle=false;
    }
    stock[i]=idle;rule.stock[t]+=idle;
    hits+=rule.bar[t]==2;
    ++count;
  }
  if(count<2)return false;
  // The relaxed actor may choose to investigate another exposed card even
  // when the third copy also unlocks something. This is heuristic only.
  if(neural&&hits&&lane::config.relaxed){
    auto order=lane::rank(gs,types,policy,budget,lane::config);
    if(!order.empty()&&order.front().prob>=minimum){
      const auto& selected=order.front();
      if(rule.bar[s.type[selected.tile]]!=2&&!stock[selected.tile]){
        if(neural==1){
          choices={{selected.tile,1.f}};
          return true;
        }
        for(auto& o:order)if(!stock[o.tile]&&rule.bar[s.type[o.tile]]!=2&&
            o.prob>=std::max(.01,selected.prob*.15)){
          choices.push_back({o.tile,float(o.prob)});
        }
        return true;
      }
    }
  }
  if(!(mode&1))return false;
  auto skip=[&](int i){return i>=0&&i<n&&stock[i]&&rule.locked(s.type[i]);};
  auto old=choices;
  std::erase_if(choices,[&](auto& x){return skip(x.tile);});
  if(!choices.empty())return false;
  if(!hits){choices=std::move(old);return false;}
  // All of the original forced hits are deferred. Populate the alternative
  // actions with local scores before the normal priors and search run.
  Sim sim(g.b,policy);Dealer fake(g,types,sim);
  Rng r(budget.seed+719u);fake.deal(sim,r);
  float high=-1.e30f;
  sim.scores([&](int i,float score){
    if(i<0||i>=n||!g.lit[i]||skip(i))return;
    choices.push_back({i,score});high=std::max(high,score);
  });
  if(choices.empty()){choices=std::move(old);return false;}
  double sum=0;
  for(auto& x:choices)sum+=x.prior=float(std::exp((x.prior-high)/budget.heat));
  for(auto& x:choices)x.prior/=float(sum);
  return true;
}
} // namespace sheep::reserve
