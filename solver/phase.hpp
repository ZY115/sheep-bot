// 只给不知道发牌机制、没有道具的搜索用。
// 对所有可能的层间分界比较图案分布。分界和两边的图案集合都从本局观测估计，
// 不假设分界出现在哪层，也不指定上部或下部的图案种数和牌数比例。
#pragma once
#include "core.hpp"
namespace sheep {

struct Change {
  int level=0;
  double score=0, reliability=0;
  std::array<bool,MAXT> upper{};
  std::array<float,MAXT> pref{};
  static double xlog(int n) {
    static const auto v=[](){
      std::array<double,2*MAXN+1> a{};
      for (size_t i=1; i<a.size(); i++) a[i]=double(i)*std::log(double(i));
      return a;
    }();
    return n<=2*MAXN?v[size_t(n)]:n*std::log(double(n));
  }
  static double bits(int n,int k){return xlog(n)-xlog(k)-xlog(n-k);}
  explicit Change(const Dealer::Seen& s) {
    int m=int(s.kind.size());
    if(m<32)return;
    std::array<int,MAXT> count{}, high{};
    int distinct=0;
    for(int t:s.kind)distinct+=!count[t]++;
    if(distinct<4)return;
    double rem=0;
    for(int i=0;i<m;i++){
      const int t=s.kind[i], k=high[t]++;
      rem+=bits(count[t],k+1)-bits(count[t],k);
      if(i<11 || i+12>=m || s.high[i]==s.high[i+1])continue;
      const double max_info=bits(m,i+1);
      const double gain=max_info-rem-1.1*(distinct-1)-std::log(double(m));
      if(gain<=score)continue;
      double limit=(gain/max_info-.18)*2.5;
      if(limit<=0)continue;
      int up=0,down=0;
      std::array<bool,MAXT> label{};
      for(int x=0;x<MAXT;x++){
        if(!count[x])continue;
        label[x]=high[x]*5>=count[x]*3;
        if(count[x]>=3){up+=label[x];down+=!label[x];}
      }
      if(up<2||down<2)continue;
      score=gain; level=s.high[i];upper=label;
      reliability=std::clamp(limit,0.,1.)*std::clamp(gain/16.,0.,1.);
      for(int x=0;x<MAXT;x++){
        pref[x]=float(std::clamp(std::log((high[x]+.75)/(count[x]-high[x]+.75)),-2.5,2.5));
      }
    }
  }
  float concentration(const Dealer::Seen& seen,Rng& r,float initial) const {
    Dealer::Seen lower;
    for(size_t i=0;i<seen.high.size();i++)if(seen.high[i]<level && !upper[seen.kind[i]])
      lower.add(seen.high[i],seen.kind[i]);
    if(lower.high.size()<32)return initial;
    const double base=lower.chaos(6,r);
    const double close=base?std::clamp((.95-double(lower.cost())/base)*3.2,0.,1.):.30;
    const double trust=std::min(1.,double(lower.high.size())/72.)*reliability;
    return float(std::max(.08,initial*(1-trust)+trust*close));
  }
  // 先给两区里的每种图案补齐已出现的零头。剩余整组按牌位容量分配，
  // 有同样多的几种图案随机选。观测相互矛盾时保留普通抽样。
  bool allocate(Dealer& d,Rng& r) const {
    if(!level || reliability<r.real() || d.hid.empty())return false;
    const int T=d.kinds;
    int floor[2]{}, hi=0, total=0;
    std::array<int,MAXT> n{};
    for(int t=0;t<T;t++){
      n[t]=(d.seen[t]+2)/3;
      floor[upper[t]]+=n[t];
      total+=d.seen[t];
      if(upper[t])hi+=d.seen[t];
    }
    if(total+int(d.hid.size())!=3*d.groups || floor[0]+floor[1]>d.groups)return false;
    for(int i:d.hid)hi+=d.g.b.height[i]>=level;
    int high=std::clamp((hi+1)/3,floor[1],d.groups-floor[0]);
    for(int u=0;u<2;u++){
      int excess=(u?high:d.groups-high)-floor[u];
      while(excess-->0){
        int best=-1, same=0;
        for(int t=0;t<T;t++)if(upper[t]==bool(u)){
          if(best<0 || n[t]<n[best])best=t,same=1;
          else if(n[t]==n[best] && !r.below(++same))best=t;
        }
        if(best<0)return false;
        ++n[best];
      }
    }
    d.profile.resize(size_t(T));
    d.horizon=level;d.affinity=pref;
    for(int t=0;t<T;t++)d.profile[t]=3*n[t]-d.seen[t];
    return true;
  }
};

struct Blind {
  template<class Many> static std::vector<Guess> infer(const Many& many,int types,Law& law,Budget& bud) {
    law.sure=false;
    law.groups=law.slack=0;
    law.vague=false;law.few=0;law.nominal=types;
    auto gs=many(law);
    bud.real=false;
    bud.neat=0; bud.phase=0;
    if(gs.empty() || gs.front().s.mixed)return gs;
    double best=9, trust=0;
    Rng r(bud.seed);
    for(auto& g:gs){
      auto obs=Dealer::seenIn(g,types);
      if(obs.kind.empty())continue;
      best=std::min(best,double(Dealer::mess(obs,r)));
      if(bud.adapt & BELIEF)trust+=Change(obs).reliability;
    }
    bud.phase=trust/gs.size();
    bud.neat=std::clamp((.85-best)/.16,0.,1.);
    if(bud.adapt & BELIEF) {
      int most=0, n=0;
      for(int i=0;i<MAXT;i++)if(gs[0].s.used[i]){most=i+1;n+=gs[0].s.used[i];}
      for(int t:gs[0].s.type) if(t!=UNKNOWN) {most=std::max(most,t+1);n++;}
      if(most>=12 && most<types && n>=90) {
        for(auto& g:gs) {
          const double mass=std::clamp(double(n-75-65*bud.phase)/50.,0.,1.);
          if(r.real()<mass)g.kinds=most;
        }
      }
    }
    return gs;
  }
};
}  // namespace sheep
