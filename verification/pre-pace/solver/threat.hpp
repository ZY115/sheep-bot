// 局面能否撑到下一段。只读槽、已露面图案、可点位置和推测的遮挡图。
// 学习时也只能用这些量。暗牌的实际图案和剩余分配不作为特征。
#pragma once
#include "core.hpp"
namespace sheep {
struct Threat {
  static constexpr int D = 36;
  using Features = std::array<float, D>;
  static Features inputs(const Sim& s){
    const auto& d=s.d;
    float slots=float(d.slot), open=float(d.nopen), left=float(d.left);
    float pairs=0, hits=0, sets=0, triple=0, urgent=0, freeable=0, reach=0, orphan=0, together=0, colors=0, seen=0;
    float prepare=0, almost=0, glance=0, anchored=0, rare=0;
    for(int t=0;t<s.kinds;t++) {
      const int c=d.cnt[t], a=d.fr[t], p=d.pk[t], n=c+a;
      pairs+=c==2;
      hits+=c==2 && a>0;
      sets+=n/3;
      triple+=n>=3;
      urgent+=c && n<3 && n+p<3;
      freeable+=n>=3?c:0;
      reach+=(n+p)/3;
      orphan+=a>0 && n<3;
      together+=n==2;
      colors+=a>0;
      seen+=p;
      prepare+=c==1 && a>=2;
      almost+=n==2 && p>0;
      glance+=c==2 && p>0;
      anchored+=c==1 && a>0;
      rare+=n==1 && p==0;
    }
    int height=0, load=0, top=0, terminal=0, unlock=0, visible=0, canOpen=0;
    for(int k=0;k<d.nopen;k++){
      const int x=d.open[k],h=s.b.height[x];
      load+=s.b.load[x]/5;
      if(h>height)height=h,top=0;
      top+=h==height;
      terminal+=s.b.under[x].empty();
      int count=0;
      for(int u:s.b.under[x])if(d.blk[u]==1){++count;visible+=d.vis[u]!=0;}
      unlock+=count;canOpen+=count>0;
    }
    float loose=slots-freeable, T=float(s.kinds), logleft=std::log1p(left);
    return {1.f,left/100,logleft,T/10.f,open/10,std::log1p(open),slots,pairs,hits,sets,triple,urgent,
            freeable,reach,orphan,together,colors,seen/10,prepare,almost,glance,anchored,rare,
            height/10.f,load/20.f,float(top),terminal/10.f,float(unlock),float(visible),float(canOpen),
            loose,loose*loose,slots>=5?1.f:0.f,slots==6?1.f:0.f,open/(1+T),height/(1+open)};
  }
#ifndef FIT_THREAT
  static float estimate(const Sim& s){
    if(s.done())return s.d.slot ? 0.f : 1.f;
    if(s.d.slot>=CAP-1){
      bool free=false;
      for(int t=0;t<s.kinds;t++)free|=(s.d.cnt[t]==2 && s.d.fr[t]);
      if(!free)return 0.f;
    }
#include "threat-weights.inc"
    const auto x=inputs(s);
    float p[3]={};
    for(int k=0;k<3;k++){
      float l=0;
      for(int j=0;j<D;j++)l+=x[j]*weights[k][j];
      p[k]=1.f/(1.f+std::exp(-std::clamp(l,-25.f,25.f)));
    }
    return .30f*p[0]+.30f*p[1]+.40f*p[2];
  }
#endif
};
}  // namespace sheep
