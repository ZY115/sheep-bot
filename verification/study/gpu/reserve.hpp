// Optional information before spending an immediate bright triple.
// Compare the public closures including this proposed reveal, without
// assigning any value or face to the newly exposed card.
#pragma once
#include "frontier.hpp"
#include <stdexcept>
namespace lane {
struct Reserve {
  int horizon=0,flags=0,ready=0,distinct=0;
  // With two groups available, ask whether the two triples have a
  // unique set of currently recognized members. A new matching tile
  // on the pile can then change the available choice of physical cards.
  bool accepts(bool spare,int held,int hitCopies,int optionCopies)const{
    if(!spare)return !(distinct&8)||held==0;
    if((distinct&1)&&hitCopies!=3)return false;
    if((distinct&2)&&optionCopies!=3)return false;
    return true;
  }
  template<class Get>void configure(Get get){
    horizon=get("STUDY_RESERVE",0);
    flags=get("STUDY_RESERVE_FLAGS",0);
    ready=get("STUDY_RESERVE_READY",0);
    distinct=get("STUDY_RESERVE_DISTINCT",0);
    if(distinct<0||distinct>15||(distinct&&(ready!=7||!horizon)))
      throw std::invalid_argument("need a guarded reserve with alternate groups");
    if(horizon<0||horizon>4||flags<0||flags>255||ready<0||ready>7)
      throw std::logic_error("invalid reserve options");
  }
  using F=Frontier;
  template<class List>int nominate(const View& v,int kinds,const List& rank)const{
    if(!horizon||rank.size()<2||v.bar.size()<5||v.bar.size()>6||v.type.size()>F::Capacity)
      return -1;
    int hit=rank.front().tile,t=v.type[hit];
    if(v.pile[hit]||std::count(v.bar.begin(),v.bar.end(),t)!=2)return -1;
    Skyline g;
    if(!g.read(v,kinds))return -1;
    const auto& q=g.q;
    bool stored=q.group==2&&q.hit==1;
    if(v.bar.size()==6){
      if(distinct&4)return -1;
      if(!(flags&16)&&!(ready>=5&&stored))return -1;
      for(auto& c:rank){
        int i=c.tile,k=v.type[i];
        if(v.pile[i]>0&&q.held[k]==2&&(t==k||!(flags&32))){
          if(ready==7){
            bool pair=false;
            for(int b:v.bar)pair|=q.held[b]==1&&q.free[b]>=2;
            if(!pair)continue;
          }
          return i;
        }
      }
      return -1;
    }
    if(((flags&1)&&q.pairs<2)||((flags&64)&&q.free[t]!=1))return -1;
    for(auto& c:rank)if(v.pile[c.tile]>0&&q.held[v.type[c.tile]]==2)return -1;
    F f;
    if(!f.prepare(v,g,horizon,2048))return -1;
    int ref=f.first(hit);
    if(!ref||f.exhausted)return -1;
    int best=-1,score=-1;
    for(auto& c:rank){
      int i=c.tile,k=v.type[i];
      int has=q.held[k]+q.free[k];
      if(v.pile[i]<=0||has<2||has+q.dim[k]<3)continue;
      // Keep a separate case for a complete, bright triple. Starting
      // such a group first is safe up to at least two known clears.
      bool spare=ready&&has>=3&&(ready<4||stored);
      if(!spare&&(((flags&2)&&q.group!=1)||((flags&8)&&q.dim[t]<2)||
                  ((flags&4)&&has!=2)||ready==3))continue;
      if(spare&&(ready==2||ready>=6)&&q.held[k])continue;
      if(distinct&&!accepts(spare,q.held[k],q.held[t]+q.free[t]+q.dim[t],has+q.dim[k]))continue;
      // The two tiles are already lit. The non-hit goes into slot six,
      // the old hit clears slot seven. Compare their joint continuation
      // with immediately spending the hit, still on the original graph.
      int value=8+f.solve(F::bit(hit)|F::bit(i),4,horizon-1);
      if(f.exhausted)return -1;
      if(horizon>1&&(value/8<horizon||value/8<ref/8||((flags&128)&&value<ref)))continue;
      value=128*value+8*has+q.held[k];
      if(value>score){best=i;score=value;}
    }
    return best;
  }
};
} // namespace lane
