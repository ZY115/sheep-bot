// Online analogue of the full-information exchange rule for two lit
// actions of the same face. Known descendants can be incomplete. This is
// a ranking preference, not a proof that any other action is impossible.
#pragma once
#include "frontier.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace lane {
struct Precedence {
  using F=Frontier;
  using Bits=F::Set;
  int flags=0,gain=0,odds=0,minSlot=0;
  template<class Get>void configure(Get get){
    gain=get("STUDY_EXTRA_COVERS",0);
    flags=get("STUDY_COVER_CONDITIONS",0);
    odds=get("STUDY_COVER_RATIO",0);
    minSlot=get("STUDY_COVER_FROM",0);
    if(gain<0||gain>64||flags<0||flags>255||odds<0||odds>1000||minSlot<0||minSlot>6)
      throw std::invalid_argument("invalid exchange preference");
  }
  struct Desc {
    Bits under=0,opened=0;
    bool superset(const Desc& x,int extra)const{
      return (under&x.under)==x.under && F::count(under&~x.under)>=extra;
    }
  };
  static Desc known(const F& f,int i){
    Desc out;
    Bits bit=F::bit(i);
    for(int j=0;j<f.size;++j)if(j!=i&&(f.closure[j]&bit)){
      out.under|=F::bit(j);
      if(f.closure[j]==(bit|F::bit(j)))out.opened|=F::bit(j);
    }
    return out;
  }

  template<class List>int nominate(const View& v,int kinds,const List& order)const{
    if(!gain||v.type.size()>F::Capacity||order.size()<2||int(v.bar.size())<minSlot)return -1;
    int x=order.front().tile,t=v.type[x];
    if(v.pile[x]>0||((flags&64)&&v.pile[x]>=0))return -1;
    if(std::none_of(order.begin()+1,order.end(),[&](const auto& c){return v.type[c.tile]==t;}))return -1;
    Skyline g;
    if(!g.read(v,kinds))return -1;
    const auto& q=g.q;
    if((flags&4)&&q.held[t]!=2)return -1;
    if((flags&32)&&q.held[t]==2)return -1;
    F f;if(!f.prepare(v,g,1,0))return -1;
    if(f.closure[x]!=F::bit(x))return -1;
    auto base=known(f,x);
    if((flags&1)&&base.under)return -1;
    int best=-1,mark=-1;
    for(auto it=order.begin()+1;it!=order.end();++it){
      int y=it->tile;
      if(v.type[y]!=t||f.closure[y]!=F::bit(y)||it->prior*1000.f<odds*order.front().prior)continue;
      auto alt=known(f,y);
      if(!alt.superset(base,gain))continue;
      if((flags&2)&&!alt.opened)continue;
      if(flags&24){
        int need=(flags&16)?1:2,ok=0;
        for(Bits z=alt.opened;z;z&=z-1){
          int k=f.suit[F::firstBit(z)];
          int held=(q.held[k]+(k==t))%3;
          ok|=held>=need;
        }
        if(!ok)continue;
      }
      int quality=(flags&128)?F::count(alt.opened)*65+F::count(alt.under):0;
      if(quality>mark){best=y;mark=quality;}
    }
    return best;
  }
};
} // namespace lane
