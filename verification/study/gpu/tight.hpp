// Necessary unseen matches after the next clear on a saturated tray.
// Conditional on the identified contact graph only. No sampled shapes,
// concealed faces, level identifiers or true number of tiles are inputs.
#pragma once
#include "space.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lane {
struct Requests {
  // E(wait for u singletons and v double requests) / alphabet size,
  // with independent equally likely reveals. The caller compares rates,
  // not the number of clicks to a win.
  double e[5][5]{};
  Requests(){
    for(int v=0;v<=4;++v)for(int u=0;u+v<=4;++u)if(u+v)
      e[u][v]=(1.+(u?u*e[u-1][v]:0.)+(v?v*e[u+1][v-1]:0.))/(u+v);
  }
};
struct Tight {
  using F=Frontier;
  using Bits=F::Set;
  static constexpr double unknown=1.e6;
  Bits best=0,entry=0,supported=0;
  Bits route[F::Capacity]{};
  double price[F::Capacity]{};
  double lowest=unknown,highest=-1.;
  int tight=0;
  // Compare *every* possible first clear when it must use the last
  // remaining slot. With no slack, the complete prefix equals the union
  // of the goals and their prerequisites. Nothing may be interleaved.
  bool inspect(const F& f,int criterion){
    if(f.occupied<3||f.occupied>5||f.size<2||f.size>F::Capacity)return false;
    if(f.enabled!=~Bits(0)>>(F::Capacity-f.size))return false;
    const int room=7-f.occupied;
    Bits lit=0;
    for(int i=0;i<f.size;++i)if(f.closure[i]==F::bit(i))lit|=F::bit(i);
    if(F::count(lit)<2)return false;
    static const Requests odds;
    std::fill_n(price,F::Capacity,unknown);
    auto check=[&](int t,Bits used){
      int n=F::count(used);
      if(n>room)return true;
      if(n<room)return false;
      // Cases with a second hit imply a shorter first hit. A strict
      // subset will reject this board in another iteration.
      int one=0,two=0,held=0;
      for(int j=0;j<f.types;++j){
        int h=f.active[j];
        int after=(f.bar[h]+F::count(used&f.color[h]))%3;
        held+=after;
        if(!after)continue;
        int need=3-after-F::count(f.color[h]&~used);
        one+=need==1;two+=need==2;
      }
      // A suit can exist only in the tray, not in the visible graph.
      for(int h=0;h<K;++h)if(!f.color[h]&&f.bar[h]){
        held+=f.bar[h];one+=f.bar[h]==2;two+=f.bar[h]==1;
      }
      if(held!=4)return false;
      double cost=criterion==1?two:criterion==2?one+2*two:criterion==3?
                  odds.e[one][two]:criterion==4?one+two:two*8+one;
      Bits first=used&lit;
      ++tight;
      supported|=first;
      for(Bits x=first;x;x&=x-1){
        int i=F::firstBit(x);
        auto& z=price[i];
        if(cost<z||(cost==z&&used<route[i])){z=cost;route[i]=used;}
      }
      if(cost<lowest){lowest=cost;best=entry=0;}
      if(cost==lowest){
        best|=first;
        entry|=first&~f.color[t];
      }
      return true;
    };
    for(int j=0;j<f.types;++j){
      int t=f.active[j],need=3-f.bar[t];
      if(need>room||F::count(f.color[t])<need)continue;
      for(Bits a=f.color[t];a;a&=a-1){
        Bits x=f.closure[F::firstBit(a)];
        if(need==1){if(!check(t,x))return false;continue;}
        if(F::count(x)>room)continue;
        for(Bits b=a&(a-1);b;b&=b-1){
          Bits y=x|f.closure[F::firstBit(b)];
          if(need==2){if(!check(t,y))return false;continue;}
          if(F::count(y)>room)continue;
          for(Bits c=b&(b-1);c;c&=c-1)
            if(!check(t,y|f.closure[F::firstBit(c)]))return false;
        }
      }
    }
    for(Bits x=supported;x;x&=x-1)highest=std::max(highest,price[F::firstBit(x)]);
    return best!=0;
  }
};

struct TightRule {
  int criterion=0,flags=0,after=0;
  double minimum=0.;
  template<class Get>void configure(Get get){
    criterion=get("STUDY_TIGHT",0);flags=get("STUDY_TIGHT_FLAGS",0);
    after=get("STUDY_TIGHT_AFTER",0);
    minimum=.01*get("STUDY_TIGHT_MARGIN",0);
    if(criterion<0||criterion>5||flags<0||flags>63||after<0||after>600||minimum<0||minimum>80)
      throw std::logic_error("invalid request rule");
  }
  // -1 means retain the policy's proposal. A nonnegative tile can either
  // replace that proposal or trigger an independent search on this screen.
  template<class List>int nominate(const View& v,int kinds,const List& rank,Frontier::Set* selected=nullptr)const{
    if(!criterion||rank.size()<2||v.bar.size()<3||v.bar.size()>5||
       int(v.past.size())<after||v.type.size()>Frontier::Capacity)return -1;
    Skyline g;
    if(!g.read(v,kinds)||(!(flags&16)&&g.q.group))return -1;
    Frontier f;
    if(!f.prepare(v,g,1,0))return -1;
    Tight q;
    if(!q.inspect(f,criterion))return -1;
    int top=rank.front().tile;
    if(!(q.supported&Frontier::bit(top))&&!(flags&4))return -1;
    if(q.price[top]-q.lowest<=minimum+1.e-8)return -1;
    if((flags&2)&&q.lowest>1.e-8)return -1;
    if((flags&32)&&(!q.entry||!g.q.pairs))return -1;
    auto choices=(flags&1)&&q.entry?q.entry:q.best;
    if(flags&8){
      Space window{};
      if(!window.read(v,g))return -1;
      for(int j=1;j<=2;++j)if(window.out[j]&Frontier::bit(top))choices&=window.out[j];
    }
    for(const auto& c:rank)if(choices&Frontier::bit(c.tile)){
      if(selected)*selected=q.route[c.tile];
      return c.tile;
    }
    return -1;
  }
};
} // namespace lane
