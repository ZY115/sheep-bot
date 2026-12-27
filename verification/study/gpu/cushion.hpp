// A completed triple on the screen can either make space first or
// remain as a safety net while a pile head is exposed. Do not issue a
// blind follow-up tap after a head. Only the present View is consulted.
#pragma once
#include "skyline.hpp"
#include <algorithm>
#include <stdexcept>
namespace lane {
struct Cushion {
  int flags=0,pressure=5,ready=2,probe=0;
  float bonus=0.f;
  template<class Get>void configure(Get get){
    flags=get("STUDY_CUSHION",0);
    pressure=get("STUDY_CUSHION_FROM",5);
    ready=get("STUDY_CUSHION_STOCK",2);
    probe=get("STUDY_CUSHION_SPARE",0);
    bonus=get("STUDY_CUSHION_GAIN",0)*.01f;
    if(flags<0||flags>15||pressure<3||pressure>6||ready<1||ready>10||
       probe<0||probe>2||bonus<0||bonus>200)
      throw std::runtime_error("invalid cushion options");
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             std::vector<float>& z)const{
    const Stats& q=g.q;
    if(!flags||bonus==0||q.slot<2||q.slot>5||legal.size()<2)return;
    int n=int(legal.size()),top=int(std::max_element(z.begin(),z.end())-z.begin());
    int i=legal[top],a=v.type[i];
    int edge[K]{};
    for(int t:legal)if(v.pile[t]>0)++edge[v.type[t]];
    auto enough=[&](int t){return q.held[t]+q.free[t]>=3&&q.slot+(3-q.held[t])<=7;};
    auto independent=[&](int t){return q.held[t]+q.free[t]-edge[t]>=3&&enough(t);};
    // Spend a non-pile group before starting a reveal that would fill
    // the tray. This leaves a spare click for using the information.
    if((flags&1)&&q.slot>=pressure&&q.group>=ready&&q.held[a]<2&&
       (v.pile[i]>0||((flags&8)&&edge[a]&&enough(a)))){
      bool found=false;
      for(int j=0;j<n;++j){
        int u=legal[j],t=v.type[u];
        if(t!=a&&q.held[t]&&independent(t)&&v.pile[u]<=0){
          z[j]+=bonus;found=true;
        }
      }
      if(found)return;
    }
    // With a singleton plus two bright copies, take the pile
    // first when enough space remains to use the new information.
    if((flags&2)&&v.pile[i]<=0&&q.held[a]==1&&edge[a]&&enough(a)&&q.slot<5){
      for(int j=0;j<n;++j)if(v.type[legal[j]]==a&&v.pile[legal[j]]>0)z[j]+=bonus;
      return;
    }
    // The current clear remains legal even if the probe reveals nothing.
    // Only probe a DIFFERENT group already fully available. After the
    // old clear this other group can also be completed at capacity 7.
    if(!(flags&4)||q.held[a]!=2||v.pile[i]>0||q.group<2||q.slot+probe>5)return;
    for(int j=0;j<n;++j){
      int u=legal[j],t=v.type[u];
      if(v.pile[u]<=0||t==a||q.held[t]+q.free[t]<3)continue;
      if(q.slot-2+(3-q.held[t])>7)continue;
      z[j]+=bonus;
    }
  }
};
} // namespace lane
