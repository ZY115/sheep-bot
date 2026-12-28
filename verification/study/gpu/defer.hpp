// Give a single held card priority over a match that is already available.
// On a five-card tray the two lit copies of the single form a *different*
// guaranteed clearance. Recheck the second one on the next observation.
// The separate no-hit experiment asks whether a second pair helps more
// than taking the first card of a new kind. Neither uses true blockers.
#pragma once
#include "frontier.hpp"
#include <stdexcept>
namespace lane {
struct Defer {
  int flags=0;
  template<class Get>void configure(Get get){
    flags=get("STUDY_DEFER",0);
    if(flags<0||flags>63||(flags&&!(flags&3)))throw std::invalid_argument("defer flags");
  }
  template<class List>
  int nominate(const View& v,int kinds,const List& rank,Frontier::Set& both)const{
    both=0;
    if(!flags||rank.size()<2||v.type.size()>Frontier::Capacity)return -1;
    bool rescue=(flags&1)&&v.bar.size()==5;
    bool pair=(flags&2)&&v.bar.size()==3;
    if(!rescue&&!pair)return -1;
    int first=rank.front().tile,t=v.type[first];
    if(std::count(v.bar.begin(),v.bar.end(),t)!=(rescue?2:0))return -1;
    Skyline g;
    if(!g.read(v,kinds))return -1;
    const auto& q=g.q;
    if(q.pairs!=(rescue?2:1)||q.hit!=(rescue?1:0))return -1;
    if(rescue&&(v.pile[first]||((flags&16)&&(q.free[t]!=1||q.dim[t]))))return -1;
    if(flags&4)for(int k=0;k<kinds;++k)
      if(q.held[k]==2&&k!=t&&q.dim[k])return -1;
    int i=-1,j=-1,index=0;
    for(const auto& c:rank){
      int z=c.tile,k=v.type[z];
      ++index;
      if(q.held[k]!=1||!v.lit[z])continue;
      if(pair){
        if(((flags&32)&&index>2)||q.free[k]!=1||q.dim[k])return -1;
        if(!v.pile[z]&&!g.option[z].n)continue;
        i=z;break;
      }
      if(q.free[k]<2)continue;
      if(i<0)i=z;
      else if(j<0&&z!=i)j=z;
      if(v.pile[z]>0&&v.pile[i]<=0){
        if(j==z)j=i;
        i=z;
      }
    }
    if(i<0)return -1;
    if(rescue){
      if(j<0||((flags&8)&&!v.pile[i])||i==j||v.type[i]!=v.type[j])return -1;
      both=Frontier::bit(i)|Frontier::bit(j);
      return i;
    }
    // Keep any guaranteed number of known triples and residual room in
    // the two-clear projection. Unsupported graphs retain the original move.
    Frontier f;
    if(!f.prepare(v,g,2,2048))return -1;
    int a=f.first(first),b=f.first(i);
    if(f.exhausted||!a||b<a)return -1;
    return i;
  }
};
} // namespace lane
