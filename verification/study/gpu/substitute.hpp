// One more non-clearing tap fits, and an immediate hit already exists.
// Prefer an entry that can expose another copy of that hit. The second
// tile has to be confirmed on a fresh screen. The original bright tile
// is still available even if the predicted exposure does not materialize.
#pragma once
#include "frontier.hpp"
#include <stdexcept>
namespace lane {
struct Substitute {
  using F=Frontier;
  using Bits=F::Set;
  struct Entry {
    int tap,goal,exposed,bright,paired;
    Bits spare;
    Bits mask()const{return F::bit(tap)|F::bit(goal);}
  };
  int depth=0,flags=0;
  template<class Get>void configure(Get get){
    depth=get("STUDY_SUBSTITUTE",0);
    flags=get("STUDY_SUB_FLAGS",0);
    if(depth<0||depth>4||flags<0||flags>511)
      throw std::invalid_argument("invalid replacement policy");
  }

  // Enumerate on the recognized graph, independent of the ranking rule.
  template<class Visit>static void list(const F& f,Visit visit){
    if(f.occupied!=5)return;
    Bits free=0;
    int extra[F::Capacity]{};
    for(int j=0;j<f.size;++j){
      Bits other=f.closure[j]&~F::bit(j);
      if(f.closure[j]==F::bit(j))free|=F::bit(j);
      else if(F::count(other)==1)++extra[F::firstBit(other)];
    }
    for(int t=0;t<K;++t){
      if(f.bar[t]!=2)continue;
      Bits spare=f.color[t]&free;
      if(!spare)continue;
      for(Bits b=f.color[t]&~free;b;b&=b-1){
        int goal=F::firstBit(b);
        Bits need=f.closure[goal]&~F::bit(goal);
        if(F::count(need)!=1||!(need&free))continue;
        int tap=F::firstBit(need),s=f.suit[tap];
        if(f.bar[s]==2)continue;
        int count=f.bar[s]+F::count(f.color[s]&free);
        visit(Entry{tap,goal,extra[tap],count,f.bar[s],spare});
      }
    }
  }

  template<class List>int nominate(const View& v,int kinds,const List& rank,Bits* selected=nullptr)const{
    if(!depth||v.bar.size()!=5||v.type.size()>F::Capacity||rank.size()<2)return -1;
    int top=rank.front().tile;
    if((flags&4)&&std::count(v.bar.begin(),v.bar.end(),v.type[top])!=2)return -1;
    if((flags&8)&&v.pile[top]<=0)return -1;
    Skyline g;
    if(!g.read(v,kinds)||!g.q.hit||((flags&16)&&g.q.group!=1))return -1;
    F f;
    if(!f.prepare(v,g,depth,2048))return -1;
    int value=0,answer=-1,best=-1;
    int order[F::Capacity]{};
    for(int k=int(rank.size());k;--k)order[rank[k-1].tile]=k;
    list(f,[&](const Entry& e){
      if(!order[e.tap]||((flags&1)&&e.bright<2)||((flags&2)&&e.exposed<2)||
          ((flags&32)&&e.paired)||((flags&64)&&e.bright!=2))return;
      if(!value)value=f.first(top);
      if(!value||f.exhausted)return;
      int score=8+f.solve(e.mask(),4,depth-1);
      if(f.exhausted||score/8<value/8||((flags&128)&&score<value)||
         ((flags&256)&&score/8<depth))return;
      int merit=((score*65+e.exposed)*65+65-order[e.tap]);
      if(merit>best){
        best=merit;answer=e.tap;
        if(selected)*selected=e.mask();
      }
    });
    return f.exhausted?-1:answer;
  }
};
} // namespace lane
