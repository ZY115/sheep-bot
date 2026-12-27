// Blind decisions in a small set of indistinguishable contact graphs.
// Only currently seen faces participate. After every turn the branching
// variable is the set of newly lit positions, never a concealed symbol.
#pragma once
#include "frontier.hpp"
#include <array>
#include <algorithm>
#include <stdexcept>
#include <numeric>
namespace lane {
struct Uncertain {
  using Bits=Frontier::Set;
  using Worlds=unsigned;
  static constexpr int N=64,W=16;
  static Bits bit(int i){return Bits(1)<<i;}
  static int pop(Bits b){return std::popcount(b);}
  static int first(Bits b){return std::countr_zero(b);}
  static Bits square(const Pos& a,const Pos& b){
    if(!Board::overlap(a,b))return 0;
    const int x=std::max(0,b.x-a.x),r=std::min(8,8+b.x-a.x);
    Bits row=(bit(r-x)-1)<<x,area=0;
    for(int y=std::max(0,b.y-a.y);y<std::min(8,8+b.y-a.y);++y)
      area|=row<<(8*y);
    return area;
  }
  struct Graph {Bits above[N]{};};
  std::array<Graph,W> g{};
  int n=0,worlds=0,edges=0,slots=0;
  Bits all=0,lit=0,suits[K]{},hidden[N]{};
  int held[K]{},kind[N]{};
  bool valid(const Graph& a,const View& v)const{
    Bits done=0;
    while(done!=all){
      Bits old=done;
      for(Bits x=all^done;x;x&=x-1){
        int k=first(x);
        if(!(a.above[k]&~done))done|=bit(k);
      }
      if(old==done)return false;
    }
    for(int i=0;i<n;++i)if(g[0].above[i]!=a.above[i]){
      Bits occ=0;
      for(Bits x=a.above[i];x;x&=x-1)occ|=square(v.pos[i],v.pos[first(x)]);
      if(occ!=hidden[i])return false;
    }
    return true;
  }
  // This enumerates all strict contact orders with identical exposed
  // square cells. A reversed relation must have zero exposed intersection
  // on the upper face. It may not change anybody else's visible mask.
  bool prepare(const View& v,int maxEdges){
    n=int(v.pos.size());
    if(n<2||n>N||v.type.size()!=v.pos.size()||v.lit.size()!=v.pos.size()||
       v.bar.size()>=7||maxEdges<1||maxEdges>4)return false;
    all=~Bits(0)>>(64-n);
    for(int t:v.bar){if(t<0||t>=K||++held[t]>2)return false;++slots;}
    for(int i=0;i<n;++i){
      int t=kind[i]=v.type[i];
      if(t<0||t>=K)return false;
      suits[t]|=bit(i);
      if(v.lit[i])lit|=bit(i);
      const auto& p=v.pos[i];
      for(int j=0;j<n;++j)if(i!=j&&Board::overlap(p,v.pos[j])){
        const auto& q=v.pos[j];
        if(p.z==q.z)return false;
        if(p.z<q.z){
          hidden[i]|=square(p,q);
          g[0].above[i]|=bit(j);
        }
      }
      if(bool(v.lit[i])!=!hidden[i]||hidden[i]==~Bits(0))return false;
    }
    std::array<std::pair<int,int>,4> changes;
    for(int j=0;j<n;++j)for(Bits x=g[0].above[j]&~lit;x;x&=x-1){
      int i=first(x);
      if(square(v.pos[i],v.pos[j])&~hidden[i])continue;
      if(edges==maxEdges)return false;
      changes[edges++]={i,j};
    }
    if(!edges)return false;
    worlds=1;
    for(int s=1;s<(1<<edges);++s){
      Graph& a=g[worlds];a=g[0];
      for(int k=0;k<edges;++k)if((s>>k)&1){
        auto [i,j]=changes[k];
        a.above[j]^=bit(i);a.above[i]|=bit(j);
      }
      if(valid(a,v))++worlds;
    }
    return worlds>1;
  }
  Bits light(Bits used,int w)const{
    Bits free=lit&~used;
    for(Bits x=all&~(used|lit);x;x&=x-1){
      int k=first(x);
      if(!(g[w].above[k]&~used))free|=bit(k);
    }
    return free;
  }
  struct Entry {Bits used;Worlds worlds;int goal;bool possible;};
  static constexpr int Cache=512;
  std::array<Entry,Cache> memo{};
  int left=0;
  bool exceeded=false;
  int old(Bits used,int k)const{return (held[k]+pop(used&suits[k]))%3;}
  // All worlds in one node share the full history of lighting observations.
  // Equal used masks imply the same hand, triple count and remaining actions
  // within each world. No different observation histories may be merged by
  // dropping the set of still possible worlds from the memo key.
  bool can(Bits used,Worlds live,int goal,int tray,int done){
    if(done>=goal)return true;
    if(left<=0){exceeded=true;return false;}
    std::uint64_t key=(used^(std::uint64_t(live)*0x517cc1b727220a95ull))*0x9e3779b97f4a7c15ull;
    auto& hit=memo[key>>55];
    if(hit.worlds==live&&hit.used==used&&hit.goal==goal)return hit.possible;
    --left;
    auto store=[&](bool answer){hit={used,live,goal,answer};return answer;};
    Bits free=light(used,std::countr_zero(live));
    Worlds same=0;
    for(auto s=live;s;s&=s-1)if(light(used,std::countr_zero(s))==free)same|=s&-s;
    if(same!=live){
      bool a=can(used,same,goal,tray,done);
      return store(a&&can(used,live^same,goal,tray,done));
    }
    int groups=0;
    bool fits=false;
    Bits priority[3]{};
    for(Bits q=free;q;){
      int t=kind[first(q)],h=old(used,t),f=pop(q&suits[t]);
      groups+=(h+f)/3;
      fits|=h+f>=3&&3-h<=7-tray;
      if(tray<6||h==2)priority[h]|=q&suits[t];
      q&=~suits[t];
    }
    if(fits&&groups+done>=goal)return store(true);
    for(int h=2;h>=0;--h)for(Bits options=priority[h];options;options&=options-1){
      int clears=h==2;
      if(can(used|(options&-options),live,goal,tray+1-3*clears,done+clears))return store(true);
      if(exceeded)return false;
    }
    return store(false);
  }
  bool permits(int i,Worlds live,int goal){
    const int hit=held[kind[i]]==2;
    return (lit&bit(i))&&(slots<6||hit)&&can(bit(i),live,goal,slots+1-3*hit,hit);
  }
  // Prefer a plan that can secure more clears before any new symbols have
  // to be trusted. Evaluate the original choice first. Any budget overrun
  // keeps it, even if another round has proved a difference already.
  template<class List>int nominate(const List& list,int horizon,int budget,bool separate=false){
    left=budget;
    Worlds active=(1u<<worlds)-1;
    for(int d=horizon;d>=1;--d)for(auto c:list){
      bool ok=true;
      if(separate){
        for(int w=0;w<worlds&&ok;++w)ok=permits(c.tile,1u<<w,d);
      }else ok=permits(c.tile,active,d);
      if(exceeded)return -1;
      if(ok)return c.tile==list.front().tile?-1:c.tile;
    }
    return -1;
  }
};
struct HiddenOrder {
  int depth=0,limit=3,work=256,from=3,flags=0;
  template<class Get>void configure(Get get){
    depth=get("STUDY_AMBIGUITY",0);
    limit=get("STUDY_AMBIG_EDGES",3);
    work=get("STUDY_AMBIG_WORK",256);
    from=get("STUDY_AMBIG_FROM",3);
    flags=get("STUDY_AMBIG_FLAGS",0);
    if(depth<0||depth>4||limit<1||limit>4||work<1||work>100000||from<0||
       from>6||flags<0||flags>3)throw std::invalid_argument("bad uncertain order settings");
  }
  template<class List>int nominate(const View& v,const List& actions,bool& wait)const{
    if(!depth||int(v.bar.size())<from||actions.size()<2||v.pos.size()>64)return -1;
    Uncertain game;
    if(!game.prepare(v,limit))return -1;
    wait=(flags&1)!=0;
    return game.nominate(actions,depth,work,(flags&2)!=0);
  }
};
} // namespace lane
