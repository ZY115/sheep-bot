// Maximum number of triples up to a horizon, then smallest tray.
// The graph is a partial observation. The search is exact on that graph,
// conditional on no other blockers. A newly lit tile still needs a fresh
// screen confirmation. The unobserved graph is never queried here.
#pragma once
#include "skyline.hpp"
#include <bit>
#include <cstdint>
namespace lane {
template<class Word> struct Closures {
  using Set=Word;
  struct Entry { Set mask; int score; };
  static constexpr int Capacity=8*sizeof(Set),Slots=1024;
  static Set bit(int i){return Set(1)<<i;}
  static int count(Set s){
    int n=std::popcount(std::uint64_t(s));
    if constexpr(Capacity>64)n+=std::popcount(std::uint64_t(s>>64));
    return n;
  }
  static int firstBit(Set s){
    if constexpr(Capacity>64)if(!std::uint64_t(s))return 64+std::countr_zero(std::uint64_t(s>>64));
    return std::countr_zero(std::uint64_t(s));
  }
  Set closure[Capacity]{},color[K]{};
  int suit[Capacity]{},bar[K]{},active[K]{},types=0;
  int size=0,occupied=0,horizon=0,limit=0;
  Set enabled=0;
  Entry cache[Slots]{};
  bool exhausted=false;

  // Call on an empty Frontier. Parents have already been added.
  void add(int i,int t,Set parents,bool known=true){
    suit[i]=t;
    if(!known||(parents&~enabled))return;
    if(!color[t])active[types++]=t;
    color[t]|=bit(i);enabled|=bit(i);
    Set all=bit(i);
    for(Set a=parents;a;a&=a-1)all|=closure[firstBit(a)];
    closure[i]=all;
  }
  bool prepare(const View& v,const Skyline& graph,int d,int nodes,bool litOnly=false){
    if(graph.n>Capacity||graph.n<=0||d<1)return false;
    size=graph.n;occupied=int(v.bar.size());horizon=d;limit=nodes;
    for(int t:v.bar)++bar[t];
    for(int i:graph.order)if(i<size){
      Set parents=0;
      for(int j:graph.above[i])if(j<size)parents|=bit(j);
      add(i,v.type[i],parents,v.lit[i]?parents==0:(!litOnly&&parents!=0));
    }
    return true;
  }
  // With the same starting tray and chosen mask, the tray and number
  // of hits are fixed. Cache hashes are only indices, not equality tests.
  int solve(Set taken,int tray,int depth){
    int best=7-tray;
    if(!depth)return best;
    std::uint64_t key=std::uint64_t(taken);
    if constexpr(Capacity>64)key^=std::uint64_t(taken>>64)*0xd1b54a32d192ed03ull;
    Entry& e=cache[((key^(key>>29))*0x9e3779b97f4a7c15ull)>>54];
    if(e.mask==taken&&e.score)return e.score;
    if(!limit){exhausted=true;return 0;}
    --limit;
    const int room=7-tray;
    const int bound=8*depth+7-std::max(0,tray-2*depth);
    for(int k=0;k<types&&best<bound&&!exhausted;++k){
      const int t=active[k];
      const Set group=color[t]&~taken;
      const int need=3-(bar[t]+count(taken&color[t]))%3;
      if(need>room||count(group)<need)continue;
      // Any actions before the first triple that are not required for
      // its targets can be replayed just afterwards. This cannot increase
      // the earlier occupancy peak. Try only unions of ancestor sets.
      auto visit=[&](Set use){
        int length=count(use);
        if(length>room||count(use&group)!=need)return;
        // If another color completes first, its own closure covers it.
        for(Set rest=use&~group;rest;){
          int u=suit[firstBit(rest)];
          if((bar[u]+count(taken&color[u]))%3+count(use&color[u])>=3)return;
          rest&=~color[u];
        }
        best=std::max(best,8+solve(taken|use,tray+length-3,depth-1));
      };
      for(Set a=group;a&&best<bound&&!exhausted;a&=a-1){
        Set x=closure[firstBit(a)]&~taken;
        if(need==1){visit(x);continue;}
        if(count(x)>room)continue;
        for(Set b=a&(a-1);b&&best<bound&&!exhausted;b&=b-1){
          Set y=x|(closure[firstBit(b)]&~taken);
          if(need==2){visit(y);continue;}
          if(count(y)>room)continue;
          for(Set c=b&(b-1);c&&best<bound&&!exhausted;c&=c-1)
            visit(y|(closure[firstBit(c)]&~taken));
        }
      }
    }
    if(exhausted)return 0;
    e={taken,best};
    return best;
  }
  // Return 8 * clears + free space, including the specified first click.
  // A zero result means unsupported or undecided, never a negative proof.
  int first(int i){
    if(exhausted||i<0||i>=size||closure[i]!=bit(i))return 0;
    const int hit=bar[suit[i]]==2,n=occupied+1-3*hit;
    if(n>=7)return 0;
    int score=solve(bit(i),n,horizon-hit);
    return exhausted?0:score+8*hit;
  }
};
using Frontier=Closures<std::uint64_t>;
} // namespace lane
