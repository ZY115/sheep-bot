// Post-game full-information proof. No solver access, no partial graph.
// Within a first-clear closure, an equivalent face can replace a target
// if its prerequisites are already included and all dependents of the
// old target require the new target too.
#pragma once
#include "certificate.hpp"
#include <bit>
namespace certificate {
struct ExchangeJudge:Judge {
  Set descendant[N]{};
  vector<int> prefer[N];
  size_t limit;
  bool prune;
  int64_t removed=0,offers=0,hidden=0;
  explicit ExchangeJudge(const vector<Tile>& input,size_t maxDead=8000000,bool enabled=true):
    Judge(input),limit(maxDead),prune(enabled){
    if(!prune)return;
    for(int j=0;j<n;++j)deps[j].each([&](int i){
      if(i!=j)descendant[i].add(j);
    });
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(kind[i]==kind[j]&&i!=j){
      if((descendant[i]&descendant[j])!=descendant[i])continue;
      if(descendant[i]==descendant[j]&&j>i)continue;
      // If j itself is an ancestor, every prefix containing i already
      // contains j, or has spent it before this state.
      if(!deps[i].has(j))prefer[i].push_back(j);
    }
  }

  bool replaceable(const State& s,const Set& used){
    bool drop=false;
    used.each([&](int i){
      if(drop)return;
      for(int j:prefer[i]){
        if(!s.rem.has(j)||used.has(j))continue;
        Set need=deps[j]&s.rem;
        need.drop(j);
        if((need&used)==need){
          drop=true;
          hidden+=need.count()>0;
          return;
        }
      }
    });
    return drop;
  }

  Status prove(const State& s,int depth=0){
    if(!s.n){require(!s.tray);return Live;}
    auto at=memo.find(s.rem);
    if(at!=memo.end())return at->second?Live:Dead;
    if(!budget)return Unknown;
    --budget;++nodes;
    auto& moves=pool[depth];
    expand(s,moves);
    for(const auto& turn:moves){
      ++offers;
      if(prune&&replaceable(s,turn.used)){++removed;continue;}
      auto next=s;
      turn.used.each([&](int j){next.take(j,kind[j]);});
      auto child=prove(next,depth+1);
      if(child==Unknown)return Unknown;
      if(child==Live){
        auto remain=s.rem;
        turn.used.each([&](int j){
          auto p=memo.emplace(remain,short(j+1));require(p.first->second>0);
          remain.drop(j);
        });
        return Live;
      }
    }
    if(memo.size()<limit)memo.emplace(s.rem,0);
    return Dead;
  }
};
} // namespace certificate
