// Compare the closure test to legal tap pairs using direct blockers only.
// Check deliberately missing or reordered confirmations on a fresh view.
#include "screen.hpp"
#include "gpu/substitute.hpp"
#include "gpu/trail.hpp"
#include <random>
#include <iostream>
#include <set>
#include <array>

using F=lane::Frontier;
using S=lane::Substitute;
using Bits=F::Set;
using Key=std::array<Bits,6>;
void check(bool ok){if(!ok)throw std::logic_error("substitute mismatch");}
struct Tile{int tile;};
int main(int argc,char**argv){
  const int games=argc>1?std::stoi(argv[1]):40000;
  std::mt19937 rng(202612274);
  int64_t tries=0,total=0,confirmed=0,spares=0,missing=0,skipped=0,more=0;
  for(int r=0;r<games;++r){
    int kinds=3+rng()%8,n=4+rng()%18;
    if(r%113==0)n=64;
    int occupied=r%8==0?4:r%8==1?6:5;
    int bar[16]{},kind[64]{};
    Bits need[64]{},open=0;
    sheep::View v;
    F f;
    f.size=n;f.occupied=occupied;
    for(int k=0;k<occupied;){
      int t=rng()%kinds;
      if(bar[t]==2)continue;
      ++bar[t];++f.bar[t];++k;
      v.bar.push_back(t);
    }
    for(int i=0;i<n;++i){
      int t=kind[i]=rng()%kinds;
      if(i>1&&rng()%4){
        int count=1+int(rng()%4==0)+int(rng()%8==0);
        while(count--)need[i]|=Bits(1)<<(rng()%i);
      }
      if(!need[i])open|=Bits(1)<<i;
      f.add(i,t,need[i]);
      v.type.push_back(t);
      v.pos.push_back({i%8*8,i/8*8,1000-i});
      v.lit.push_back(!need[i]);
    }
    std::set<Key> expected,got;
    if(occupied==5)for(int i=0;i<n;++i){
      if(need[i]||bar[kind[i]]==2)continue;
      int bright=bar[kind[i]],revealed=0;
      for(int j=0;j<n;++j){
        bright+=!need[j]&&kind[j]==kind[i];
        revealed+=need[j]&&!(need[j]&~(Bits(1)<<i));
      }
      for(int j=0;j<n;++j){
        ++tries;
        if(!need[j]||(need[j]&~(Bits(1)<<i))||bar[kind[j]]!=2)continue;
        Bits fallback=0;
        for(int h=0;h<n;++h)if(!need[h]&&kind[j]==kind[h])fallback|=Bits(1)<<h;
        if(fallback)expected.insert({Bits(i),Bits(j),Bits(revealed),Bits(bright),Bits(bar[kind[i]]),fallback});
      }
    }
    S::list(f,[&](const S::Entry& e){
      ++total;
      got.insert({Bits(e.tap),Bits(e.goal),Bits(e.exposed),Bits(e.bright),Bits(e.paired),e.spare});
      check(!(e.spare&e.mask())&&bool(e.spare));
      int tray=occupied+1;
      check(tray==6);
      for(Bits mask=e.spare;mask;mask&=mask-1){
        int spare=F::firstBit(mask);
        check((open&F::bit(spare))&&bar[kind[spare]]==2&&tray+1-3==4);
        ++spares;
      }
      lane::Trail plan;
      plan.begin(v,2);
      plan.commit(v,e.tap,e.mask());
      auto missed=plan;check(!missed.resume(v));++skipped;
      sheep::View next;
      next.bar=v.bar;next.bar.push_back(v.type[e.tap]);
      next.past.push_back(v.pos[e.tap]);next.pastType.push_back(v.type[e.tap]);
      std::vector<Tile> candidates;
      int take=-1;
      for(int j=n-1;j>=0;--j)if(j!=e.tap&&!(need[j]&~F::bit(e.tap))){
        if(j==e.goal)take=int(next.type.size());
        next.pos.push_back(v.pos[j]);next.type.push_back(v.type[j]);
        next.lit.push_back(true);
        if(bar[kind[j]]==2||((kind[j]==kind[e.tap])&&bar[kind[j]]==1))
          candidates.push_back({int(next.type.size())-1});
      }
      check(take>=0&&plan.resume(next));
      auto absent=plan;
      check(plan.follow(next,candidates)==take);++confirmed;
      next.lit[take]=false;
      check(absent.follow(next,candidates)==-1&&absent.pending.empty());++missing;
      if(e.exposed>1)++more;
    });
    check(expected==got);
  }
  std::cout<<games<<" graphs "<<tries<<" pairs "<<total<<" options "<<more<<" multiple"
           <<" "<<spares<<" fallbacks "<<confirmed<<" confirmations "<<missing<<" unavailable "
           <<skipped<<" skipped, all checks passed\n";
}
