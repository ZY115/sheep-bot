// Compare closure search with ordinary one-click-at-a-time recursion.
// The reference gets only immediate blockers, never transitive closure.
#include "screen.hpp"
#include "gpu/frontier.hpp"
#include "gpu/rescue.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
namespace {
using lane::Frontier;
using Set=Frontier::Set;
using std::vector;
struct Board {
  int n=0,held[6]{},kind[18]{};
  Set parents[18]{};
  vector<int> values;
  int after(Set used,int slots,int depth){
    int& stored=values[used];
    if(stored)return stored;
    int best=7-slots;
    if(depth)for(int i=0;i<n;i++){
      Set b=Set(1)<<i;
      if((used&b)||(parents[i]&~used))continue;
      int& c=held[kind[i]];
      const bool hit=c==2;
      if(!hit&&slots==6)continue;
      c=hit?0:c+1;
      best=std::max(best,8*hit+after(used|b,slots+1-3*hit,depth-hit));
      c=hit?2:c-1;
    }
    return stored=best;
  }
};
}
int main(){
  std::mt19937 gen(118234105);
  int tested=0,stopped=0,flat=0,probes=0,improved=0;
  for(int k=0;k<16000;k++){
    Frontier q;
    lane::Closures<__uint128_t> wide;
    Board r;
    q.size=r.n=1+gen()%14;
    wide.size=r.n+64;
    q.horizon=1+gen()%5;q.limit=1000000;
    int types=3+gen()%4;
    int n=gen()%7;
    while(q.occupied<n){
      int t=gen()%types;
      if(q.bar[t]<2){++q.occupied;++q.bar[t];++r.held[t];}
    }
    wide.occupied=q.occupied;wide.horizon=q.horizon;wide.limit=q.limit;
    std::copy_n(q.bar,6,wide.bar);
    auto addr=[](int i){return i+(i%2?0:64);};
    for(int i=0;i<r.n;++i){
      r.kind[i]=gen()%types;
      if(k%4)for(int j=0;j<i;++j)if(gen()%7==0)r.parents[i]|=Set(1)<<j;
      q.add(i,r.kind[i],r.parents[i]);
      __uint128_t mapped=0;
      for(int j=0;j<i;++j)if(r.parents[i]>>j&1)mapped|=wide.bit(addr(j));
      wide.add(addr(i),r.kind[i],mapped);
    }
    r.values.resize(1u<<r.n);
    for(int i=0;i<r.n;i++){
      int result=q.first(i);
      if(wide.first(addr(i))!=result)throw std::runtime_error("high mask");
      int& c=r.held[r.kind[i]];
      if(r.parents[i]||(n==6&&c!=2)){
        if(result)throw std::runtime_error("illegal");
        ++stopped;continue;
      }
      bool hit=c==2;
      c=hit?0:c+1;
      int expected=8*hit+r.after(Set(1)<<i,n+1-3*hit,q.horizon-hit);
      if(k<8000&&r.n<=11){
        anticipate::Gain gain;
        if(!anticipate::Gain::calculate(q,i,types,result,1000000,gain))
          throw std::runtime_error("missing marginal");
        for(int t=0;t<types;++t){
          Board extra=r;
          extra.parents[r.n]=Set(1)<<i;
          extra.kind[r.n]=t;
          extra.n=r.n+1;
          extra.values.assign(1u<<extra.n,0);
          int full=8*hit+extra.after(Set(1)<<i,n+1-3*hit,q.horizon-hit);
          if(full/8-expected/8!=gain.extra[t])throw std::runtime_error("extra tile mismatch");
          ++probes;improved+=full/8>expected/8;
        }
      }
      c=hit?2:c-1;
      if(result!=expected)throw std::runtime_error("closure mismatch "+std::to_string(k)+
                 " action "+std::to_string(i)+" scores "+std::to_string(result)+"/"+std::to_string(expected));
      ++tested;flat+=k%4==0;
    }
  }
  Frontier q;
  q.horizon=3;q.size=64;q.limit=1;
  for(int i=0;i<64;i++)q.add(i,i%2,0);
  if(q.first(63)||!q.exhausted)throw std::runtime_error("budget");
  std::cout<<probes<<" marginal comparisons, "<<improved<<" beneficial bonuses\n";
  std::cout<<tested<<" legal first choices ("<<flat<<" flat), "<<stopped<<" illegal, 16000 DAGs, cutoff checked\n";
}
