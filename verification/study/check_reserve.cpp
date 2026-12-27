// Independent brute-force reachability test for the reserve exchange lemma.
// Only the legality proof is tested. Search heuristics remain approximate.
#include "tree.hpp"
#include "variants.hpp"
#include "gpu/guide.hpp"
#include "reserve.hpp"
#include <iostream>
#include <bit>
using namespace sheep;
namespace {
struct Boardlet {
  int n,k,top[18]{},below[18]{},label[18]{},base[8]{};
  std::vector<int8_t> wins;
  int64_t visited=0,dominated=0,pruned=0;
  bool solve(int gone){
    if(gone==(1<<n)-1)return true;
    int8_t& answer=wins[gone];
    if(answer>=0)return answer;
    reserve::Rule rule{};
    for(int i=0;i<k;++i)rule.bar[i]=base[i];
    for(int j=0;j<n;++j)if(gone>>j&1)
      rule.bar[label[j]]=(rule.bar[label[j]]+1)%3;
    int occupied=0;
    for(int i=0;i<k;++i)occupied+=rule.bar[i];
    if(occupied>6)std::abort();
    int open=0;
    for(int j=0;j<n;++j)if(!(gone>>j&1)&&!(top[j]&~gone)){
      if(!below[j])++rule.stock[label[j]];
      if(occupied<6||rule.bar[label[j]]==2)open|=1<<j;
    }
    int mask=open;
    if(occupied<6){
      for(int b=open;b;b&=b-1){
        int j=std::countr_zero(unsigned(b));
        if(!below[j]&&rule.locked(label[j]))mask&=~(1<<j);
      }
      if(!mask)mask=open;
    }
    bool all=false,reduced=false;
    for(int b=open;b;b&=b-1){
      int j=b&-b;
      bool solved=solve(gone|j);
      all|=solved;reduced|=solved&&bool(mask&j);
    }
    ++visited;dominated+=open!=mask;pruned+=std::popcount(unsigned(open^mask));
    if(all!=reduced)std::abort();
    answer=int8_t(all);return all;
  }
};
}
int main(){
  Rng r(3419141);int64_t visited=0,dominated=0,pruned=0;
  const int games=12000;
  for(int g=0;g<games;++g){
    Boardlet b;
    b.k=3+r.below(4);
    int m=b.k*3,slot=2+r.below(5);
    std::vector<int> deck;
    for(int j=0;j<m;j++)deck.push_back(j/3);
    for(int j=0;j<m;j++)std::swap(deck[j],deck[j+r.below(m-j)]);
    for(int j=0;j<slot;j++)b.base[deck[j]]=(b.base[deck[j]]+1)%3;
    b.n=m-slot;
    for(int i=0;i<b.n;++i){
      b.label[i]=deck[slot+i];
      if(i&&r.below(4))for(int l=0;l<1+int(i%3==0);++l){
        int upper=r.below(i);
        b.top[i]|=1<<upper;b.below[upper]|=1<<i;
      }
    }
    b.wins.resize(1<<b.n,-1);b.solve(0);
    visited+=b.visited;dominated+=b.dominated;pruned+=b.pruned;
  }
  std::cout<<games<<" boards, "<<visited<<" states, "<<dominated
           <<" reduced, "<<pruned<<" actions removed, zero mismatches\n";
}
