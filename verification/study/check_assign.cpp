#include "core.hpp"
#include "gpu/assign.hpp"
#include <iostream>
int main(){
  using namespace sheep;
  Rng r(2609047);
  int hits=0;
  const int n=50000;
  int trials=0;
  for(int i=0;i<n;i++){
    const int k=1+r.below(face::T),m=1+r.below(MAXN);
    std::vector<int8_t> original(m);
    for(auto& t:original)t=int8_t(r.below(k));
    face::Assignment adj;
    adj.kinds=k;adj.fraction=1;
    for(int j=0;j<m;++j)if(!r.below(7)){
      face::Entry e{};e.offset=j;
      double sum=0;
      for(int t=0;t<k;++t)sum+=e.probability[t]=float(r.real());
      if(sum<=0)return 6;
      for(int t=0;t<k;++t)e.probability[t]/=float(sum);
      adj.entries.push_back(e);
    }
    Rng copy=r;
    auto a=original,b=original;
    adj.apply(a.data(),m,r);
    adj.apply(b.data(),m,r);
    if(a!=b||r.next()!=copy.next())return 2;
    std::sort(a.begin(),a.end());
    std::sort(original.begin(),original.end());
    if(a!=original)return 3;
    adj.entries.clear();
    adj.kinds=2;adj.entries.push_back({1,{.125f,.875f}});
    int8_t bag[2]={0,1};
    adj.apply(bag,2,r);
    hits+=bag[1]==1;++trials;
    r.next();
  }
  std::cout<<trials<<" deterministic multiset checks, "<<hits<<" of "<<n<<" events at p=.875\n";
  return std::abs(hits/double(n)-.875)<.01?0:4;
}
