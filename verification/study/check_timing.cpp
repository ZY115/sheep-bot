// Independent permutation check for the fixed-set timing optimizer.
#include "guess.hpp"
#include "tree.hpp"
#include "gpu/flow.hpp"
#include <iostream>
#include <random>
using namespace lane;

int main(){
  std::mt19937 random(10708182);
  int cases=0,changed=0,improved=0;
  long long tested=0;
  while(cases<30000){
    View v;
    int held[K]={};
    const int slot=random()%7,n=2+random()%5,m=3+random()%5;
    for(int i=0;i<slot;){
      int t=random()%m;
      if(held[t]==2)continue;
      ++held[t];v.bar.push_back(t);++i;
    }
    for(int i=0;i<n;++i)v.type.push_back(random()%m);
    if(slot==6&&held[v.type[0]]<2)continue;
    std::vector<int> line(n-1);std::iota(line.begin(),line.end(),0);
    if(!Flow::robust(v,line,n-1))continue;
    line.push_back(n-1);
    auto cost=[&](const std::vector<int>& p){
      int types[6];
      for(int i=0;i<n;++i)types[i]=v.type[p.at(i)];
      return Timing::cost(types,n,held,slot);
    };
    int original=cost(line),best[2]={original,original};
    auto perm=line;
    do{
      if(slot==6&&held[v.type[perm[0]]]!=2)continue;
      int value=cost(perm);
      best[0]=std::min(value,best[0]);
      if(perm.front()==0)best[1]=std::min(value,best[1]);
      ++tested;
    }while(std::next_permutation(perm.begin(),perm.end()));
    for(int fix:{0,1}){
      auto order=Timing::arrange(v,line,fix);
      if((fix&&order.front()!=0)||cost(order)!=best[fix]||best[fix]>=1000000)
        throw std::logic_error("not optimal");
      if(order!=line)++changed;
      if(best[fix]<original)++improved;
      for(int i=0;i<n;i++)for(int j=0;j<i;j++)
        if(v.type[order[i]]==v.type[order[j]]&&order[i]<order[j])
          throw std::logic_error("unstable");
      std::sort(order.begin(),order.end());
      if(order!=line)throw std::logic_error("not a permutation");
    }
    ++cases;
  }
  if(!improved||changed!=improved)throw std::logic_error("unnecessary reorder");
  std::cout<<cases<<" sets x 2, "<<tested<<" schedules, "<<changed<<" improved\n";
}
