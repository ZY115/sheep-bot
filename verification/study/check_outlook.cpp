// Independent state-space check of the bright-only formula. Tries every
// next card including distractions, with no greedy elimination assumptions.
#include "gpu/features.h"
#include "gpu/outlook.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <iostream>
using namespace lane;
namespace {
constexpr int colors=5,limit=5;
int values[243*limit*limit*limit*limit*limit];
int index(const Stats& q){
  int key=0;
  for(int i=0;i<colors;++i)key=key*3+q.held[i];
  for(int i=0;i<colors;++i)key=key*limit+q.free[i];
  return key;
}
void pick(Stats& q,int i,int count){
  q.free[i]-=count;
  q.slot-=q.held[i];q.held[i]=(q.held[i]+count+3)%3;q.slot+=q.held[i];
}
int solve(Stats& q){
  int& stored=values[index(q)];
  if(stored)return stored;
  int best=7-q.slot; // maximize clears first, then minimize remaining occupancy
  for(int i=0;i<colors;++i)if(q.free[i]&&(q.slot<6||q.held[i]==2)){
    pick(q,i,1);
    best=std::max(best,solve(q)+(q.held[i]?0:8));
    pick(q,i,-1);
  }
  return stored=best;
}
}
int main(){
  Stats q{};q.types=colors;
  int checked=0,blocked=0;
  for(int h=0;h<243;++h){
    q.slot=0;
    for(int j=0,x=h;j<colors;j++,x/=3)q.slot+=(q.held[j]=x%3);
    if(q.slot>6)continue;
    for(int d=0;d<3125;++d){
      for(int j=0,x=d;j<colors;j++,x/=limit)q.free[j]=x%limit;
      for(int i=0;i<colors;++i)if(q.free[i]&&(q.slot<6||q.held[i]==2)){
        Action a{};a.type=i;
        auto o=outlook(q,a,false);
        pick(q,i,1);int exact=solve(q);pick(q,i,-1);
        if(o.budget()!=exact/8||o.remaining()!=7-exact%8||o.possible()!=(exact>=8))
          throw std::logic_error("inventory proof failed");
        ++checked;blocked+=!o.possible();
      }
    }
  }
  std::cout<<checked<<" first moves checked, "<<blocked<<" have no further bright-only triple\n";
}
