// Independent exhaustive oracle for the minimal first-clear sets.
// Walk one legal tap at a time. No closure, critical sets or support
// pruning is used to construct a trajectory in this reference search.
#include "screen.hpp"
#include "gpu/exits.hpp"
#include <iostream>
#include <random>
namespace {
using F=lane::Frontier;
using W=F::Set;
struct Reference {
  int n=0,k=0,h[8]{},type[16]{};
  W depends[16]{};
  std::vector<unsigned char> reached;
  std::vector<std::pair<W,int>> hit;
  void play(W used,int tray){
    if(reached[used])return;
    reached[used]=1;
    for(int i=0;i<n;++i){
      W b=W(1)<<i;
      if((used&b)||(depends[i]&~used))continue;
      int t=type[i];
      if(h[t]==2)hit.emplace_back(used|b,t);
      else if(tray<6){
        ++h[t];play(used|b,tray+1);--h[t];
      }
    }
  }
  void check(int pick,int tray,const F& fg){
    W start=W(1)<<pick;
    std::fill(reached.begin(),reached.end(),0);
    hit.clear();
    int last=h[type[pick]];
    h[type[pick]]=(last+1)%3;
    play(start,tray+1-3*(last==2));
    h[type[pick]]=last;
    std::sort(hit.begin(),hit.end());
    W free=0;
    for(int j=0;j<n;++j)if(j!=pick&&!(depends[j]&~start))free|=W(1)<<j;
    lane::Exits e;e.examine(fg,pick,free);
    W any=0,each=0;
    int shortest=8,farthest=0,count=0,bright=0,ways[8]{},minimum[8];
    std::fill_n(minimum,k,8);
    std::vector<W> minimal;
    for(auto [used,t]:hit){
      W u=used^start;
      if(std::any_of(minimal.begin(),minimal.end(),[&](W v){return (v&u)==v;}))continue;
      minimal.push_back(u);
      if(!count)each=u;else each&=u;
      any|=u;
      int n=std::popcount(u);
      minimum[t]=std::min(minimum[t],n);
      ++ways[t];bright+=!(u&~free);++count;
      shortest=std::min(shortest,n);farthest=std::max(farthest,n);
    }
    if(count!=e.ways||each!=e.mandatory||any!=e.optional||shortest!=e.shortest||
       farthest!=e.largest||bright!=e.brightWays||(any&free)!=e.starts)
      throw std::logic_error("first-clear support not minimal");
    for(int j=0;j<k;++j)
      if(ways[j]!=e.number[j]||minimum[j]!=e.sizes[j])throw std::logic_error("suit");
  }
};
}
int main(){
  std::mt19937 rnd(19162317);
  int checks=0;
  for(int u=0;u<40000;++u){
    Reference b;
    F graph;
    b.k=3+rnd()%5;
    graph.size=b.n=1+rnd()%13;
    int tray=rnd()%7;
    while(graph.occupied<tray){
      int t=rnd()%b.k;
      if(b.h[t]<2){++b.h[t];++graph.bar[t];++graph.occupied;}
    }
    for(int i=0;i<b.n;++i){
      b.type[i]=rnd()%b.k;
      if(u%5)for(int j=0;j<i;++j)if(rnd()%(3+u%6)==0)b.depends[i]|=W(1)<<j;
      graph.add(i,b.type[i],b.depends[i]);
    }
    b.reached.resize(1<<b.n);
    for(int j=0;j<b.n;++j)if(!b.depends[j]&&(tray<6||b.h[b.type[j]]==2)){
      b.check(j,tray,graph);++checks;
    }
  }
  std::cout<<checks<<" choices on 40000 graphs, minimal sets agree\n";
}
