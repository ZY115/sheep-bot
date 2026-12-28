#pragma once
#include "frontier.hpp"
#include "capacity.h"

namespace lane {
struct Space : Capacity {
  static_assert(K==20&&Width==Frontier::Capacity&&ProofFeatures==Columns);
  int column[MAXN];
  bool wide=false;
  // No action is promoted on an incomplete calculation. Empty feature rows
  // distinguish missing support from a known inability to clear a group.
  bool evaluate(const Frontier& graph,int groups){
    for(int i=0;i<graph.size;++i){
      closure[i]=graph.closure[i];
      if(closure[i]==bit(i)&&(graph.occupied<6||graph.bar[graph.suit[i]]==2))legal|=bit(i);
    }
    if(!legal)return false;
    // After any legal tap, even an unrelated one, three bright suits
    // still suffice at capacity five when starting with at most one card.
    if(graph.occupied<=1&&groups>=3){
      for(auto& x:out)x=legal;
      return true;
    }
    int room=7-graph.occupied;
    for(int u=0;u<K;++u){
      int n=graph.bar[u];
      for(Bits p=graph.color[u];p;p&=p-1)n+=closure[first(p)]==(p&-p);
      bright+=n/3;
    }
    for(int u=0;u<K;++u){
      color[u]=graph.color[u];
      enumerate(u,graph.bar[u],room);
      if(num>Limit)return false;
    }
    if(bright>=3){extend();return true;}
    for(int i=0;i<num;++i){
      const auto& a=records[i];
      if(!a.initial)continue;
      Allowed x=open(a,room);
      if(!x.free)continue;
      put(0,x);
      for(int j=0;j<num;++j){
        pair(a,x,records[j],room);
        if(out[8]==legal)return true;
      }
    }
    return true;
  }
  bool read(const View& v,const Skyline& sky){
    if(sky.n>Width){
      int groups=0;
      for(int k=0;k<K;++k)groups+=(sky.q.free[k]+sky.q.held[k])/3;
      if(groups<3||sky.n>MAXN||sky.n>1023)return false;
      int cards[MAXN];
      int rows=0;
      for(int i=0;i<sky.n;++i){
        int a=-1,b=-1,m=0;
        for(int j:sky.above[i])if(j<sky.n){
          if(m==0)a=j;else b=j;
          ++m;
        }
        cards[i]=face(v.type[i],v.lit[i],a,b,m);
        if(v.lit[i]&&!cards[i])return false;
        column[i]=v.lit[i]&&(sky.q.slot<6||sky.q.held[v.type[i]]==2)?rows++:-1;
      }
      if(!rows||rows>Width)return false;
      wide=true;
      for(int i=0;i<sky.n;++i)if(column[i]>=0){
        legal|=bit(column[i]);
        qualify(column[i],shortPath(i,cards,sky.n,sky.q),7-sky.q.slot);
      }
      extend();
      return true;
    }
    Frontier graph;
    return graph.prepare(v,sky,3,0)&&evaluate(graph,sky.q.group);
  }
  void describePick(int i,float* x)const{
    int j=wide?column[i]:i;
    if(j<0||j>=Width){std::fill_n(x,Columns,0);return;}
    encode(j,x);
  }
};
} // namespace lane
