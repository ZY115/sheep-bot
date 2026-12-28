// Only geometry and visible faces. Two moves can, for instance, jointly
// open a recognized dim card when neither move alone would do so.
#pragma once
#include "skyline.hpp"
#include "relation.h"

namespace lane {
struct Links {
  using Row=std::array<unsigned char,A>;
  std::vector<Row> edge;
  bool build(const View& v,const Skyline& graph,const std::vector<int>& legal){
    const int n=int(legal.size());
    if(n>A||!n)return false;
    edge.assign(n,Row{});
    int open[A]={},group[A]={};
    std::vector<int> index(graph.n,-1);
    for(int a=0;a<n;++a){
      const int i=legal[a];
      if(i<0||i>=graph.n||!v.lit[i]||index[i]>=0)return false;
      index[i]=a;
      int root=i;
      while(graph.parent[root]!=root)root=graph.parent[root];
      group[a]=root;
    }
    for(int u=0;u<graph.n;++u)if(!v.lit[u]){
      int x=-1,y=-1,count=0;
      for(int k:graph.above[u])if(k<graph.n){
        if(++count==1)x=index[k];
        else if(count==2)y=index[k];
      }
      if(count==1&&x>=0)open[x]|=1<<v.type[u];
      if(count==2&&x>=0&&y>=0)edge[x][y]=edge[y][x]=1;
    }
    for(int a=0;a<n;++a)for(int b=0;b<n;++b){
      int i=legal[a],j=legal[b];
      edge[a][b]=relation(v.type[i],v.type[j],open[a],open[b],
                          v.pos[i].x-v.pos[j].x,v.pos[i].y-v.pos[j].y,
                          edge[a][b],group[a]==group[b],a==b);
    }
    return true;
  }
};
} // namespace lane
