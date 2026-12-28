#pragma once
#include "geometry.hpp"
namespace face {
struct Refresh {
  Density net{};
  float rate=0,temperature=1;
  int limit=0,degree=1,minSeen=0;
  void read(){
    auto path=std::getenv("STUDY_FACE");
    if(!path||!*path)return;
    const auto get=sheep::variations::get;
    if(!net.read(path))throw std::runtime_error("invalid face model");
    rate=.01f*get("STUDY_RATE",70);
    temperature=.01f*get("STUDY_SOFT",110);
    limit=get("STUDY_COPIES",64);
    degree=get("STUDY_DEGREE",1);
    minSeen=get("STUDY_SEEN",0);
    if(temperature<=0||rate<0||rate>1||limit<0||degree<1||degree>6)
       throw std::runtime_error("invalid face sampling configuration");
  }
  void prepare(std::vector<Dealer>& tables)const{
    if(!rate)return;
    const int n=int(tables.size());
    for(int j=0;j<n;++j){
      if(!limit||(j>0&&j*limit/n==(j-1)*limit/n))continue;
      auto& d=tables[j];
      const auto& s=d.g.s;
      if(d.kinds>T||d.slow||d.hid.size()<2||s.mixed||s.held>=0||
         s.shuffles||s.moves||s.undos)continue;
      if(std::accumulate(d.seen.begin(),d.seen.end(),0)<minSeen)continue;
      auto set=collect(d.g,d.kinds);
      if(set.empty())continue;
      auto& a=d.assignment;
      a.kinds=d.kinds;a.fraction=rate;
      for(int k=0;k<int(d.hid.size());++k){
        const int i=d.hid[k];
        if(d.base.shut[i]||d.base.blk[i]>degree||!d.base.blk[i]||set[i].t>=0)continue;
        auto q=probabilities(net,set,i,d.kinds,-1,temperature);
        a.entries.push_back({k,q});
      }
    }
  }
};
inline Refresh update;
} // namespace face
