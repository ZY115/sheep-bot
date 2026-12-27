// Choose one of two compatible rankers from publicly observable features.
// The partner may also change. Normalization and capacity checks stay fixed.
// No deal number, hidden extent or reconstruction data enter this gate.
#pragma once
#include "skyline.hpp"
#include <stdexcept>
namespace lane {
struct Stage {
  int mode=0,level=0;
  bool flip=false;
  template<class Get>void configure(Get get){
    mode=get("STUDY_STAGE",0);
    level=get("STUDY_STAGE_AT",0);
    flip=get("STUDY_STAGE_REVERSE",0)!=0;
    if(mode<0||mode>9||level<0||level>500)throw std::invalid_argument("bad public gate");
  }
  bool choose(const View& v,const Skyline& g)const{
    int count=0;
    const auto& s=g.q;
    switch(mode){
      case 1:count=s.open;break;
      case 2:count=s.slot;break;
      case 3:count=g.n;break;
      case 4:count=int(v.past.size());break;
      case 5:count=s.group;break;
      case 6:for(int h:v.pile)count+=std::max(0,h);break;
      case 7:count=g.n-s.open;break;
      case 8:for(int t=0;t<K;++t)count+=s.held[t]!=0&&s.held[t]+s.free[t]<3;break;
      case 9:
        for(int t=0;t<K;++t)count+=s.held[t]+s.free[t]>=2;
        break;
      default:return false;
    }
    return (count>=level)!=flip;
  }
};
} // namespace lane
