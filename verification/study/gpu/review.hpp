// Public trigger for spending the existing decision budget. A false
// return from Flow::choose delegates the entire turn to the normal tree.
// No sample or estimate from that tree is needed to select the trigger.
#pragma once
#include "space.hpp"
#include <stdexcept>
namespace lane {
struct Review {
  int rule=0,from=3,allow=6,after=0;
  template<class Get>void configure(Get get){
    rule=get("STUDY_RECALL",0);
    from=get("STUDY_RECALL_FROM",3);
    allow=get("STUDY_RECALL_TO",6);
    after=get("STUDY_RECALL_AFTER",0);
    if(rule<0||rule>26||from<0||from>6||allow<from||allow>6||after<0||after>600)
      throw std::runtime_error("invalid review trigger");
  }
  // 14+ runs after public projection so a patch whose identity is
  // unknown does not disable diagnostics for all recognized tiles.
  bool projected()const{return rule>=14;}
  bool request(const View& v,int kinds)const{
    if(!rule||int(v.past.size())<after||int(v.bar.size())<from||int(v.bar.size())>allow)return false;
    if(rule==12)return true;
    if(rule==13)return false; // compare the nominated move after public ranking
    Skyline g;
    if(!g.read(v,kinds)||g.n>Frontier::Capacity)return false;
    if(rule==3)return !g.q.group;
    Space space{};
    if(!space.read(v,g)||!space.legal||std::popcount(space.legal)<2)return false;
    auto count=[&](int offset){return int(bool(space.out[offset]))+int(bool(space.out[offset+1]))+
                                     int(bool(space.out[offset+2]));};
    int full=count(0),one=count(3),two=count(6);
    switch(rule){
      case 1:return !one;
      case 2:return !one&&full<3;
      case 4:return full<2;
      case 5:return full<3;
      case 6:return one<2;
      case 7:return two<2;
      case 8:return !one&&full>0;
      case 9:return !one&&full==2;
      case 10:return full<3&&!g.q.group;
      case 11:return full<3&&one<2;
      case 14:return !one;
      case 15:return !full;
      case 16:return full<2&&!g.q.hit;
      case 17:return !one&&full;
      case 18:return !one&&full<3;
      case 19:return !g.q.group&&full<3;
      case 20:return !g.q.group&&one<2;
      case 21:return !one&&g.q.locked>=2;
      case 22:return !one&&full&&g.q.locked;
      case 23:return !g.q.hit&&full<3&&g.q.locked>=2;
      case 24:return one<2&&full>=2&&g.q.locked>=2;
      case 25:return !one&&full>0&&std::popcount(space.out[0])<=2;
      case 26:return !g.q.group&&!two&&g.q.locked>=2;
      default:return false;
    }
  }
};
} // namespace lane
