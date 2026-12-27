// Keep a delegated search or a conservative ordering active across
// observations. The lifetime belongs to one client. The window stores
// public card counts only and expires on a restart or unrelated history.
#pragma once
#include "skyline.hpp"
#include "orientation.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
namespace lane {
struct Trail {
  Orientation frame;
  void drop(){
    auto preserve=std::move(frame);
    *this=Trail{};
    frame=std::move(preserve);
  }
  using Card=std::array<int,3>;
  std::vector<Card> prior;
  std::vector<Card> pending;
  Card expected{};
  bool awaiting=false;
  int ends=0;
  int last=-1,until=0;
  static std::vector<Card> inventory(const View& v){
    std::vector<Card> out;
    if(v.pastType.size()!=v.past.size())throw std::logic_error("visible history");
    for(size_t k=0;k<v.past.size();++k)out.push_back({v.past[k].x,v.past[k].y,v.pastType[k]});
    std::sort(out.begin(),out.end());return out;
  }
  void begin(const View& v,int period){
    prior=inventory(v);
    last=int(v.past.size());until=last+period;
    pending.clear();awaiting=false;
  }
  static Card visible(const View& v,int i){
    return {v.pos[i].x,v.pos[i].y,v.type[i]};
  }
  void commit(const View& v,int first,std::uint64_t mask){
    if(!(mask&(std::uint64_t(1)<<first))||std::popcount(mask)+int(v.bar.size())!=7)
      throw std::logic_error("invalid saturated commitment");
    ends=int(v.past.size())+std::popcount(mask);
    for(;mask;mask&=mask-1){
      int i=std::countr_zero(mask);
      if(i!=first)pending.push_back(visible(v,i));
    }
    awaiting=true;expected=visible(v,first);
  }
  template<class List>int follow(const View& v,const List& rank){
    if(pending.empty())return -1;
    // A skipped tap, unexpected clear, or missing expected card breaks
    // the commitment. Re-read the board and fall back to normal ranking.
    if(ends==int(v.past.size()+pending.size())&&v.bar.size()+pending.size()==7){
      for(const auto& c:rank){
        Card key=visible(v,c.tile);
        auto it=std::find(pending.begin(),pending.end(),key);
        if(it==pending.end()||!v.lit[c.tile])continue;
        pending.erase(it);expected=key;awaiting=true;
        return c.tile;
      }
    }
    pending.clear();awaiting=false;
    return -1;
  }
  bool resume(const View& v){
    if(until<=0)return false;
    int n=int(v.past.size());
    if(n>last&&n<until){
      auto now=inventory(v);
      if(std::includes(now.begin(),now.end(),prior.begin(),prior.end())&&
         (!awaiting||(n==last+1&&std::count(now.begin(),now.end(),expected)>
                                  std::count(prior.begin(),prior.end(),expected)))){
        last=n;prior=std::move(now);awaiting=false;return true;
      }
    }
    drop();return false;
  }
};
struct Protect {
  int flags=0,period=0,stop=0,complete=0;
  template<class Get>void configure(Get get){
    period=get("STUDY_PROLONG",0);
    flags=get("STUDY_MAINTAIN",0);
    stop=get("STUDY_RELAX",0);
    complete=get("STUDY_COMPLETE",0);
    if(flags<0||flags>63||period<0||period>400||stop<0||stop>4||
       complete<0||complete>1||(complete&&period<4))
      throw std::logic_error("invalid window");
  }
  bool finished(const View& v)const{
    return stop&&int(v.bar.size())<stop;
  }
  // A single tap is returned. No newly exposed tile is assumed legal.
  // A reserve hit can still be used after opening another complete group
  // with a spare slot. A complete group by itself need not be the best
  // choice, so these are ranking hypotheses to test on fresh games.
  template<class List>int next(const View& v,const List& rank)const{
    if(!flags||rank.size()<2||v.bar.size()>=6)return -1;
    int n=int(v.bar.size());
    int tray[K]{},bright[K]{};
    for(int t:v.bar){if(t<0||t>=K)return -1;++tray[t];}
    for(auto& c:rank){
      int t=v.type[c.tile];
      if(t<0||t>=K||!v.lit[c.tile])return -1;
      ++bright[t];
    }
    int hit=-1,pileHit=-1,future=-1,ready=-1,onTop=-1;
    for(auto& c:rank){
      int i=c.tile,t=v.type[i];
      if(tray[t]==2){
        if(hit<0)hit=i;
        if(pileHit<0&&v.pile[i]>0)pileHit=i;
      }else if(bright[t]+tray[t]>=3){
        if(future<0&&v.pile[i]>0)future=i;
        if(n+3-tray[t]<=7){
          if(ready<0)ready=i;
          if(onTop<0&&v.pile[i]>0)onTop=i;
        }
      }
    }
    int i=rank.front().tile,t=v.type[i];
    if(hit>=0){
      if((flags&4)&&pileHit>=0&&(tray[t]==2||(flags&16)))return pileHit;
      if((flags&2)&&future>=0&&pileHit<0&&(tray[t]==2||(flags&16)))return future;
      if((flags&8)&&n==5&&tray[t]!=2&&bright[t]+tray[t]<3)return hit;
    }else if((flags&1)&&n>=((flags&32)?3:4)&&ready>=0&&
             (bright[t]+tray[t]<3||3-tray[t]>7-n)){
      return (flags&16)&&onTop>=0?onTop:ready;
    }
    return -1;
  }
};
} // namespace lane
