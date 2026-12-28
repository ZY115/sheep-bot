// Integer expected utility for a set of plausible public orders.
// A shared action is required until the next observation splits the set.
// No simulator band, level ID, private z value or hidden count is used.
#pragma once
#include "ambiguity.hpp"

namespace lane {
struct CoverOdds: Uncertain {
  struct Value {Bits used=0;Worlds worlds=0;int points=0;};
  std::array<Value,Cache> saved{};
  int odds[W]{},total=0,depth=0;
  // A fixed reference prior factor per edge left unchanged. Every legal
  // world gets positive mass. Even 16 * 16^4 * 4 fits in a signed int.
  void begin(int match,int horizon,int visits,bool cells){
    if(match<1||match>16||horizon<1||horizon>4||visits<1||worlds<1||worlds>W||edges<0||edges>4)
      throw std::logic_error("invalid prior for surface ambiguity");
    left=visits;surface=cells;depth=horizon;
    for(int w=0;w<worlds;++w){
      int changed=0;
      for(int i=0;i<n;++i)changed+=pop(g[w].above[i]&~g[0].above[i]);
      if(changed>edges)throw std::logic_error("contact prior");
      int weight=1;
      for(int k=changed;k<edges;++k)weight*=match;
      total+=odds[w]=weight;
    }
  }
  int mass(Worlds ls)const{
    int value=0;
    for(auto s=ls;s;s&=s-1)value+=odds[std::countr_zero(s)];
    return value;
  }
  int eval(Bits used,Worlds live,int tray,int done){
    int available=mass(live);
    if(done>=depth)return available*depth;
    auto key=(used^(std::uint64_t(live)*0x517cc1b727220a95ull))*0x9e3779b97f4a7c15ull;
    auto& savedAt=saved[key>>55];
    if(savedAt.worlds==live&&savedAt.used==used)return savedAt.points;
    if(left<=0){exceeded=true;return 0;}
    --left;
    auto remember=[&](int answer){savedAt={used,live,answer};return answer;};
    const int pivot=std::countr_zero(live);
    Bits free=light(used,pivot);
    Worlds together=0;
    if(!(live&(live-1)))together=live;
    else for(auto s=live;s;s&=s-1){
      int w=std::countr_zero(s);
      if(surface?indistinguishable(used,pivot,w):light(used,w)==free)together|=s&-s;
    }
    if(together!=live){
      int a=eval(used,together,tray,done);
      int b=eval(used,live^together,tray,done);
      return remember(a+b);
    }
    Bits priority[3]{};
    int bright=0;
    bool fits=false;
    for(Bits q=free;q;){
      int t=kind[first(q)],h=old(used,t),f=pop(q&suits[t]);
      bright+=(h+f)/3;fits|=h+f>=3&&3-h<=7-tray;
      if(h==2||tray<6)priority[h]|=q&suits[t];
      q&=~suits[t];
    }
    int best=available*std::min(depth,done+(fits?bright:0));
    for(int h=2;h>=0&&best<available*depth;--h){
      for(Bits a=priority[h];a&&best<available*depth;a&=a-1){
        int hit=h==2;
        best=std::max(best,eval(used|(a&-a),live,tray+1-3*hit,done+hit));
        if(exceeded)return 0;
      }
    }
    return remember(best);
  }
  int score(int i){
    int hit=held[kind[i]]==2;
    if(!(lit&bit(i))||(slots>=6&&!hit))return -1;
    return eval(bit(i),(1u<<worlds)-1,slots+1-3*hit,hit);
  }
  template<class List>int select(const List& actions,int margin){
    int firstValue=-1,best=-1,winner=-1;
    for(auto& action:actions){
      int points=score(action.tile);
      if(exceeded||points<0)return -1;
      if(firstValue<0)firstValue=points;
      if(points>best){winner=action.tile;best=points;}
      if(best>=total*depth)break;
    }
    return (best-firstValue)*100LL>margin*1LL*total?winner:-1;
  }
};
struct HiddenOrder {
  int depth=0,limit=3,work=256,from=3,flags=0,match=0,margin=0;
  template<class Get>void configure(Get get){
    depth=get("STUDY_AMBIGUITY",0);
    limit=get("STUDY_AMBIG_EDGES",3);
    work=get("STUDY_AMBIG_WORK",256);
    from=get("STUDY_AMBIG_FROM",3);
    flags=get("STUDY_AMBIG_FLAGS",0);
    match=get("STUDY_AMBIG_MATCH",0);margin=get("STUDY_AMBIG_MARGIN",0);
    if(match<0||match>16||margin<0||margin>400||(match&&(flags&2)))
      throw std::invalid_argument("bad order prior");
    if(depth<0||depth>4||limit<1||limit>4||work<1||work>100000||from<0||
       from>6||flags<0||flags>7)throw std::invalid_argument("bad uncertain order settings");
  }
  template<class List>int nominate(const View& v,const List& actions,bool& wait)const{
    if(!depth||int(v.bar.size())<from||actions.size()<2||v.pos.size()>64)return -1;
    if(match){
      CoverOdds tree;
      if(!tree.prepare(v,limit))return -1;
      tree.begin(match,depth,work,(flags&4)!=0);
      wait=(flags&1)!=0;
      return tree.select(actions,margin);
    }
    Uncertain game;
    if(!game.prepare(v,limit))return -1;
    wait=(flags&1)!=0;
    game.surface=(flags&4)!=0;
    return game.nominate(actions,depth,work,(flags&2)!=0);
  }
};
} // namespace lane
