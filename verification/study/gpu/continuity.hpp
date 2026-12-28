// Keep a public schedule available after paying for information.
// For every possible number of completed triples retain the best attainable
// free space immediately after that clear. Different entries can have
// different witnessing schedules. Never assume any unseen face is useful.
#pragma once
#include "frontier.hpp"
#include <array>
#include <stdexcept>

namespace lane {
struct ClearanceCurve {
  using F=Frontier;
  using Set=F::Set;
  static constexpr int Max=5;
  using Vector=std::array<unsigned char,Max+1>;
  struct Node {Set taken=0;Vector room{};};
  Node table[1024]{};
  int horizon=0,left=0;
  bool cutoff=false;

  // For a given set of physical cards the tray residue and number of
  // completed groups are path independent. The horizon is shared by
  // all queries on this graph, so the set alone is a valid cache key.
  Vector solve(const F& g,Set taken,int tray,int made){
    Vector best{};
    best[made]=7-tray;
    if(made==horizon)return best;
    auto& node=table[(taken*0x9e3779b97f4a7c15ull)>>54];
    if(node.taken==taken&&taken)return node.room;
    if(left==0){cutoff=true;return {};}
    --left;
    // With c cards already held, at most two can disappear per clear.
    // We can stop once *every* feasible future coordinate hits its bound.
    int peak=std::min(horizon,made+(tray+F::count(g.enabled&~taken))/3);
    bool solved=peak==made;
    for(int j=0;j<g.types&&!solved&&!cutoff;++j){
      const int t=g.active[j];
      const Set group=g.color[t]&~taken;
      const int need=3-(g.bar[t]+F::count(taken&g.color[t]))%3;
      if(need>7-tray||F::count(group)<need)continue;
      auto visit=[&](Set use){
        int n=F::count(use);
        if(n>7-tray||F::count(use&group)!=need)return;
        for(Set other=use&~group;other;){
          int u=g.suit[F::firstBit(other)];
          if((g.bar[u]+F::count(taken&g.color[u]))%3+F::count(use&g.color[u])>=3)return;
          other&=~g.color[u];
        }
        auto z=solve(g,taken|use,tray+n-3,made+1);
        solved=true;
        for(int d=made+1;d<=peak;d++){
          best[d]=std::max(best[d],z[d]);
          if(best[d]<7-std::max(0,tray-2*(d-made)))solved=false;
        }
      };
      for(Set a=group;a&&!solved&&!cutoff;a&=a-1){
        Set x=g.closure[F::firstBit(a)]&~taken;
        if(need==1){visit(x);continue;}
        if(F::count(x)>7-tray)continue;
        for(Set b=a&(a-1);b&&!solved&&!cutoff;b&=b-1){
          Set y=x|(g.closure[F::firstBit(b)]&~taken);
          if(need==2){visit(y);continue;}
          if(F::count(y)>7-tray)continue;
          for(Set c=b&(b-1);c&&!solved&&!cutoff;c&=c-1)
            visit(y|(g.closure[F::firstBit(c)]&~taken));
        }
      }
    }
    if(cutoff)return {};
    node={taken,best};
    return best;
  }

  Vector first(const F& g,int i){
    if(cutoff||i<0||i>=g.size||g.closure[i]!=F::bit(i))return {};
    int hit=g.bar[g.suit[i]]==2;
    int tray=g.occupied+1-3*hit;
    if(tray>=7)return {};
    return solve(g,F::bit(i),tray,hit);
  }
};

struct KeepRoom {
  int depth=0,budget=0,gap=0,minimum=0,scope=0;
  template<class Get>void configure(Get get){
    depth=get("STUDY_ROOM_DEPTH",0);
    if(!depth)return;
    budget=get("STUDY_ROOM_NODES",4096);
    gap=get("STUDY_ROOM_COST",0);
    minimum=get("STUDY_ROOM_MIN",1);
    scope=get("STUDY_ROOM_SCOPE",0);
    if(depth<2||depth>ClearanceCurve::Max||budget<1||budget>65536||gap<0||gap>6||
       minimum<1||minimum>depth||scope<0||scope>2)throw std::invalid_argument("bad reserve curve");
  }
  bool compare(const ClearanceCurve::Vector& now,const ClearanceCurve::Vector& probe)const{
    // We explicitly allow one more occupied slot at the first clear if
    // that buys a look at a pile. Never sacrifice an attainable group.
    if(!now[1]||!probe[minimum]||probe[1]+1<now[1])return false;
    for(int d=2;d<=depth;d++)
      if(now[d]&&(!probe[d]||probe[d]+gap<now[d]))return false;
    return true;
  }
  bool permits(const View& v,int kinds,int old,int proposed)const{
    if(!depth||(scope==1&&v.bar.size()!=5)||(scope==2&&v.bar.size()!=6))return true;
    Skyline graph;
    Frontier f;
    if(!graph.read(v,kinds)||!f.prepare(v,graph,depth,budget))return false;
    ClearanceCurve curve;
    curve.left=budget;curve.horizon=depth;
    auto base=curve.first(f,old);
    auto alt=curve.first(f,proposed);
    return !curve.cutoff&&compare(base,alt);
  }
};
} // namespace lane
