// Estimate how many new faces can restart a dry visible position.
// Known topology only. No hidden deal, distribution or game identifiers.
#pragma once
#include "peek.hpp"
#include <array>
namespace lane {
struct Relief {
  using F=Frontier;
  using Mask=F::Set;
  using State=Peek::Position;
  // For each forced first step we keep the deepest visible layer (up
  // to depth) and the options on that layer. Each extremum may refer
  // to a different route. Fitness 'balance' is optimized on ONE route.
  struct Score {
    unsigned any=0;
    int hits=-1,unique=0,orphans=7,slot=7,onHand=0,balance=-100,mass=0;
    void join(const Score& v){
      if(hits<v.hits){*this=v;return;}
      if(hits!=v.hits)return;
      any|=v.any;
      unique=std::max(unique,v.unique);
      orphans=std::min(orphans,v.orphans);
      slot=std::min(slot,v.slot);
      onHand=std::max(onHand,v.onHand);
      balance=std::max(balance,v.balance);
      mass=std::max(mass,v.mass);
    }
    bool operator==(const Score&)const=default;
  };
  Peek engine;
  struct Entry {Mask used;Score result;};
  Entry cache[Peek::Entries]{};
  Relief(const F& f,int types,int horizon,int nodes,const int* weights=nullptr):
         engine(f,0,types,horizon,0,nodes,weights){}
  // At a terminal layer with no known next group, the extra bright
  // tile must complete its OWN group. Shift its use to the last tap.
  // The other tiles are exactly the closure of 0, 1 or 2 copies.
  Score terminal(Mask m,const State& s){
    auto& f=engine.g;
    Score r;
    r.hits=s.groups;r.slot=s.slot;r.orphans=0;
    unsigned occupied=0;
    for(int t=0;t<engine.kinds;++t){
      if(f.bar[t])occupied|=1u<<t;
      if(s.held[t]==1&&!(f.color[t]&~m))++r.orphans;
    }
    if(s.groups==engine.depth){
      // At the cap all we know is that the chosen horizon is secure.
      // No extrapolation beyond the cap.
      return r;
    }
    engine.next(m,s,0,true,[&](Mask,int added){
      if(added==Peek::None)throw std::logic_error("relief before dry layer");
      r.any|=1u<<added;
    });
    r.unique=std::popcount(r.any);
    r.onHand=std::popcount(r.any&occupied);
    for(unsigned z=r.any;z;z&=z-1)r.mass+=engine.weights[std::countr_zero(z)];
    r.balance=2*r.unique-3*r.orphans-s.slot;
    return r;
  }
  Score solve(Mask m){
    auto& cell=cache[Peek::index(m)];
    if(m==cell.used)return cell.result;
    Score r;
    if(!engine.room())return r;
    State s(engine,m,Peek::None);
    if(s.groups<engine.depth)
      engine.next(m,s,0,false,[&](Mask child,int){r.join(solve(child));});
    if(engine.stop)return Score{};
    if(r.hits<0)r=terminal(m,s);
    cell={m,r};
    return r;
  }
  Score choice(int i){
    auto& g=engine.g;
    if(i<0||i>=g.size||g.closure[i]!=F::bit(i)||
       (g.occupied==6&&g.bar[g.suit[i]]!=2))throw std::logic_error("relief action");
    return solve(F::bit(i));
  }
};

struct AidPolicy {
  int rule=0,start=3,depth=3,maxBright=1,nodes=1024,guard=0;
  float gain=0,price=0;
  template<class Get>void configure(Get get){
    rule=get("STUDY_AID",0);
    start=get("STUDY_AID_FROM",3);depth=get("STUDY_AID_DEPTH",3);
    maxBright=get("STUDY_AID_STOCK",1);nodes=get("STUDY_AID_WORK",1024);
    guard=get("STUDY_AID_GUARD",0);
    gain=get("STUDY_AID_GAIN",0)*.01f;price=get("STUDY_AID_PRICE",100)*.01f;
    if(rule<0||rule>6||start<0||start>6||depth<1||depth>4||nodes<1||nodes>100000||
       maxBright<0||maxBright>64||gain<0||gain>200||price<0||price>50||guard<0||guard>9)
      throw std::runtime_error("bad dry-layer options");
  }
  bool enabled(const Skyline& g)const{
    return rule&&gain&&g.q.slot>=start&&g.q.group<=maxBright&&g.n<=Frontier::Capacity;
  }
  // A virtual offer describes what could help. It does not assert that
  // a particular pile contains it or will expose it on the next tap.
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             const std::vector<float>& raw,std::vector<float>& adjusted)const{
    if(!enabled(g)||legal.size()<2)return;
    Frontier f;
    if(!f.prepare(v,g,3,0))return;
    int w[K]{};
    for(int t=0;t<g.q.types;++t){
      int seen=g.q.took[t]+g.q.free[t]+g.q.dim[t];
      w[t]=std::max({1,(3-seen%3)%3,16-seen});
    }
    auto probe=std::make_unique<Relief>(f,g.q.types,depth,nodes,w);
    std::array<Relief::Score,Frontier::Capacity> stats;
    int best=0,n=int(legal.size());
    for(int j=0;j<n;++j){
      stats[j]=probe->choice(legal[j]);
      if(probe->engine.stop||stats[j].hits>=depth)return;
      best=std::max(best,stats[j].hits);
    }
    int top=int(std::max_element(adjusted.begin(),adjusted.end())-adjusted.begin());
    const auto& chosen=stats[top];
    // Allow trading one known group only at a tight boundary. The
    // proposed route must still reach a clear, without introducing a
    // new stranded singleton. Never infer a specific hidden face.
    if(guard>=5){
      if(!chosen.orphans||chosen.hits<1||chosen.hits!=best||chosen.slot<3)return;
      if(guard>=7&&g.q.group)return;
      if(guard>=8&&chosen.slot<4)return;
    }
    auto allow=[&](int j){
      int h=stats[j].hits;
      if(guard>=5){
        if(j==top)return true;
        auto& next=stats[j];
        if(h<std::max(1,best-1)||next.slot>chosen.slot||next.orphans>=chosen.orphans)return false;
        if(guard>=6&&next.unique<chosen.unique)return false;
        if(guard>=8&&next.orphans)return false;
        if(guard>=9&&next.unique==chosen.unique)return false;
        return true;
      }
      if(guard==0)return h>=stats[top].hits;
      if(guard==1)return h>=std::max(best-1,int(best>0));
      if(guard==2)return h>=int(best>0);
      if(guard==3)return h>=best;
      return true;
    };
    if(!allow(top))return;
    auto value=[&](const Relief::Score& s){
      float r=rule==1?s.unique:rule==2?std::popcount(s.any):rule==3?-s.orphans:
              rule==4?.5f*s.balance:rule==5?float(s.mass*g.q.types)/probe->engine.mass:s.onHand;
      return r+price*s.hits;
    };
    // In strict mode add to the post-shield logits. The other modes
    // replace, rather than double-count, the visible-group reward within
    // the admissible set. An equal or worse offer cannot trigger a switch.
    float ref=value(stats[top]);
    const auto& source=guard?raw:adjusted;
    if(source.size()!=adjusted.size())throw std::logic_error("missing actor logits");
    for(int j=0;j<n;++j)if(j!=top&&allow(j)){
      float diff=value(stats[j])-ref;
      if(diff>0)adjusted[j]=adjusted[top]+(source[j]-source[top])+gain*diff;
    }
  }
};
} // namespace lane
