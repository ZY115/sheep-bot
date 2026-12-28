// Independent exhaustive oracle. No pack selection or closure reduction.
// A free, virtual card is added to the board only at the deepest visible
// layer. Count a type iff it enables one more legal triple.
#include "screen.hpp"
#include "gpu/relief.hpp"
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using lane::Relief;
using lane::Frontier;
using Set=unsigned;
struct State {
  int n[8]{},slot=0,hits=0,orphans=0;
};
struct Game {
  int size=0,types=0,horizon=0,tray[8]{},symbol[14]{},weight[8]{};
  Set visible=0,parent[14]{};
  std::vector<int> can;
  std::vector<Relief::Score> record;
  State state(Set mask,int token=-1){
    State s;
    int rest[8]{};
    Set unlocked=0;
    for(int t=0;t<types;++t)s.n[t]=tray[t]+(token==t);
    for(int i=0;i<size;++i){
      if((visible>>i&1)&&!(parent[i]&~unlocked))unlocked|=1u<<i;
      if(mask>>i&1)++s.n[symbol[i]];
      else if(unlocked>>i&1)++rest[symbol[i]];
    }
    for(int t=0;t<types;++t){
      s.hits+=s.n[t]/3;s.n[t]%=3;s.slot+=s.n[t];
      s.orphans+=s.n[t]==1&&!rest[t];
    }
    if(s.slot>6)throw std::logic_error("oracle overflow");
    return s;
  }
  bool legal(Set m,const State& s,int i)const{
    return (visible>>i&1)&&!(m>>i&1)&&!(parent[i]&~m)&&
           (s.slot<6||s.n[symbol[i]]==2);
  }
  bool enable(Set m,int x,int target,bool taken){
    int& found=can[(2*m+int(taken))*types+x];
    State s=state(m,taken?x:-1);
    if(s.hits>=target)return true;
    if(s.hits!=target-1)throw std::logic_error("oracle layer");
    if(found>=0)return found;
    if(!taken&&(s.slot<6||s.n[x]==2)&&enable(m,x,target,true)){
      found=1;return true;
    }
    for(int i=0;i<size;++i)if(legal(m,s,i)&&enable(m|(1u<<i),x,target,taken)){
      found=1;return true;
    }
    found=0;return false;
  }
  Relief::Score solve(Set m){
    auto& r=record[m];
    if(r.hits>=0)return r;
    State s=state(m);
    r.hits=s.hits;r.slot=s.slot;r.orphans=s.orphans;
    if(s.hits==horizon)return r;
    std::vector<Relief::Score> successors;
    for(int i=0;i<size;++i)if(legal(m,s,i))successors.push_back(solve(m|(1u<<i)));
    bool dry=std::none_of(successors.begin(),successors.end(),[&](auto& a){return a.hits>s.hits;});
    if(dry){
      for(int t=0;t<types;++t)if(enable(m,t,s.hits+1,false)){
        r.any|=1u<<t;++r.unique;
        r.onHand+=tray[t]>0;r.mass+=weight[t];
      }
      r.balance=2*r.unique-3*s.orphans-s.slot;
    }
    for(auto& a:successors){
      if(a.hits>r.hits){r=a;continue;}
      if(a.hits==r.hits){
        r.slot=std::min(r.slot,a.slot);
        r.orphans=std::min(r.orphans,a.orphans);
        r.any|=a.any;
        r.onHand=std::max(a.onHand,r.onHand);
        r.mass=std::max(a.mass,r.mass);
        r.unique=std::max(a.unique,r.unique);
        r.balance=std::max(a.balance,r.balance);
      }
    }
    return r;
  }
};
void dump(Relief::Score a){
  std::cerr<<a.any<<" "<<a.hits<<" "<<a.unique<<" "<<a.orphans<<" "<<a.slot
    <<" "<<a.onHand<<" "<<a.balance<<" "<<a.mass<<std::endl;
}
}

int main(int argc,char** argv){
  int trials=argc>1?std::stoi(argv[1]):2000;
  std::mt19937 rnd(302418109);
  long long valid=0,choices=0,mixed=0,limits=0,unionGap=0,expanded=0,orphans=0,dry=0;
  for(int sample=0;sample<trials;++sample){
    Frontier f;
    Game b;
    b.size=f.size=3+rnd()%10;b.types=2+rnd()%6;b.horizon=1+rnd()%4;
    int held=std::min(2*b.types,int(rnd()%7));
    while(f.occupied<held){
      int t=rnd()%b.types;
      if(f.bar[t]==2)continue;
      ++b.tray[t];++f.bar[t];++f.occupied;
    }
    for(int t=0;t<b.types;++t)b.weight[t]=1+rnd()%16;
    for(int i=0;i<b.size;++i){
      int t=b.symbol[i]=rnd()%b.types;
      if(i>=2&&sample%3)for(int j=0;j<i;++j)if(rnd()%(3+sample%8)==0)b.parent[i]|=1u<<j;
      bool visible=i<2||sample%4||rnd()%6;
      if(visible)b.visible|=1u<<i;
      f.add(i,t,b.parent[i],visible);
    }
    b.record.resize(1u<<b.size);
    b.can.assign((2u<<b.size)*b.types,-1);
    Relief solver(f,b.types,b.horizon,1000000,b.weight);
    Relief limited(f,b.types,b.horizon,1+rnd()%24,b.weight);
    auto s=b.state(0);
    int seen=-1;
    bool split=false;
    for(int i=0;i<b.size;++i)if(b.legal(0,s,i)){
      ++choices;
      auto slow=b.solve(1u<<i);
      auto fast=solver.choice(i);
      if(solver.engine.stop||slow!=fast){
        std::cerr<<"disagreement "<<sample<<" tile "<<i<<" n "<<b.size<<" types "<<b.types
          <<" held "<<held<<" cap "<<b.horizon<<std::endl;
        dump(slow);dump(fast);return 2;
      }
      dry+=fast.hits<b.horizon;
      unionGap+=std::popcount(fast.any)>fast.unique;
      orphans+=fast.orphans>0;
      if(seen>=0&&fast.unique!=seen)split=true;
      seen=fast.unique;
      if(!limited.engine.stop){
        auto attempt=limited.choice(i);
        if(limited.engine.stop)++limits;
        else if(attempt!=slow)return 3;
      }
    }
    expanded+=solver.engine.nodes;
    valid+=seen>=0;
    mixed+=split;
  }
  std::cout<<trials<<" games "<<valid<<" supported "<<choices<<" choices "<<dry<<" dry "
    <<expanded<<" expanded "<<mixed<<" diverse "<<unionGap<<" union gaps "<<orphans
    <<" stranded "<<limits<<" bounded"<<std::endl;
}
