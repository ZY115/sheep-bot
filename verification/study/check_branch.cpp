// Independent brute force on small panels. Unlike branch.hpp this retains
// every overlapping ancestor and explicitly lists each public action set.
#include "branch.hpp"
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
using namespace sheep;
using branch::Mask;
using branch::count;
using branch::bit;
using branch::first;
using Hand=std::array<int,MAXT>;
struct Full {
  Board b;
  std::vector<std::vector<int>> layout;
  std::vector<int> options(Mask gone) const {
    std::vector<int> out;
    for(int i=0;i<b.n;++i)if(!(bit(i)&gone)){
      bool blocked=false;
      for(int j:b.above[i])if(!(bit(j)&gone))blocked=true;
      if(!blocked)out.push_back(i);
    }
    return out;
  }
  int take(Hand held,int slot,Mask gone,Mask worlds,int act)const{
    int t=layout[first(worlds)][act];
    if(++held[t]==3)return count(worlds);
    if(++slot==CAP)return 0;
    gone|=bit(act);
    auto now=options(gone);
    std::map<std::vector<int>,Mask> observation;
    for(Mask m=worlds;m;m&=m-1){
      int id=first(m);std::vector<int> revealed;
      for(int i:now)revealed.push_back(layout[id][i]);
      observation[revealed]|=bit(id);
    }
    int total=0;
    for(auto& [seeing,group]:observation){
      int best=0;
      for(int move:now){
        best=std::max(best,take(held,slot,gone,group,move));
        if(best==count(group))break;
      }
      total+=best;
    }
    return total;
  }
};
void check(bool test){
  if(!test)throw std::runtime_error("contingent search mismatch");
}

branch::Result example(int mode){
  Guess g;
  for(int z:{2,1})for(int x:{0,16,32})g.b.pos.push_back({x,0,z});
  g.b.build();g.s.gone.assign(6,0);
  branch::Panel p;
  p.held[0]=p.held[1]=2;p.slot=4;p.known=mode==2?5:8;
  for(int i:{2,3,4})p.add(i);
  branch::Solver s(8);s.root=p.n;s.initial=p.known;
  for(int j=0;j<8;++j){
    bool side=j>=4;
    auto& w=s.worlds[j];
    w.g=&g;
    for(int i=0;i<3;++i){w.tile[i]=i;w.kind[i]=i+2;}
    w.kind[3]=(mode&&side)?6:5;
    w.kind[4]=side?0:7;w.kind[5]=side?7:0;
  }
  auto result=s.move(p,255,0,0);
  check(!s.overflow);
  std::cout<<"observation "<<mode<<" oracle="<<count(result.oracle)
    <<" executable="<<count(result.fit)<<" heldout="<<count(result.heldOut())<<" of 8\n";
  return result;
}

void compare(){
  Rng r(4331267);
  int tested=0,omni=0,loss=0,contingent=0;
  for(int it=0;it<1400;++it){
    Full f;
    int n=2+r.below(4),many=2+r.below(7);
    for(int i=0;i<n;++i)f.b.pos.push_back({i*8,0,3});
    for(int z:{2,1})for(int i=0;i<n;++i)if(r.below(4))
      f.b.pos.push_back({i*8+(z==2?4:0),0,z});
    f.b.build();
    Guess g;g.b=f.b;g.s.gone.assign(f.b.n,0);
    auto initial=f.options(0);
    int types=5+r.below(5);
    branch::Panel p;p.known=types;
    p.slot=3+r.below(3);
    Hand hand={};
    for(int j=0;j<p.slot;++j){
      int t=r.below(types);
      while(hand[t]==2)t=r.below(types);
      p.held[t]++;hand[t]++;
    }
    branch::Solver s(many);
    for(int i:initial){
      int t=r.below(types);
      check(p.add(t));
    }
    s.root=p.n;s.initial=types;
    for(int j=0;j<many;++j){
      auto& w=s.worlds[j];
      w.g=&g;
      auto& labels=f.layout.emplace_back(f.b.n,0);
      for(int i=0;i<f.b.n;++i)labels[i]=w.kind[i]=int8_t(r.below(types));
      for(int i=0;i<int(initial.size());++i){
        w.tile[i]=initial[i];
        labels[initial[i]]=w.kind[initial[i]]=p.type[i];
      }
    }
    Mask mask=bit(many)-1;
    for(int i=0;i<int(initial.size());++i){
      auto got=s.move(p,mask,i,0);
      check(!s.overflow);
      int best=f.take(hand,p.slot,0,mask,initial[i]),oracle=0;
      for(int j=0;j<many;++j)oracle+=f.take(hand,p.slot,0,bit(j),initial[i]);
      check(best==count(got.fit)&&oracle==count(got.oracle));
      check(!(got.fit&~got.oracle)&&!(got.heldOut()&~got.oracle));
      check(count(got.even&branch::EVEN)==f.take(hand,p.slot,0,mask&branch::EVEN,initial[i]));
      check(count(got.odd&~branch::EVEN)==f.take(hand,p.slot,0,mask&~branch::EVEN,initial[i]));
      ++tested;omni+=oracle;loss+=oracle-best;contingent+=best;
    }
  }
  std::cout<<"checked "<<tested<<" actions; perfect-information clears "<<omni
    <<", joint policy "<<contingent<<", gap "<<loss<<"\n";
}
}
int main(){
  auto blind=example(0),learn=example(1),unnamed=example(2);
  check(count(blind.fit)==4&&count(blind.oracle)==8&&count(blind.heldOut())==4);
  check(count(learn.fit)==8&&count(learn.heldOut())==8);
  check(count(unnamed.fit)==4&&count(unnamed.heldOut())==4);
  compare();
  return 0;
}
