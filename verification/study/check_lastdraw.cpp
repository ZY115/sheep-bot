// An independent expectimax oracle. No dominance pruning, no transitive
// closure, no grouping. It can click a non-revealing tile before any draw.
#include "screen.hpp"
#include "gpu/lastdraw.hpp"
#include <iostream>
#include <random>
using lane::Frontier;
using lane::LastDraw;
using M=std::int64_t;
struct Small {
  int n=0,kinds=0,held[10]{},kind[16]{},more[16]{},mass[10]{},stay=0;
  unsigned prereq[16]{};
  M unit[4]{1};
  int bonus=0;
  bool can(unsigned taken,int room){
    for(int i=0;i<n;++i){
      unsigned mask=1u<<i;
      if((mask&~taken)==0||(prereq[i]&~taken))continue;
      int t=kind[i];
      if(held[t]==2)return true;
      if(room<=1)continue;
      ++held[t];bool ok=can(taken|mask,room-1);--held[t];
      if(ok)return true;
    }
    return false;
  }
  M solve(unsigned used,int room,int forced=-1){
    M z=0;
    for(int i=0;i<n;++i){
      if(forced>=0&&forced!=i)continue;
      unsigned mask=1u<<i;
      if((mask&used)||(prereq[i]&~used))continue;
      int t=kind[i];
      if(held[t]==2)return unit[room-1]*(bonus?100+(room-1)*bonus:1);
      if(room==1)continue;
      ++held[t];
      M value=0;
      if(!more[i])value=unit[1]*solve(used|mask,room-1);
      else{
        ++n;
        more[n-1]=more[i]-1;
        for(int j=0;j<kinds;++j){
          kind[n-1]=j;
          value+=(mass[j]+(j==t?stay:0))*solve(used|mask,room-1);
        }
        --n;
      }
      --held[t];
      z=std::max(z,value);
      if(!bonus&&z==unit[room-1])break;
    }
    return z;
  }
};
// Four held cards, two heads, one visible copy on the table.
// Evaluate the uniform toy example by explicit labeled branches.
void example(){
  Frontier g;
  g.size=4;g.occupied=4;
  g.bar[0]=2;g.bar[1]=g.bar[2]=1;
  int visible[4]={3,4,3,1};
  for(int i=0;i<4;++i)g.add(i,visible[i],0);
  LastDraw::Top heads[2]={{0,3,1},{1,4,3}};
  int mass[15];
  std::fill_n(mass,15,1);
  LastDraw draw(g,15,2,heads,mass);
  if(draw.denominator()!=225||draw.score(0)!=57||draw.score(1)!=45)
    throw std::logic_error("two-pile example");
  // Same chance of a triple, different chance to keep one extra slot.
  Frontier f;
  f.size=3;f.occupied=4;
  for(int t=0;t<4;++t)f.bar[t]=1;
  f.add(0,2,0);f.add(1,4,0);f.add(2,3,0);
  LastDraw::Top tops[2]={{0,2,1},{1,4,3}};
  LastDraw equal(f,15,2,tops,mass),space(f,15,2,tops,mass,0,50);
  if(equal.denominator()!=225||equal.score(0)!=43||equal.score(1)!=43||
     space.denominator()!=22500||space.score(0)!=5050||space.score(1)!=4300)
    throw std::logic_error("equal probability and unequal slack");
}
int main(int argc,char** argv){
  example();
  std::mt19937 rnd(790132713);
  const int tests=argc<2?30000:std::stoi(argv[1]);
  int scenarios[3]{},cases=0,unequal=0,decisions=0;
  for(int c=0;c<tests;++c){
    Small s;
    Frontier g;
    s.kinds=4+rnd()%6;
    s.n=g.size=2+rnd()%7;
    g.occupied=3+rnd()%3;
    int room=7-g.occupied;
    for(int i=0;i<g.occupied;){
      int t=rnd()%s.kinds;
      if(s.held[t]<2){++s.held[t];++g.bar[t];++i;}
    }
    int heads=std::min(s.n,1+int(rnd()%3));
    LastDraw::Top top[3];
    for(int i=0;i<s.n;++i){
      s.kind[i]=rnd()%s.kinds;
      if(i<heads){
        s.more[i]=1+rnd()%3;
        top[i]={i,s.kind[i],s.more[i]};
      }else for(int j=0;j<i;++j)if(rnd()%3==0)s.prereq[i]|=1u<<j;
      g.add(i,s.kind[i],s.prereq[i]);
    }
    g.limit=1;g.horizon=1;
    bool known=s.can(0,room);
    if((g.solve(0,g.occupied,1)>=8)!=known||g.exhausted)
      throw std::logic_error("first-clear check");
    if(known)continue;
    ++cases;++scenarios[room-2];
    s.stay=rnd()%5;
    int sum=s.stay;
    for(int t=0;t<s.kinds;++t)sum+=s.mass[t]=1+rnd()%6;
    for(int i=1;i<=3;++i)s.unit[i]=s.unit[i-1]*sum;
    LastDraw d(g,s.kinds,heads,top,s.mass,s.stay);
    if(d.denominator()!=s.unit[room-1])throw std::logic_error("normalization");
    M best=0,least=d.denominator();
    for(int i=0;i<heads;++i){
      M value=s.solve(0,room,i);
      if(value!=d.score(i))throw std::logic_error("forced pile");
      ++decisions;best=std::max(best,value);least=std::min(least,value);
    }
    if(s.solve(0,room)!=best||d.best(d.start,room)!=best)
      throw std::logic_error("free choice");
    unequal+=least!=best;
    s.bonus=1+(c*137)%1000;
    LastDraw p(g,s.kinds,heads,top,s.mass,s.stay,s.bonus);
    M choice=0;
    for(int i=0;i<heads;++i){
      M value=s.solve(0,room,i);
      if(value!=p.score(i))throw std::logic_error("rewarded pile");
      choice=std::max(choice,value);
    }
    if(s.solve(0,room)!=choice||p.best(p.start,room)!=choice)
      throw std::logic_error("rewarded free choice");
  }
  std::cout<<"tests "<<tests<<" enabled "<<cases<<" two "<<scenarios[0]<<" three "
           <<scenarios[1]<<" four "<<scenarios[2]<<" pile scores "<<decisions
           <<" strict "<<unequal<<"\n";
}
