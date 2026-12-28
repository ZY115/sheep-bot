// Exhaustive action-by-action expectimax with direct parent masks. No
// closure reduction, folding, empirical weights, or learned evaluator.
#include "screen.hpp"
#include "gpu/double_draw.hpp"
#include "gpu/lastdraw.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <numeric>
using Value=std::int64_t;
using D=lane::DoubleDraw;
struct Test {
  int n=0,k=0,rate[24]{},depth=0,repeated=0,bonus=0,len[64]{},type[64]{},tray[24]{},space=0;
  unsigned parent[64]{};
  Value power[5]{1};
  int total=0;
  Value walk(unsigned used,int slots,int h,int d,int forced=-1){
    if(h>=2)return (100+bonus)*power[d];
    Value v=100*h*power[d];
    for(int i=0;i<n;++i){
      if(forced>=0&&i!=forced)continue;
      if((used&(1U<<i))||(parent[i]&~used))continue;
      int t=type[i];
      int hit=tray[t]==2;
      if(!hit&&slots==6)continue;
      tray[t]=(tray[t]+1)%3;
      Value s=0;
      if(len[i]&&d>0){
        int pos=n++;
        len[pos]=len[i]-1;
        for(int f=0;f<k;++f){
          int weight=rate[f]+(f==t?repeated:0);
          if(!weight)continue;
          type[pos]=f;
          s+=weight*walk(used|(1U<<i),slots+1-3*hit,h+hit,d-1);
        }
        --n;
      }else s=walk(used|(1U<<i),slots+1-3*hit,h+hit,d);
      tray[t]=(tray[t]+2)%3;
      v=std::max(v,s);
      if(v==(100+bonus)*power[d])break;
    }
    return v;
  }
  void setup(lane::Frontier& g){
    g.size=n;g.occupied=space;g.horizon=1;g.limit=16;
    for(int i=0;i<n;++i)g.add(i,type[i],parent[i]);
    for(int t=0;t<k;++t){g.bar[t]=tray[t];total+=rate[t];}
    total+=repeated;
    for(int i=1;i<=4;++i)power[i]=power[i-1]*total;
  }
  void show()const{
    std::cout<<" bar";
    for(int j=0;j<k;++j)for(int t=0;t<tray[j];++t)std::cout<<" "<<j;
    std::cout<<" heads";
    for(int j=0;j<n;++j)std::cout<<" "<<type[j]<<"+"<<len[j]<<"/"<<parent[j];
    std::cout<<" rate";
    for(int j=0;j<k;++j)std::cout<<" "<<rate[j];
    std::cout<<" repeat "<<repeated<<" depth "<<depth<<" extra "<<bonus;
  }
};
int main(int argc,char**argv){
  const int tries=argc>1?std::stoi(argv[1]):20000;
  std::mt19937 r(40374719U);
  auto uniform=[&](int hi){return int(r()%hi);};
  int counted=0,actions=0,compared=0,changed=0,strict=0,stopped=0,example=0;
  int per[5]={};
  std::int64_t saved=0;
  for(int j=0;j<tries;++j){
    Test s;
    s.depth=uniform(5);
    s.n=1+uniform(s.depth<3?7:(s.depth==3?5:4));
    s.k=3+uniform(s.depth<=2?5:3);
    s.space=2+uniform(5);
    for(int i=0;i<s.space;){
      int t=uniform(s.k);
      if(s.tray[t]<2)++s.tray[t],++i;
    }
    int count=0;
    lane::LastDraw::Top heads[6]{};
    for(int i=0;i<s.n;++i){
      s.type[i]=uniform(s.k);
      for(int a=0;a<i;++a)if(!uniform(5))s.parent[i]|=1u<<a;
      if(!s.parent[i]&&count<4&&uniform(3)){
        s.len[i]=1+uniform(4);
        heads[count++]={i,s.type[i],s.len[i]};
      }
    }
    bool flat=uniform(2);
    for(int t=0;t<s.k;++t)s.rate[t]=flat?1:uniform(4);
    if(!std::accumulate(s.rate,s.rate+s.k,0))s.rate[0]=1;
    s.repeated=flat?0:uniform(4);
    s.bonus=uniform(5)*50;
    lane::Frontier g;
    s.setup(g);
    D folded(g,s.k,s.len,s.rate,s.depth,s.repeated,s.bonus,5000000);
    D plain(g,s.k,s.len,s.rate,s.depth,s.repeated,s.bonus,5000000,false);
    D small(g,s.k,s.len,s.rate,s.depth,s.repeated,s.bonus,1);
    bool any=false;
    for(int i=0;i<s.n;++i){
      if(s.parent[i]||(s.space==6&&s.tray[s.type[i]]!=2)){
        if(folded.first(i)!=-1)return 2;
        continue;
      }
      Value a=s.walk(0,s.space,0,s.depth,i);
      Value b=folded.first(i),c=plain.first(i);
      if(a!=b||b!=c||folded.stopped||plain.stopped){
        std::cerr<<"mismatch "<<j<<" "<<i<<" expected "<<a<<" actual "<<b<<" plain "<<c<<std::endl;
        s.show();std::cout<<std::endl;return 3;
      }
      if(!small.stopped){
        Value v=small.first(i);
        if(small.stopped)++stopped;
        else if(v!=a)return 4;
      }
      ++actions;any=true;++per[s.depth];
    }
    counted+=any;saved+=plain.nodes-folded.nodes;
    if(s.space<3||s.space>5||count<2||s.depth<6-s.space||s.bonus==0||
       g.solve(0,g.occupied,1)>=8)continue;
    lane::LastDraw first(g,s.k,count,heads,s.rate,s.repeated);
    D one(g,s.k,s.len,s.rate,s.depth,s.repeated,0,5000000);
    Value a[6]{},b[6]{};
    for(int t=0;t<count;++t){
      int i=heads[t].tile;
      a[t]=first.score(t);b[t]=folded.first(i);
      auto exact=one.first(i);
      if(100*a[t]*one.denominator()!=exact*first.denominator()){
        s.show();
        int prior=s.bonus;s.bonus=0;
        auto brute=s.walk(0,s.space,0,s.depth,i);
        s.bonus=prior;
        std::cout<<" trial "<<j<<" action "<<i<<" old "<<a[t]<<"/"<<first.denominator()
                 <<" new "<<exact<<"/"<<one.denominator()<<" brute "<<brute
                 <<" nodes "<<one.nodes<<" stopped "<<one.stopped<<" known "<<g.solve(0,g.occupied,1)<<std::endl;
        return 5;
      }
    }
    ++compared;
    auto hi=*std::max_element(a,a+count),hi2=*std::max_element(b,b+count);
    bool common=false,diff=false;
    for(int t=0;t<count;++t){
      if(a[t]==hi&&b[t]==hi2)common=true;
      if((a[t]==hi)!=(b[t]==hi2))diff=true;
    }
    strict+=!common;changed+=diff;
    if(!common&&flat&&example<3){
      ++example;s.show();std::cout<<" numbers ";
      for(int t=0;t<count;++t)std::cout<<a[t]<<":"<<b[t]<<" ";
      std::cout<<" units "<<first.denominator()<<" "<<folded.denominator()<<std::endl;
    }
  }
  std::cout<<"trials "<<tries<<" legal "<<counted<<" actions "<<actions<<" depths";
  for(auto v:per)std::cout<<" "<<v;
  std::cout<<" budget "<<stopped<<" saved "<<saved<<" compared "<<compared
           <<" changed "<<changed<<" disjoint "<<strict<<std::endl;
}
