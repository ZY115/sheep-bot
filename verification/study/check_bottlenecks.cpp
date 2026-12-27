// Enumerate each reachable set with independent single-tap rules. Keep
// EVERY possible first tap for a set; tray order is immaterial after taps.
#include "gpu/bottlenecks.hpp"
#include <iostream>
#include <numeric>
#include <random>
using namespace lane;
#include "audit_suffix.hpp"
namespace {
using B=Bottlenecks;
using Bits=B::Bits;
void demand(bool b){if(!b)throw std::logic_error("invalid schedule check");}
struct Ref {
  Bits support[3]{};
  Bits core[3][16]{};
  long long states=0,transitions=0;
  void solve(int n,int kinds,const Bits* parent,const int* face,const int* start,int held){
    std::vector<unsigned> reach(1u<<n);
    for(unsigned taken=0;taken<reach.size();++taken){
      if(taken&&!reach[taken])continue;
      ++states;
      int tray[K]{};
      for(int i=0;i<kinds;++i)tray[i]=start[i];
      for(int i=0;i<n;++i)if(taken>>i&1)tray[face[i]]=(tray[face[i]]+1)%3;
      int m=std::accumulate(tray,tray+kinds,0);
      int cleared=(held+std::popcount(taken)-m)/3;
      demand(m<=6&&cleared>=0);
      for(int h=0;h<std::min(cleared,3);++h){
        for(unsigned bits=reach[taken];bits;bits&=bits-1){
          int pick=std::countr_zero(bits);
          if(support[h]>>pick&1)core[h][pick]&=taken;
          else core[h][pick]=taken;
        }
        support[h]|=reach[taken];
      }
      if(cleared>=3)continue;
      for(int i=0;i<n;++i)if(!(taken>>i&1)&&!(parent[i]&~Bits(taken))&&
                             (m<6||tray[face[i]]==2)){
        ++transitions;
        reach[taken|(1u<<i)]|=taken?reach[taken]:1u<<i;
      }
    }
  }
};
}
int main(int argc,char**argv){
  if(argc!=2)return 1;
  std::mt19937 rng(548903001);
  long long checked=0,forced=0,answers=0,all=0,multi=0,timeout=0,states=0,moves=0,better=0;
  long long suffixes=0,stopped=0;
  int total=std::stoi(argv[1]);
  for(int u=0;u<total;++u){
    int n=5+rng()%9,colors=2+rng()%6;
    Frontier f;
    f.size=n;
    int cap=rng()%7;
    int suits[16]{};
    Bits parents[16]{};
    for(int j=0;j<cap;++j){
      int k=rng()%colors;
      if(f.bar[k]<2){++f.bar[k];++f.occupied;}
    }
    int rate=rng()%8;
    for(int i=0;i<n;++i){
      suits[i]=rng()%colors;
      for(int j=0;j<i;++j)if(rng()%24<rate)parents[i]|=B::bit(j);
      f.add(i,suits[i],parents[i]);
    }
    Ref ref;
    ref.solve(n,colors,parents,suits,f.bar,f.occupied);
    states+=ref.states;moves+=ref.transitions;
    B calc{};
    if(!calc.evaluate(f,3,1000000)){
      if(calc.legal)++timeout;
      for(auto x:ref.support)if(!calc.legal)demand(!x);
      continue;
    }
    ++checked;
    for(int h=0;h<3;++h){
      demand(ref.support[h]==calc.support[h]);
      multi+=B::count(calc.support[h])>1;
      for(int i=0;i<n;++i)if(ref.support[h]>>i&1){
        auto c=calc.critical[h][i];
        demand(c==ref.core[h][i]&&(c>>i&1));++answers;
        for(int j=0;j<n;++j)if(i!=j){
          ++all;forced+=(c>>j)&1;
        }
      }
    }
    // Reindex a subset of small test cases above bit 63. Verify the
    // independent wide solver, both with and without hidden predecessors.
    if(u%31==0){
      exact_suffix::Direct direct{};
      using U=exact_suffix::U;
      auto wide=[](int j){return U(1)<<(1+10*j);};
      auto scatter=[&](Bits m){
        U v=0;
        for(int i=0;i<n;++i)if(m>>i&1)v|=wide(i);
        return v;
      };
      direct.g.size=128;
      direct.g.occupied=f.occupied;std::copy_n(f.bar,K,direct.g.bar);
      Bits actual[16]{},hidden=0;
      for(int i=0;i<n;++i){
        direct.g.add(1+10*i,suits[i],scatter(parents[i]));
        actual[i]=parents[i];
        if(parents[i]){
          direct.dim|=wide(i);
          if((u+unsigned(i))%3==0){
            hidden|=B::bit(i);
            actual[i]|=B::bit(n);
          }
        }else direct.lit|=wide(i);
      }
      for(int i=0;i<n;++i)if(f.closure[i]&hidden)direct.impossible|=wide(i);
      Ref less;
      less.solve(n,colors,actual,suits,f.bar,f.occupied);
      for(int h=0;h<3;++h)for(int i=0;i<n;++i)for(int j=0;j<2;++j){
        direct.cut=false;direct.work=0;
        auto z=direct.at(1+10*i,h+1,j);
        if(direct.cut){++stopped;continue;}
        auto& model=j?less:ref;
        demand(z.success==bool(model.support[h]&B::bit(i)));
        if(z.success)demand(z.forced==(scatter(model.core[h][i])&direct.dim));
        ++suffixes;
      }
    }
    B capped{};
    if(!capped.evaluate(f,3,10)&&capped.legal)++timeout;
    OptionsPolicy rule;
    rule.flags=1;
    Bits dim=0;
    for(int i=0;i<n;++i)if(parents[i])dim|=B::bit(i);
    for(int i=0;i<n;++i)if(calc.legal>>i&1)
      for(int j=0;j<n;++j)if(calc.legal>>j&1){
        auto benefit=rule.value(calc,i,j,dim);
        if(!benefit)continue;
        int extra=0;
        for(int h=0;h<3;++h)if(ref.support[h]>>i&1){
          demand((ref.support[h]>>j&1)&&!(dim&ref.core[h][j]&~ref.core[h][i]));
          extra+=B::count(dim&ref.core[h][i]&~ref.core[h][j]);
        }
        demand(extra==benefit);++better;
      }
  }
  std::cout<<total<<" instances "<<checked<<" with legal action "<<states<<" reachable sets "<<moves
           <<" transitions "<<answers<<" first-tap horizons "<<all<<" single exclusions "
           <<forced<<" indispensable "<<multi<<" multiple choices "<<better<<" subset improvements "
           <<timeout<<" incomplete checks "<<suffixes<<" direct tests "<<stopped<<" direct capped\n";
  demand(checked&&forced>0&&multi>0&&better>0);
}
