#pragma once
// 原有抽样器在选中一张牌后，对新露出图案的概率预测。模拟器与实机计分共用。
#include <cassert>
#include <fstream>
#include <iomanip>
#include <numeric>
#include "screen.hpp"
#include "tree.hpp"
#include "frontier.hpp"
using namespace sheep;

using Mass = std::array<double,MAXT+1>;
static Mass prior(int seen) {
  // 最后一类是本局从没见过的图案，给它留出少量概率。
  const int n=std::max(15,seen)+1;
  Mass p{};
  for(int k=0;k<seen;k++)p[k]=1./n;
  p[seen]=double(n-seen)/n;
  return p;
}

static Mass predict(const View& v,int x,int distinct,int mask){
  const int types=std::max(15,distinct);
  Budget bud;bud.rollouts=1;bud.seed=v.past.size()+1;
  Law law;enableAdaptive(v,types,bud,law,mask);
  assert(bud.blindMode && !v.moves && !v.shuffles && !v.undos && v.hidden<0);
  std::vector<Tower> current;
  Muse muse(v,bud.seed,1,&current,law);
  auto gs=Blind::infer([&](const Law& now){return muse(32,now);},types,law,bud);
  assert(!law.sure && !bud.real && !gs.empty());
  if(bud.adapt & BELIEF)bud.ruled=.66;
  const auto p=policyFor(bud);
  std::vector<Dealer> table;
  // 直接复用搜索用的抽样器。这里不用它选动作，也不把未知图案输入评分器。
  search(gs,types,p,nullptr,bud,true,0.,nullptr,&table);
  auto mass=prior(distinct);
  for(double& z:mass)z*=8.;
  for(size_t j=0;j<table.size();j++){
    const auto& d=table[j];
    if(!bare(d.g,x))continue;
    Sim sim(d.g.b,p);
    for(int k=0;k<8;k++){
      Rng r(1160081*bud.seed+101*j+k);
      d.deal(sim,r);
      if(sim.d.where[x]<0 || sim.d.where[x]>=sim.d.nopen)continue;
      std::array<int16_t,MAXT> before;
      std::copy_n(sim.d.uns,MAXT,before.begin());
      sim.step(x);
      for(int t=0;t<sim.kinds;t++){
        int n=before[t]-sim.d.uns[t];assert(n>=0);
        mass[std::min(t,distinct)]+=n;
      }
    }
  }
  const double total=std::accumulate(mass.begin(),mass.end(),0.);
  for(double& z:mass)z/=total;
  return mass;
}
