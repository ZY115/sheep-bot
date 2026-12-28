#include "core.hpp"
#include "finish.hpp"
#include <iostream>
#include <unordered_map>
using namespace sheep;
// Independent exhaustive one-click DFS for small boards. The move order, tray
// updates, legality checks, and cache differ from the macro-triple solver.
bool brute(const Board& b,const std::vector<int8_t>& t,unsigned gone,int slots,
           std::array<int,MAXT> bar,std::unordered_map<unsigned,bool>& memo){
  if(slots>=CAP)return false;
  if(std::popcount(gone)==b.n)return !slots;
  if(auto it=memo.find(gone);it!=memo.end())return it->second;
  for(int i=0;i<b.n;++i){
    if(gone>>i&1)continue;
    bool open=true;
    for(int u:b.above[i])open&=bool(gone>>u&1);
    if(!open)continue;
    auto next=bar;
    next[t[i]]=(next[t[i]]+1)%3;
    if(brute(b,t,gone|(1u<<i),slots+(next[t[i]]?1:-2),next,memo))return memo[gone]=true;
  }
  return memo[gone]=false;
}

int main(){
  Rng r(9832549);
  int trials=0,wins=0,losses=0;
  for(int caseId=0;caseId<5000;++caseId){
    int n=9+3*r.below(4);
    Board b;std::vector<int8_t> t(n);
    for(int i=0;i<n;++i){
      b.pos.push_back({4*r.below(5),4*r.below(4),r.below(3)?i:-i});
      t[i]=int8_t((i/3)%(caseId%2?n/3:3));
      std::swap(t[i],t[r.below(i+1)]);
    }
    b.build();State state;state.type.assign(t.begin(),t.end());state.gone.assign(n,0);
    Sim s(b,Policy::sorted());s.load(state,t);
    unsigned gone=0;
    for(int j=r.below(8);j>0&&s.d.slot<6&&s.d.nopen;--j){
      int i=s.d.open[r.below(s.d.nopen)];s.dryStep(i);gone|=1u<<i;
    }
    Finish f;
    if(!f.init(s))return 2;
    std::unordered_map<unsigned,bool> memo;
    for(int j=0;j<s.d.nopen;++j){
      int i=s.d.open[j];
      std::array<int,MAXT> bar{};std::copy_n(s.d.cnt,MAXT,bar.begin());
      bar[t[i]]=(bar[t[i]]+1)%3;
      bool ok=brute(b,t,gone|(1u<<i),s.d.slot+(bar[t[i]]?1:-2),bar,memo);
      int v=f.tryClick(i,200000);
      if(v==Finish::Unknown || (v==Finish::Yes)!=ok){
        std::cerr<<caseId<<" "<<i<<" expected "<<ok<<" got "<<v<<"\n";return 1;
      }
      if(ok)++wins;else ++losses;
      ++trials;
    }
  }
  std::cout<<trials<<" complete comparisons, "<<wins<<" wins, "<<losses<<" losses\n";
}
