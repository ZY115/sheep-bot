// Per-action public inputs for learning the risk of closing the last
// legal route. No state from the simulator or certificate solver is used.
#pragma once
#include "exits.hpp"
#include "clearance.hpp"
#include "player.hpp"
namespace lane {
struct Exposure {
  static constexpr int Dim=384;
  using Row=std::array<float,Dim>;
  using Rows=std::vector<Row>;
  using F=Frontier;
  using Set=F::Set;
  static bool possible(const Skyline& g,int count){
    return count>=2&&g.n<=F::Capacity&&g.q.slot>=2&&g.q.slot<=5;
  }
  // Gate is always a function of the public observation, including the
  // opportunities that are sampled less often in the training simulator.
  static bool urgent(const Stats& q){
    return q.slot>=3&&(!q.group||(!q.hit&&q.slot>=4&&q.group<2));
  }
  static void demands(const F& f,int t,Set removed,Set lit,const Exits& e,float* x){
    const int slot=f.occupied+1-3*(f.bar[t]==2);
    int held=0,dead=0,shortfall=0,reach=0,bound=0,pairs=0,shortPair=0;
    int fresh=0,one=0,repeat=0,need=0,near=0;
    for(int u=0;u<K;++u){
      int c=(f.bar[u]+(t==u))%3;
      Set available=f.color[u]&~removed;
      int direct=c+F::count(available&lit);
      int stock=c+F::count(available);
      const int missing=(3-stock%3)%3;
      held+=c*(direct<3);dead+=c*(stock<3);
      shortfall+=c*missing;reach+=c*(e.number[u]>0);bound+=c*(e.sizes[u]==7-slot);
      pairs+=c==2;shortPair+=c==2&&stock==2;
      fresh+=direct>=3;one+=direct==2;
      repeat+=stock>=6;need+=missing;near+=stock>=3&&direct==2;
    }
    x[0]=slot/6.f;x[1]=held*.25f;x[2]=dead*.25f;x[3]=shortfall*.125f;
    x[4]=reach*.25f;x[5]=bound*.25f;x[6]=pairs*.5f;x[7]=shortPair*.5f;
    x[8]=fresh*.25f;x[9]=one*.25f;x[10]=repeat*.25f;x[11]=need*.0625f;
    x[12]=near*.25f;x[13]=F::count(lit)*.0625f;x[14]=f.bar[t]*.5f;
    x[15]=f.bar[t]==2;
  }
  static bool encode(const View& v,const Skyline& g,const std::vector<int>& legal,
                     const std::vector<Moments>& inputs,const std::vector<Candidate>& ordered,
                     int count,Rows& out){
    if(!possible(g,count)||int(ordered.size())<count||legal.size()!=ordered.size()
       ||inputs.size()!=legal.size())return false;
    F f;
    if(!f.prepare(v,g,3,0))return false;
    Set bright=0;
    int local[F::Capacity];std::fill_n(local,F::Capacity,-1);
    for(int i=0;i<g.n;++i)if(v.lit[i])bright|=F::bit(i);
    for(int j=0;j<int(legal.size());++j)local[legal[j]]=j;
    Space budget{};
    const bool exact=budget.evaluate(f,g.q.group);
    Clearance cover{};
    const bool detail=cover.compute(f,11-g.q.slot,768,true);
    out.assign(count,Row{});
    for(int j=0;j<count;++j){
      int i=ordered[j].tile,t=v.type[i];
      Set token=F::bit(i);
      if(local[i]<0||!(bright&token)||f.closure[i]!=token)return false;
      float* x=out[j].data();
      std::copy_n(inputs[local[i]].sum,192,x);
      prospects(g.q,g.option[i],x+192);
      if(exact)budget.describePick(i,x+224);
      Set opened=0,parents=0,one=0;
      for(int h=0;h<f.size;++h)if(h!=i&&(token&f.closure[h])){
        parents|=F::bit(h);
        if(F::count(f.closure[h])==2)opened|=F::bit(h);
        else if(F::count(f.closure[h])==3)one|=F::bit(h);
      }
      Set free=(bright&~token)|opened;
      Exits e;
      e.examine(f,i,free);
      e.write(x+256,t,free);
      Supply::describe(g.q,g.option[i],g.topo,x+288);
      if(detail){
        x[320]=1;
        for(int rule=1;rule<=20;++rule)x[320+rule]=cover.reward(i,rule)*.25f;
        x[341]=cover.pairCount(i)*.125f;
        x[342]=std::popcount(cover.coverage(i))/64.f;
        x[343]=bool(cover.goal[t]&token);
      }
      x[344]=F::count(opened)*.25f;x[345]=F::count(parents)*.0625f;
      x[346]=F::count(one)*.25f;x[347]=F::count(opened&e.starts)*.5f;
      x[348]=bool(e.mandatory&opened);x[349]=bool(opened&f.color[t]);
      x[350]=bool(one&f.color[t]);x[351]=F::count(opened&e.optional)*.5f;
      demands(f,t,token,free,e,x+352);
      auto p=v.pos[i];
      int fog=0,aligned=0,inside=0;
      for(const auto& a:v.fog){
        int l=std::abs(a[0]-p.x-2),h=std::abs(a[1]-p.y-2);
        fog+=l<=6&&h<=6;aligned+=l<=6&&h<=6&&(l==2||h==2);
        inside+=l<=2&&h<=2;
      }
      x[368]=fog*.25f;x[369]=aligned*.5f;x[370]=inside;
      x[371]=v.fog.size()*.0625f;x[372]=v.pile[i]*.125f;x[373]=v.past.size()/240.f;
      x[374]=p.x/56.f;x[375]=p.y/72.f;
      // Optional policy fields can all be masked for a rank-blind control.
      x[376]=j*.2f;x[377]=!j;x[378]=j==1;x[379]=j==2;
      x[380]=ordered[j].prior;x[381]=std::log(std::max(1.e-20f,x[380]))*.1f;
      x[382]=ordered[0].prior;x[383]=ordered[1].prior;
    }
    return true;
  }
};
} // namespace lane
