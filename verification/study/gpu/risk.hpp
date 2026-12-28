// Inputs to a short-horizon survival estimator. The graph, scores and
// current geometry are calculated before the judge supplies any labels.
#pragma once
#include "frontier.hpp"
namespace lane {
struct RiskInputs {
  static constexpr int N=256;
  using Row=std::array<float,N>;
  std::vector<Row> rows;
  std::vector<int> known;
  int maximum=0,best=0;
  bool collect(const View& v,const Skyline& graph,const std::vector<int>& legal,
               const std::vector<Moments>& features,const std::vector<float>& logits,int limit=512){
    if(legal.size()<2||legal.size()>A||graph.q.slot<2)return false;
    Frontier fg;
    if(!fg.prepare(v,graph,3,limit))return false;
    int available=0;
    known.reserve(legal.size());
    for(int i:legal){
      int u=fg.first(i);
      if(!u||u/8>=3)return false;
      maximum=std::max(maximum,u/8);
      known.push_back(u);
    }
    for(int u:known)available+=u/8==maximum;
    if(available<2)return false;
    float top=*std::max_element(logits.begin(),logits.end()),preferred=-1.e30f;
    int space=0,groups[K]={},choice=0;
    for(int u=0;u<int(legal.size());++u)if(known[u]/8==maximum){
      preferred=std::max(preferred,logits[u]);
      space=std::max(space,known[u]%8);
      choice+=groups[v.type[legal[u]]]++==0;
    }
    rows.resize(legal.size());
    for(int u=0;u<int(legal.size());++u){
      const int i=legal[u],t=v.type[i];
      const auto& q=graph.q;
      const auto& a=graph.option[i];
      auto* data=rows[u].data();
      std::copy_n(features[u].sum,Features,data);
      prospects(q,a,data+Features);
      auto* x=data+224;
      x[0]=maximum*.5f;x[1]=known[u]/8*.5f;x[2]=(known[u]%8)/7.f;
      x[3]=known[u]/8==maximum;x[4]=available/8.f;
      x[5]=space/7.f;x[6]=groups[t]/4.f;x[7]=choice/8.f;
      x[8]=std::max(-4.f,(logits[u]-top)*.2f);
      x[9]=std::clamp((logits[u]-preferred)*.2f,-4.f,4.f);
      x[10]=logits[u]==top;x[11]=logits[u]==preferred;
      if(known[u]/8==maximum&&logits[u]==preferred)best=u;
      int aligned=0,close=0,under=0,higher=0,mask=0;
      for(auto f:v.fog){
        int dx=std::abs(f[0]-v.pos[i].x-2),dy=std::abs(f[1]-v.pos[i].y-2);
        aligned+=dx<=6&&dy<=6&&(dx==2||dy==2);
        close+=dx<=6&&dy<=6;
        under+=dx<=2&&dy<=2;
      }
      for(int k=0;k<graph.n;k++)if(k!=i&&!v.lit[k]&&Board::overlap(v.pos[k],v.pos[i])){
        auto c=fg.closure[k];
        if(!c)continue;
        higher+=std::popcount(c)==2;
        mask|=1<<v.type[k];
      }
      x[12]=aligned*.5f;x[13]=close*.5f;x[14]=under;x[15]=higher;
      x[16]=std::popcount(unsigned(mask))*.5f;x[17]=bool(mask&(1<<t));
      int want=0,blocked=0,pairs=0,both=0,probable=0;
      for(int k=0;k<q.types;k++){
        int held=(q.held[k]+(t==k))%3;
        int open=q.free[k]-(t==k);
        int total=held+open;
        int rest=(3-(total+q.dim[k])%3)%3;
        want+=total==2;blocked+=total==2&&held;
        pairs+=held==2;
        both+=held==2&&rest;
        probable+=total==2&&rest;
      }
      x[18]=want*.2f;x[19]=blocked*.5f;x[20]=pairs*.5f;
      x[21]=both*.5f;x[22]=probable*.25f;
      x[23]=q.slot/6.f;x[24]=q.open/24.f;
      x[25]=q.known/24.f;x[26]=q.took[t]*.1f;
      x[27]=q.near[t];
      x[28]=q.held[t]==2&&known[u]/8==1;
      x[29]=v.pile[i]>0&&known[u]/8==maximum;
      x[30]=maximum==0;x[31]=maximum==1;
    }
    return true;
  }
};
} // namespace lane
