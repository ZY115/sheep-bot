// An order-invariant description of several reconstructions for the SAME
// observation. Inputs have no access to a reference board, level id or rng seed.
#pragma once
#include "player.hpp"
#include "guess.hpp"
namespace lane {
constexpr int Side=64,Features=Whole+Side;
struct Moments {
  enum { Variances=24 };
  float sum[Features]{},square[Variances]{};
  float proof[ProofFeatures]{};
  float neighbors[32]{};
  int count=0;
  static constexpr int index[Variances]={0,12,40,41,42,43,44,45,46,48,49,50,
      51,57,64,65,68,88,93,96,112,114,116,121};
  void append(const float* x) {
    ++count;
    for(int k=0;k<Whole;++k)sum[k]+=x[k];
    for(int j=0;j<Variances;++j){
      float v=x[index[j]];square[j]+=v*v;
    }
  }
  void close(const View& v,int tile){
    const int t=v.type[tile];
    for(int k=0;k<Whole;++k)sum[k]/=count;
    auto* a=sum+Whole;
    for(int j=0;j<Variances;++j){
      float mean=sum[index[j]];
      a[j]=std::sqrt(std::max(0.f,square[j]/count-mean*mean));
    }
    const auto p=v.pos[tile];
    const int x=std::min(p.x,56-p.x);
    a[24]=x/28.f;a[25]=p.y/64.f;a[26]=-p.z/24.f;
    a[27]=v.pile[tile]*.1f;a[28]=v.pile[tile]>0;a[29]=v.pile[tile]==1;
    a[30]=int(v.past.size())/200.f;a[31]=int(v.pos.size())/40.f;
    a[32]=x<=4;a[33]=p.y>=48;a[34]=p.y<8;
    a[35]=int(v.fog.size())/18.f;
    // Distances to the visible slivers of unidentified faces.
    for(auto f:v.fog){
      int dx=2*f[0]-2*p.x-4,dy=2*f[1]-2*p.y-4;
      int r=dx*dx+dy*dy;
      a[36]+=(r<=192)*.5f;a[37]+=(r<=512)*.25f;
      a[38]+=(r<=1280)*.125f;
    }
    auto mirror=[&](const Pos& q){return q.x==56-p.x&&q.y==p.y;};
    for(size_t i=0;i<v.pos.size();++i)if(int(i)!=tile){
      auto q=v.pos[i];int dx=p.x-q.x,dy=p.y-q.y,r=dx*dx+dy*dy;
      const int same=v.type[i]==t,free=v.lit[i];
      if(free&&v.pile[i]>0){a[39]+=.5f;a[40]+=same;}
      a[41]+=mirror(q)&&free;
      a[42]+=(r<=144&&free)*.25f;a[43]+=(r<=144&&!free)*.25f;
      a[44]+=(r<=512)*.0625f;
      a[45]+=same&&r<=144;a[46]+=(same&&r<=512)*.5f;
      a[47]+=(same&&std::abs(q.z-p.z)<=1)*.5f;
    }
    int clear=0;
    for(size_t i=0;i<v.past.size();++i){
      auto q=v.past[i];int dx=p.x-q.x,dy=p.y-q.y,r=dx*dx+dy*dy;
      const int same=v.pastType[i]==t;
      a[48]+=mirror(q)*.0625f;
      a[49]+=(dx==0&&dy==0)*.1f;
      a[50]+=(r<64)*.05f;
      a[51]+=(r<=144)*.025f;
      a[52]+=(same&&r<=144)*.5f;
      a[53]+=(same&&r<=512)*.25f;
      a[54]+=(same&&q.z==p.z)*.5f;
      a[55]+=(same&&std::abs(q.z-p.z)<=2)*.25f;
      clear+=same;
    }
    a[56]=clear/15.f;a[57]=clear>=12;a[58]=clear>=15;
    a[59]=a[53]>0&&sum[18]>0;
    a[60]=a[28]>0&&sum[18]>0;
    a[61]=a[28]>0&&sum[27]>0;
    a[62]=a[28]>0&&sum[27]==0;
    a[63]=a[36]>0&&sum[64]>0;
  }
};
// Root inference. A reconstruction may contain invented unblocked tiles.
// Only a recognized face in the actual View belongs in the inventory. The
// geometry contributes depth and relationships, never an extra legal move.
struct Projected {
  Stats q{};
  Topology topo{};
  int blockers[MAXN]{};
  bool prepare(const Guess& g,const View& v,int kinds){
    const int seen=int(v.pos.size());
    const auto& b=g.b;
    if(kinds<1||kinds>K||b.n>MAXN||seen>b.n||seen<=0||seen!=int(v.type.size())||
       v.pos.size()!=v.lit.size()||v.pastType.size()!=v.past.size()||v.held>=0||v.bar.size()>=CAP)return false;
    q.types=kinds;q.slot=int(v.bar.size());q.left=b.n;
    for(int i=0;i<b.n;++i)blockers[i]=b.blockers[i];
    for(int i=0;i<b.n;++i)if(g.s.gone[i]){
      --q.left;
      for(int u:b.under[i])--blockers[u];
      int t=g.s.type[i];
      if(t>=0&&t<kinds)topo.put(t,b.height[i]);
    }
    for(auto [t,h]:g.past)if(t>=0&&t<kinds&&h>0)topo.put(t,h);
    for(int t:v.bar){
      if(t<0||t>=kinds||++q.held[t]>2)return false;
    }
    for(int t:v.pastType){
      if(t<0||t>=kinds)return false;
      ++q.took[t];
    }
    for(int i=0;i<seen;++i){
      const int t=v.type[i],h=b.height[i];
      if(t>=kinds||(v.lit[i]&&t<0)||g.s.gone[i])return false;
      if(t<0)continue;
      topo.put(t,h);
      if(v.lit[i]){
        ++q.open;++q.free[t];q.h=std::max(q.h,h);q.tall[t]=std::max(q.tall[t],h);
      }else{
        ++q.known;++q.dim[t];q.near[t]+=blockers[i]==1;
      }
    }
    for(int t=0;t<kinds;++t){
      int c=q.held[t],f=q.free[t],n=c+f;
      q.hit+=c==2&&f>0;q.pairs+=c==2;
      if(n>=3){++q.group;q.can+=c;}else q.loose+=c;
      if(n+q.dim[t]<3)q.locked+=c;else ++q.could;
    }
    for(int i=0;i<seen;++i)if(v.lit[i]){
      int free=0,hidden=0;
      for(int u:b.under[i])if(blockers[u]==1){++free;hidden+=u>=seen||v.type[u]<0;}
      topo.offer(q,v.type[i],b.height[i],b.load[i],int(b.under[i].size()),free,hidden);
    }
    return q.h>0&&(q.slot<6||q.hit);
  }
  bool features(const Guess& g,const View& v,int i,float* x)const{
    if(i<0||i>=int(v.lit.size())||!v.lit[i]||(q.slot==6&&q.held[v.type[i]]!=2))return false;
    Action a;
    a.type=v.type[i];a.h=g.b.height[i];a.load=g.b.load[i];a.n=0;
    for(int u:g.b.under[i]){
      if(a.n==6)break;
      int j=a.n++;
      a.blockers[j]=blockers[u];a.visible[j]=u<int(v.type.size())&&v.type[u]>=0;
      a.label[j]=a.visible[j]?v.type[u]:-1;a.childH[j]=g.b.height[u];
    }
    describe(q,a,x);topo.encode(q,a,x);return true;
  }
};
inline bool collect(const std::vector<Guess>& gs,const View& v,int kinds,
                    const std::vector<int>& legal,int limit,std::vector<Moments>& rows){
  if(gs.empty()||legal.empty()||v.pastType.size()!=v.past.size()||
     v.pos.size()!=v.pile.size()||v.pos.size()!=v.lit.size()||v.pos.size()!=v.type.size())return false;
  const int n=std::min(int(gs.size()),limit);
  rows.assign(legal.size(),Moments{});
  std::vector<std::array<float,Whole>> obs(legal.size());
  for(int w=0;w<n;++w){
    const auto& g=gs[w*gs.size()/n];
    if(g.count(kinds)>K)continue;
    Projected input;
    if(!input.prepare(g,v,kinds))continue;
    bool ok=true;
    for(size_t j=0;j<legal.size();++j){
      if(!input.features(g,v,legal[j],obs[j].data())){ok=false;break;}
    }
    if(ok)for(size_t j=0;j<legal.size();++j)rows[j].append(obs[j].data());
  }
  if(!rows[0].count)return false;
  for(size_t j=0;j<legal.size();++j)rows[j].close(v,legal[j]);
  return true;
}
} // namespace lane
