#pragma once
#include "features.h"
#include "core.hpp"
#include <cstdio>

namespace lane {
using namespace sheep;
struct Player {
  float w[D][64],b[64],u[64][64],d[64],policy[64],bias,prior[D];
  float v[128][64],vb[64],finish[64],end;
  bool load(const char* path){
    FILE* f=std::fopen(path,"rb");if(!f)return false;
    char header[4];
    bool ok=std::fread(header,1,4,f)==4 && !std::memcmp(header,"LN01",4) &&
       std::fread(this,1,sizeof(Player),f)==sizeof(Player) && std::fgetc(f)==EOF;
    std::fclose(f);
    return ok;
  }
  static void activate(float* h){
    for(int i=0;i<64;++i)h[i]=h[i]/(1.f+std::exp(-h[i]));
  }
  template<int Size> static void layer(const float* x,const float (&weights)[Size][64],const float* add,float* y){
    std::memcpy(y,add,64*sizeof(float));
    for(int k=0;k<Size;k+=4){
      const float a=x[k],b=x[k+1],c=x[k+2],d=x[k+3];
      for(int i=0;i<64;++i)y[i]+=(a*weights[k][i]+b*weights[k+1][i])+(c*weights[k+2][i]+d*weights[k+3][i]);
    }
    activate(y);
  }
  float evaluate(const float* x,float* pool=nullptr) const {
    float h[64],z[64];layer(x,w,b,h);layer(h,u,d,z);
    float out=bias;
    for(int i=0;i<D;i++)out+=x[i]*prior[i];
    for(int i=0;i<64;i++)out+=z[i]*policy[i];
    if(pool)for(int i=0;i<64;i++){
      pool[i]+=z[i]*.0625f;pool[64+i]=std::max(pool[64+i],z[i]);
    }
    return out;
  }
  float value(const float* pool)const{
    float h[64];layer(pool,v,vb,h);float a=end;
    for(int i=0;i<64;i++)a+=finish[i]*h[i];
    return a;
  }
};

// All geometry below belongs to a hypothesis. For matching counts only use
// seen inventory = total minus cards never seen; no individual hidden labels.
struct Input {
  Stats q{};
  bool prepare(const Sim& s){
    const auto& d=s.d;
    if(!d.nopen || d.nout || d.held>=0 || s.kinds>K || s.kinds<1 || d.slot>=CAP)return false;
    q.types=s.kinds;q.left=d.left;q.slot=d.slot;q.open=d.nopen;
    for(int t=0;t<q.types;++t){
      const int c=q.held[t]=d.cnt[t],f=q.free[t]=d.fr[t],p=q.dim[t]=d.pk[t];
      q.took[t]=s.tot[t]-d.uns[t]-f-p;
      q.known+=p;
      q.hit+=c==2&&f;q.pairs+=c==2;
      if(c+f>=3){++q.group;q.can+=c;}else q.loose+=c;
      if(c+f+p<3)q.locked+=c;else ++q.could;
    }
    for(int j=0;j<d.nopen;++j){
      int i=d.open[j],t=d.type[i],h=s.b.height[i];
      if(t<0||t>=q.types)return false;
      q.h=std::max(q.h,h);q.tall[t]=std::max(q.tall[t],h);
      for(int u:s.b.under[i])if(d.vis[u]&&d.blk[u]==1)++q.near[int(d.type[u])];
    }
    return q.hit||q.slot<6;
  }
  bool features(const Sim& s,int i,float* x)const{
    const auto& d=s.d;
    if(i<0 || i>=s.b.n || d.where[i]<0 || d.where[i]>=d.nopen)return false;
    Action a;
    a.type=d.type[i];a.h=s.b.height[i];a.load=s.b.load[i];a.n=0;
    if(a.type<0||a.type>=q.types||(q.hit&&q.held[a.type]!=2))return false;
    for(int u:s.b.under[i]){
      if(a.n>=6)break;
      int j=a.n++;
      a.blockers[j]=d.blk[u];a.visible[j]=d.vis[u];
      a.label[j]=d.vis[u]?d.type[u]:-1;
      a.childH[j]=s.b.height[u];
    }
    describe(q,a,x);
    return true;
  }
};
inline int greedy(const Player& model,const Sim& s){
  Input f;
  if(!f.prepare(s))return -1;
  float top=-1e30f;int best=-1;
  for(int k=0;k<s.d.nopen;++k){
    const int i=s.d.open[k];float x[D];
    if(!f.features(s,i,x))continue;
    const float score=model.evaluate(x);
    if(score>top||(score==top&&i<best))top=score,best=i;
  }
  return best;
}
} // namespace lane
