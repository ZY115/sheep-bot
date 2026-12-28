#pragma once
#include "features.h"
#include "outlook.h"
#include "core.hpp"
#include "topology.h"
#include "supply.h"
#include <cstdio>
#include <cstddef>
#include <stdexcept>

namespace lane {
using namespace sheep;
struct Player {
  float w[D][64],b[64],u[64][64],d[64],policy[64],bias,prior[D];
  float v[128][64],vb[64],finish[64],end;
  float fuse[64][64];
  float extra[Whole-D][64];
  float side[64][64];
  float proofs[ProofFeatures][64];
  float districtWeights[32][64];
  float shield[2]{};
  bool context=false,plus=false,publicInputs=false,tactical=false,capacity=false,supply=false,district=false;
  bool load(const char* path){
    FILE* f=std::fopen(path,"rb");if(!f)return false;
    char header[4]={};
    const bool read=std::fread(header,1,4,f)==4;
    context=header[3]=='2'||header[3]=='4'||header[3]=='6'||header[3]=='8';
    plus=header[3]>='3';
    publicInputs=header[3]>='5';
    tactical=header[3]>='7';
    district=header[2]=='3'&&tactical;
    capacity=(header[2]=='1'&&tactical)||district;
    supply=header[2]=='2'&&tactical;
    static_assert(offsetof(Player,fuse)==71240);
    const size_t bytes=offsetof(Player,fuse)+(context?sizeof(fuse):0);
    bool ok=read && !std::memcmp(header,"LN",2) && (header[2]=='0'||capacity||supply) && header[3]>='1' && header[3]<='8' &&
       std::fread(this,1,bytes,f)==bytes && (!plus||std::fread(extra,1,sizeof extra,f)==sizeof extra) &&
       (!publicInputs||std::fread(side,1,sizeof side,f)==sizeof side) &&
       (!tactical||std::fread(proofs,1,sizeof proofs,f)==sizeof proofs) &&
       (!district||std::fread(districtWeights,1,sizeof districtWeights,f)==sizeof districtWeights) &&
       (!capacity||std::fread(shield,1,sizeof shield,f)==sizeof shield) &&
       std::fgetc(f)==EOF;
    std::fclose(f);
    return ok;
  }
  static void activate(float* h){
    // With fast reciprocals, exp(>88.7f) can turn a valid SiLU tail into
    // NaN. The context layer can have much larger logits than the actor.
    for(int i=0;i<64;++i)h[i]=h[i]/(1.f+std::exp(std::min(80.f,-h[i])));
  }
  template<int Size> static void accumulate(const float* x,const float (&weights)[Size][64],float* y){
    for(int k=0;k<Size;k+=4){
      const float a=x[k],b=x[k+1],c=x[k+2],d=x[k+3];
      for(int i=0;i<64;++i)y[i]+=(a*weights[k][i]+b*weights[k+1][i])+(c*weights[k+2][i]+d*weights[k+3][i]);
    }
  }
  template<int Size> static void layer(const float* x,const float (&weights)[Size][64],const float* add,float* y){
    std::memcpy(y,add,64*sizeof(float));
    accumulate(x,weights,y);activate(y);
  }
  float evaluate(const float* x,float* pool=nullptr,float* embedding=nullptr,const float* publicData=nullptr,
                 const float* proof=nullptr,const float* neighbors=nullptr) const {
    float h[64],z[64];
    std::memcpy(h,b,sizeof h);
    accumulate(x,w,h);if(plus)accumulate(x+D,extra,h);
    if(publicInputs&&publicData)accumulate(publicData,side,h);
    if(tactical&&proof)accumulate(proof,proofs,h);
    if(district){
      if(!neighbors)throw std::logic_error("district model requires a public neighborhood");
      accumulate(neighbors,districtWeights,h);
    }
    activate(h);layer(h,u,d,z);
    float out=bias;
    for(int i=0;i<D;i++)out+=x[i]*prior[i];
    for(int i=0;i<64;i++)out+=z[i]*policy[i];
    if(capacity&&proof){
      float loss=0,margin=0;
      for(int j=18;j<21;++j)loss+=proof[j];
      for(int j=21;j<27;++j)margin+=proof[j];
      if(x[3]>=1.f)out-=shield[0]*loss;
      out-=shield[1]*margin;
    }
    if(pool)for(int i=0;i<64;i++){
      pool[i]+=z[i]*.0625f;pool[64+i]=std::max(pool[64+i],z[i]);
    }
    if(embedding)std::memcpy(embedding,z,sizeof z);
    return out;
  }
  float value(const float* pool)const{
    float h[64];layer(pool,v,vb,h);float a=end;
    for(int i=0;i<64;i++)a+=finish[i]*h[i];
    return a;
  }
  // Candidates interact through a permutation-invariant summary. The same
  // weight is applied to a feature for all actions at this observation.
  void rescore(const float* pool,const float* z,float* score,int n)const{
    if(!context||!n)return;
    float h[64],adjust[64]={};
    layer(pool,v,vb,h);
    for(int i=0;i<64;++i)for(int k=0;k<64;++k)adjust[k]+=h[i]*fuse[i][k];
    for(float& a:adjust)a=.25f*std::tanh(a);
    for(int i=0;i<n;++i){
      float add=0;
      for(int k=0;k<64;++k)add+=adjust[k]*z[64*i+k];
      score[i]+=add;
    }
  }
};

// All geometry below belongs to a hypothesis. For matching counts only use
// seen inventory = total minus cards never seen; no individual hidden labels.
struct Input {
  Stats q{};
  Topology topo;
  bool extended=false;
  bool prepare(const Sim& s,bool plus=false,const Guess* g=nullptr){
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
    if(!q.hit&&q.slot>=6)return false;
    if((extended=plus)){
      topo=Topology{};
      if(g)for(auto [t,h]:g->past)if(t>=0&&t<q.types&&h>0)topo.put(t,h);
      for(int i=0;i<s.b.n;++i){
        if(d.blk[i]&&!d.vis[i])continue;
        const int t=d.type[i],h=s.b.height[i];
        if(t<0||t>=q.types)return false;
        topo.put(t,h);
        if(d.blk[i]||d.where[i]<0)continue;
        int freed=0,hidden=0;
        for(int u:s.b.under[i])if(d.blk[u]==1){++freed;hidden+=!d.vis[u];}
        topo.offer(q,t,h,s.b.load[i],int(s.b.under[i].size()),freed,hidden);
      }
    }
    return true;
  }
  bool features(const Sim& s,int i,float* x,bool relaxed=false)const{
    const auto& d=s.d;
    if(i<0 || i>=s.b.n || d.where[i]<0 || d.where[i]>=d.nopen)return false;
    Action a;
    a.type=d.type[i];a.h=s.b.height[i];a.load=s.b.load[i];a.n=0;
    if(a.type<0||a.type>=q.types||(q.hit&&(!relaxed||q.slot>=6)&&q.held[a.type]!=2))return false;
    for(int u:s.b.under[i]){
      if(a.n>=6)break;
      int j=a.n++;
      a.blockers[j]=d.blk[u];a.visible[j]=d.vis[u];
      a.label[j]=d.vis[u]?d.type[u]:-1;
      a.childH[j]=s.b.height[u];
    }
    describe(q,a,x);
    if(extended)topo.encode(q,a,x);
    return true;
  }
};
inline int greedy(const Player& model,const Sim& s,float* selected=nullptr,bool relaxed=false,const Guess* g=nullptr){
  Input f;
  if(!f.prepare(s,model.plus,g))return -1;
  if(model.context){
    float pooled[128]={},saved[A*64],score[A];int candidates[A],n=0;
    for(int k=0;k<s.d.nopen;++k){
      int i=s.d.open[k];float x[Whole];
      if(!f.features(s,i,x,relaxed))continue;
      if(n==A)return -1;
      candidates[n]=i;score[n]=model.evaluate(x,pooled,saved+n*64);++n;
    }
    if(!n)return -1;
    model.rescore(pooled,saved,score,n);
    int j=0;
    for(int i=1;i<n;++i)if(score[i]>score[j]||(score[i]==score[j]&&candidates[i]<candidates[j]))j=i;
    if(selected)*selected=score[j];
    return candidates[j];
  }
  float top=-1e30f;int best=-1;
  for(int k=0;k<s.d.nopen;++k){
    const int i=s.d.open[k];float x[Whole];
    if(!f.features(s,i,x,relaxed))continue;
    const float score=model.evaluate(x);
    if(score>top||(score==top&&i<best))top=score,best=i;
  }
  if(selected)*selected=top;
  return best;
}
} // namespace lane
