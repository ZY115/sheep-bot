// Learned routing between two public players. Neither game ids nor
// exploration outcomes enter the routing function or the two experts.
#pragma once
#include "belief.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace lane {
struct Router {
  float limit;
  float local[232][64],lb[64],state[128][64],sb[64],gate[64],gb,output[64],ob;
  bool load(const char* path){
    FILE* f=std::fopen(path,"rb");if(!f)return false;
    static_assert(sizeof(Router)==(1+232*64+64+128*64+64+65+65)*sizeof(float));
    char header[4];
    bool ok=std::fread(header,1,4,f)==4&&!std::memcmp(header,"MX01",4)&&
            std::fread(this,1,sizeof(Router),f)==sizeof(Router)&&std::fgetc(f)==EOF&&
            limit>=0&&limit<=10;
    std::fclose(f);
    return ok;
  }
  static float dot(const float* x,const float* w,float b){
    for(int i=0;i<64;++i)b+=x[i]*w[i];
    return b;
  }
  void blend(const std::vector<Moments>& rows,std::vector<float>& a,const std::vector<float>& b,
             double temp=1.)const{
    static_assert(Features==192&&ProofFeatures==32);
    if(rows.empty()||rows.size()!=a.size()||a.size()!=b.size()||temp<=0)
      throw std::logic_error("routing inputs");
    float best=*std::max_element(a.begin(),a.end()),next=*std::max_element(b.begin(),b.end());
    float pool[128]={};
    std::fill(pool+64,pool+128,-1.e4f);
    std::vector<float> adjust(a.size());
    for(size_t k=0;k<a.size();++k){
      float x[232],z[64];
      std::copy_n(rows[k].sum,192,x);
      std::copy_n(rows[k].proof,32,x+192);
      float u=a[k]-best,v=b[k]-next,d=std::clamp(u-v,-8.f,8.f);
      x[224]=std::max(-8.f,u);x[225]=std::max(-8.f,v);x[226]=d;x[227]=std::abs(d);
      x[228]=std::exp(u);x[229]=std::exp(v);x[230]=u==0;x[231]=v==0;
      Player::layer(x,local,lb,z);
      for(int i=0;i<64;++i){
        pool[i]+=z[i]*.0625f;
        pool[i+64]=std::max(pool[i+64],z[i]);
      }
      if(limit>0)adjust[k]=limit*std::tanh(dot(z,output,ob));
    }
    float h[64];Player::layer(pool,state,sb,h);
    double ratio=.5*std::exp(std::clamp(-double(dot(h,gate,gb)),-60.,60.));
    // With zero initial outputs, use exactly the arithmetic of MERGE=0
    // RATIO=50, down to the individual float casts after normalization.
    for(size_t k=0;k<a.size();++k){
      float u=float((a[k]-best)/temp),v=float((b[k]-next)/temp);
      a[k]=float((u+ratio*v)/(1.+ratio)+adjust[k]/temp);
    }
  }
};
} // namespace lane
