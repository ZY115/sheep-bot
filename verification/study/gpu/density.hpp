// Exported face predictor. Reconstruct its input from an unfilled hypothesis
// and remembered public observations. No access to sampled or actual labels.
#pragma once
#include "conditional.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
namespace face {
using Raw=std::array<float,F>;
using Scores=std::array<float,T>;
struct Density {
  float a[F][64],b[64],u[64][32],d[32],pool[64][32],v[32],
        mid[32][32],e[32],w[32],offset;
  bool read(const char* file){
    FILE* f=std::fopen(file,"rb");
    if(!f)return false;
    char tag[4];
    const bool ok=std::fread(tag,1,4,f)==4 && !std::memcmp(tag,"FD01",4) &&
          std::fread(this,1,sizeof(Density),f)==sizeof(Density)&&std::fgetc(f)==EOF;
    std::fclose(f);return ok;
  }
  static void rows(const std::vector<Point>& set,const Point& p,int kinds,Raw* x){
    Hist hist[T]={},all{};
    Summary q{};
    for(auto& z:set){
      ++all.n;
      all.above+=z.h>p.h;
      all.bin[7]+=z.h==p.h;
      if(z.t>=0&&z.t<kinds)observe(hist[z.t],z.x-p.x,z.y-p.y,z.h,z.h-p.h);
    }
    for(int i=0;i<kinds;++i)census(q,hist[i]);
    for(int i=0;i<T;++i)features(p,kinds,all,hist[i],q,x[i].data());
  }
  Scores predict(const Raw* x,int kinds,int want)const{
    float h[T][32],p[64]={};
    for(int j=0;j<want;++j){
      float y[64];
      std::memcpy(y,b,sizeof(y));
      for(int i=0;i<F;++i)if(x[j][i]!=0){
        for(int t=0;t<64;++t)y[t]+=x[j][i]*a[i][t];
      }
      std::memcpy(h[j],d,sizeof(d));
      for(int i=0;i<64;++i)if(y[i]>0)
        for(int t=0;t<32;++t)h[j][t]+=u[i][t]*y[i];
      for(int t=0;t<32;++t){
        float z=h[j][t]=std::max(0.f,h[j][t]);
        if(j<kinds){
          p[t]+=z*.0625f;p[32+t]=std::max(p[32+t],z);
        }
      }
    }
    float g[32];
    for(int t=0;t<32;++t)g[t]=v[t]+e[t];
    for(int i=0;i<64;++i)if(p[i]>0)
      for(int t=0;t<32;++t)g[t]+=pool[i][t]*p[i];
    Scores result{};
    for(int j=0;j<want;++j){
      float z[32];std::memcpy(z,g,sizeof(z));
      for(int i=0;i<32;++i)if(h[j][i]>0)
        for(int t=0;t<32;++t)z[t]+=mid[i][t]*h[j][i];
      float sum=offset;
      for(int t=0;t<32;++t)sum+=w[t]*std::max(0.f,z[t]);
      result[j]=sum;
    }
    return result;
  }
  Scores estimate(const std::vector<Point>& set,int index,int k)const{
    Raw x[T];
    rows(set,set[index],k,x);
    return predict(x,k,k);
  }
};
static_assert(sizeof(Density)==(F*64+64+64*32+32+64*32+32+32*32+32+32+1)*sizeof(float));
} // namespace face
