#pragma once
#include "player.hpp"
#include "summary.h"

namespace lane {
struct Outcome {
  float win,progress,shortTerm,longTerm;
};
struct Forecast {
  float a[WIDTH][64],b[64],u[64][32],c[32],v[32][4],d[4];

  bool load(const char* path){
    FILE* f=std::fopen(path,"rb");
    if(!f)return false;
    char header[4];
    const bool ok=std::fread(header,1,4,f)==4 && !std::memcmp(header,"CV01",4) &&
      std::fread(this,1,sizeof(Forecast),f)==sizeof(Forecast) && std::fgetc(f)==EOF;
    std::fclose(f);
    return ok;
  }
  Outcome evaluate(const int* x) const {
    float first[64],second[32],result[4];
    std::memcpy(first,b,sizeof(b));std::memcpy(second,c,sizeof(c));std::memcpy(result,d,sizeof(d));
    for(int i=0;i<WIDTH;++i)if(x[i]){
      float z=float(x[i]);
      for(int j=0;j<64;++j)first[j]+=z*a[i][j];
    }
    for(int i=0;i<64;++i)if(first[i]>0)
      for(int j=0;j<32;++j)second[j]+=first[i]*u[i][j];
    for(int i=0;i<32;++i)if(second[i]>0)
      for(int j=0;j<4;++j)result[j]+=second[i]*v[i][j];
    for(float& z:result)z=1.f/(1.f+std::exp(-std::clamp(z,-40.f,40.f)));
    return {result[0],result[1],result[2],result[3]};
  }
  static bool inventory(const Sim& s,int* x){
    Input view;
    if(!view.prepare(s))return false;
    const auto& d=s.d;
    const auto& q=view.q;
    totals(q,x);
    for(int t=0;t<q.types;++t)suit(q,t,x);
    for(int k=0;k<d.nopen;k++){
      int i=d.open[k];Action action;
      action.type=d.type[i];action.h=s.b.height[i];action.load=s.b.load[i];action.n=0;
      if(action.h<1)return false;
      for(int u:s.b.under[i]){
        if(action.n>=6)break;
        int z=action.n++;
        action.blockers[z]=d.blk[u];action.visible[z]=d.vis[u];
        action.label[z]=d.vis[u]?d.type[u]:-1;
      }
      opening(q,action,x);
    }
    return true;
  }
  Outcome predict(const Sim& s) const {
    if(s.done())return s.d.slot?Outcome{}:Outcome{1,1,1,1};
    int x[WIDTH]={};
    return inventory(s,x)?evaluate(x):Outcome{};
  }
};
static_assert(sizeof(Forecast)==(WIDTH*64+64+64*32+32+32*4+4)*sizeof(float));
} // namespace lane
