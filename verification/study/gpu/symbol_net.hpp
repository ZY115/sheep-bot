// Small CPU implementation of symbols.py. No dependencies on simulation.
#pragma once
#include "symbols.hpp"
#include <fstream>
namespace anticipate {
struct Estimates {
  P fresh{},bright{};
  double count=0,lit=0;
};
struct SymbolNet {
  float embed[128][64],bias[64],local[64][64],offset[64],pool[128][64];
  float next[64][64],shift[64],head[64][2],out[2],amount[64][2],base[2];
  bool load(const char* path){
    std::ifstream input(path,std::ios::binary);
    static_assert(sizeof(SymbolNet)==(128*64+64+64*64+64+128*64+64*64+64+2*(64*2+2))*4);
    char tag[4];
    return input.read(tag,4)&&!std::memcmp(tag,"SC01",4)&&
       input.read(reinterpret_cast<char*>(this),sizeof *this)&&input.peek()==EOF;
  }
  Estimates predict(const Symbols& features)const{
    const int n=int(features.rows.size());
    if(n<2||n>MAXT)throw std::logic_error("bad symbols vector");
    float summary[128]{},temp[64]={},adjust[64];
    std::array<float,64> embeddings[MAXT];
    for(int i=0;i<n;++i){
      auto& e=embeddings[i];
      lane::Player::layer(features.rows[i].data(),embed,bias,e.data());
      for(int j=0;j<64;++j){
        summary[j]+=e[j]*.0625f;
        summary[64+j]=std::max(summary[64+j],e[j]);
      }
    }
    lane::Player::accumulate(summary,pool,temp);
    for(int i=0;i<64;++i)adjust[i]=temp[i]+offset[i];
    lane::Player::activate(temp);
    float count=base[0],ratio=base[1];
    for(int i=0;i<64;++i){count+=temp[i]*amount[i][0];ratio+=temp[i]*amount[i][1];}
    Estimates result;
    result.count=std::exp(std::clamp(count,-16.f,3.f));
    result.lit=result.count/(1.+std::exp(std::min(80.f,-ratio)));
    for(int i=0;i<n;++i){
      float h[64],z[64];
      lane::Player::layer(embeddings[i].data(),local,adjust,h);
      lane::Player::layer(h,next,shift,z);
      float a=out[0],b=out[1];
      for(int j=0;j<64;++j){a+=z[j]*head[j][0];b+=z[j]*head[j][1];}
      result.fresh[i]=a+1.5f*features.rows[i][103];
      result.bright[i]=result.fresh[i]+b;
    }
    for(auto* values:{&result.fresh,&result.bright}){
      double top=*std::max_element(values->begin(),values->begin()+n);
      double sum=0;
      for(int i=0;i<n;++i)sum+=((*values)[i]=std::exp(std::max(-60.,(*values)[i]-top)));
      for(int i=0;i<n;++i)(*values)[i]/=sum;
    }
    return result;
  }
};
} // namespace anticipate
