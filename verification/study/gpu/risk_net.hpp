// Lightweight deployed head. All inputs are obtained from RiskInputs,
// independent of any simulator or hidden labels.
#pragma once
#include "risk.hpp"
#include <memory>
#include <fstream>
#include <stdexcept>
namespace lane {
struct RiskNet {
  float base[256][64],bias[64],context[128][64],joint[64][64],offset[64];
  float next[64][64],start[64],head[64][5],end[5];
  bool load(const char* file){
    static_assert(sizeof(RiskNet)==(256*64+64+128*64+64*64+64+64*64+64+64*5+5)*4);
    std::ifstream input(file,std::ios::binary);
    char tag[4];
    return input.read(tag,4)&&!std::memcmp(tag,"RK01",4)&&
           input.read(reinterpret_cast<char*>(this),sizeof *this)&&input.peek()==EOF;
  }
  using Logits=std::array<float,5>;
  std::vector<Logits> predict(const std::vector<RiskInputs::Row>& rows)const{
    std::vector<Logits> out(rows.size());
    std::vector<std::array<float,64>> features(rows.size());
    float pool[128]={},adjust[64];
    for(size_t j=0;j<rows.size();++j){
      auto z=features[j].data();
      Player::layer(rows[j].data(),base,bias,z);
      for(int i=0;i<64;++i){
        pool[i]+=z[i]*.0625f;
        pool[64+i]=std::max(pool[64+i],z[i]);
      }
    }
    std::copy_n(offset,64,adjust);Player::accumulate(pool,context,adjust);
    for(size_t j=0;j<rows.size();++j){
      float h[64],z[64];
      Player::layer(features[j].data(),joint,adjust,h);
      Player::layer(h,next,start,z);
      std::copy_n(end,5,out[j].data());
      for(int i=0;i<64;++i)for(int t=0;t<5;++t)out[j][t]+=z[i]*head[i][t];
    }
    return out;
  }
  static float benefit(const Logits& z,int horizon,int mode){
    if(mode==2)return z[4];
    if(mode>=4){
      // Counterfactual heads 0..3 give survival, longer survival, a policy
      // win and the hidden-information upper bound. 8 pools their logits
      // after calibration. The contrast head at index 4 is still mode 2.
      auto p=[&](int i){return 1.f/(1.f+std::exp(std::min(80.f,-z[i])));};
      if(mode==8)return p(0)+p(1)+p(2)+p(3);
      return p(mode-4);
    }
    float valuable=0,weight=1;
    for(int t=0;t<4;++t){
      float chance=1.f/(1.f+std::exp(std::min(80.f,-z[t])));
      valuable+=(t<horizon?.5f:weight)*chance;
      if(t>=horizon)weight*=.68f;
    }
    return mode==3?.5f*(z[4]+valuable):valuable;
  }
};
} // namespace lane
