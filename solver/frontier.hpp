// 只使用本局已公开的位置、图案、槽位和点击记录，逐一估计可能翻出的图案。
#pragma once
#include "context.hpp"
namespace sheep::frontier {
#include "predict.inc"
inline float logit(const Context::Row& x){
  alignas(64) float a[32], b[16];
  std::copy_n(bias1,32,a);
  std::copy_n(bias2,16,b);
  for(int i=0;i<48;++i) for(int j=0;j<32;++j)a[j]+=x[i]*layer1[i][j];
  for(int i=0;i<32;++i){
    float h=std::max(0.f,a[i]);
    for(int j=0;j<16;++j)b[j]+=h*layer2[i][j];
  }
  float sum=0.f;
  for(int i=0;i<16;++i)sum+=std::max(0.f,b[i])*readout[i];
  return sum;
}
using Probabilities=std::array<double,MAXT+1>;
// 图案编号只用来识别是否相同。新图案是一类，未知图案数量只作先验。
inline Probabilities predict(const View& v, const Context& c, int i,int known){
  Context::Row rows[MAXT];
  c.features(v,i,rows);
  Probabilities p{};
  for(int k=0;k<=known;++k)p[k]=logit(rows[k]);
  p[known]+=std::log(double(c.types-known));
  const double scale=*std::max_element(p.begin(),p.begin()+known+1);
  double sum=0;
  for(int k=0;k<=known;++k)sum+=p[k]=std::exp(std::max(-40.,p[k]-scale));
  for(int k=0;k<=known;++k)p[k]/=sum;
  return p;
}
} // namespace sheep::frontier
