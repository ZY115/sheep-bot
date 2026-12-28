#pragma once
#include "density.hpp"
#include "deal.hpp"
namespace face {
using sheep::Guess;
using sheep::Dealer;

// The observed states are known before sampling a complete assignment.
// Guessed heights include the unseen part of a layout. No case identifier,
// actual board size, true coordinates or deal parameter enters this function.
inline std::vector<Point> collect(const Guess& g,int k){
  if(k>T||k<1||g.pastAt.size()!=g.past.size())return {};
  std::vector<Point> points;
  points.reserve(g.b.n+g.past.size());
  for(int j=0;j<g.b.n;++j){
    auto p=g.b.pos[j];int t=g.s.type[j];
    if(t>=k)return {};
    points.push_back({p.x,p.y,g.b.height[j],t});
  }
  for(size_t j=0;j<g.past.size();++j){
    auto p=g.pastAt[j];auto z=g.past[j];
    if(z[0]<0||z[0]>=k)return {};
    points.push_back({p.x,p.y,z[1],z[0]});
  }
  return points;
}
// Return a full probability vector for the sampler. The masked category
// for a suit outside the catalogue is reserved only for offline calibration.
inline Scores probabilities(const Density& net,const std::vector<Point>& set,
                            int query,int k,int observed,float temperature=1.f){
  const int want=std::min(T,std::max(k,observed+1));
  Raw x[T];Density::rows(set,set[query],k,x);
  Scores q=net.predict(x,k,want);
  float best=*std::max_element(q.begin(),q.begin()+want);
  double sum=0;
  for(int j=0;j<want;++j){
    q[j]=std::exp(std::max(-40.f,(q[j]-best)/temperature));
    if(j>=k)q[j]*=.2f;
    sum+=q[j];
  }
  for(int j=0;j<want;++j)q[j]/=float(sum);
  return q;
}
} // namespace face
