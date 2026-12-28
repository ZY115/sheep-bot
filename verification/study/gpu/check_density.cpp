// Independent conversion of synthetic labels, a permutation test and a
// shared-input cross-check of all feature vectors and the collapsed logits.
#include "density.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <numeric>
#include <cstdint>
using namespace face;
struct Map {int n,k;uint32_t item[288];};
struct Sample {uint32_t deck,at,bits[9];};
int main(int argc,char**argv){
  if(argc!=6||std::filesystem::exists(argv[4]))return 1;
  std::ifstream maps(argv[1],std::ios::binary),obs(argv[2],std::ios::binary);
  Density net;
  if(!maps||!obs||!net.read(argv[3]))return 2;
  std::ofstream out(argv[4],std::ios::binary);
  int count=std::stoi(argv[5]);float err=0;
  std::vector<Point> points;
  for(int i=0;i<count;++i){
    Sample s;Map m;
    obs.read(reinterpret_cast<char*>(&s),sizeof(s));
    maps.seekg(s.deck*sizeof(m));maps.read(reinterpret_cast<char*>(&m),sizeof(m));
    if(!maps||!obs||m.n<1||m.n>288||s.at>=unsigned(m.n)||s.bits[s.at/32]>>(s.at%32)&1)return 3;
    int t[T]={},d=0;
    for(int j=0;j<m.n;++j)if(s.bits[j/32]>>(j%32)&1)t[m.item[j]>>22]=1;
    for(int& j:t)j=j?d++:-1;
    if(d>=T)return 4;
    points.clear();
    for(int j=0;j<m.n;++j){
      int z=m.item[j];
      int label=(s.bits[j/32]>>(j%32)&1)?t[z>>22]:-1;
      points.push_back({z&127,(z>>7)&127,(z>>14)&255,label});
    }
    Raw x[T];int k=std::max(15,d);
    Density::rows(points,points[s.at],k,x);
    auto score=net.predict(x,k,T);
    for(auto& q:points)if(q.t>=0)q.t=d-1-q.t;
    std::reverse(points.begin(),points.end());
    Raw u[T];Density::rows(points,points[points.size()-1-s.at],k,u);
    auto other=net.predict(u,k,T);
    for(int t=0;t<T;++t){
      int to=t<d?d-1-t:t;
      if(x[t]!=u[to])return 5;
      err=std::max(err,std::abs(score[t]-other[to]));
    }
    int target=t[m.item[s.at]>>22];if(target<0)target=d;
    score[d]+=std::log(std::max(.2f,float(k-d)));
    for(int t=d+1;t<T;t++)score[t]=-1.e7f;
    out.write(reinterpret_cast<char*>(&target),sizeof(int));
    out.write(reinterpret_cast<char*>(x),sizeof(x));
    out.write(reinterpret_cast<char*>(&score),sizeof(score));
  }
  out.close();
  std::cout<<count<<" states, reversed layout and face numbering, max logit error "<<err<<"\n";
  return out&&err<.0005f?0:6;
}
