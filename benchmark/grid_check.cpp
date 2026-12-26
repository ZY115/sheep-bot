// 两条实现都要与逐格定义一致。用例包含顶行、边界、对称和随机半幅。
#include <cassert>
#include <iostream>
#include <random>
#include <bit>
#include "guess.hpp"
using namespace sheep;
int main(){
  std::mt19937 rng(190311);
  uint64_t check=0;
  for(int test=0;test<20000;++test){
    Grid yes, no;
    for(int k=0;k<Grid::ROWS;++k){
      yes.r[k]=rng() & 0x7ffff;
      no.r[k]=rng() & 0x7ffff & ~yes.r[k];
    }
    const uint32_t side=test%3==0?0x3ff:test%3==1?~0u:uint32_t(rng());
    std::array<Grid,4> all;
    yes.covers(all);
    for(int w=0;w<4;++w)assert(all[w].r==yes.cover(w).r);
    int votes[5][2]={};
    for(int k=0;k<Grid::ROWS;++k)for(int j=0;j<19;++j)if((side>>j)&1){
      auto value=[&](int y,int x){
        if(y<0 || x<0)return 0;
        return int((yes.r[y]>>x)&1)-int((no.r[y]>>x)&1);
      };
      int which=value(k,j);
      if(which)votes[2+value(k-2,j)+value(k,j-2)][which<0]++;
    }
    double sum=0;
    for(int i=0;i<5;++i){
      double z=LEAN+BOND*(i-2);
      sum-=votes[i][0]*std::log1p(std::exp(-z))+votes[i][1]*std::log1p(std::exp(z));
      check=check*1099511628211ULL+uint64_t(votes[i][0]+1024*votes[i][1]);
    }
    assert(std::abs(blocky(yes,no,side)-sum)<1e-9);
  }
  std::cout<<"20000 grids OK "<<check<<"\n";
}
