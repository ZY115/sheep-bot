// Relative attention on legal moves only. Two heads of dimension 16,
// pre-normalized with population variance. No padding on the CPU path.
#pragma once
#include "links.hpp"
#include <fstream>
#include <memory>
namespace lane {
struct Messages {
  float w[64][128],add[128],bias[129][2];
  bool load(const char* file){
    static_assert(sizeof(Messages)==(64*128+128+129*2)*4);
    std::ifstream input(file,std::ios::binary);
    char tag[4];
    return input.read(tag,4)&&!std::memcmp(tag,"RE01",4)&&
           input.read(reinterpret_cast<char*>(this),sizeof *this)&&input.peek()==EOF;
  }

  // Compute the per-move additive logit from the base policy embeddings.
  void adjust(const float* embedding,const Links& links,std::vector<float>& score,float gain)const{
    const int n=int(score.size());
    if(!n||n>A||int(links.edge.size())!=n)throw std::logic_error("invalid attention graph");
    std::vector<std::array<float,128>> code(n);
    for(int i=0;i<n;++i){
      const float* x=embedding+i*64;
      float mean=0,var=0;
      for(int k=0;k<64;++k)mean+=x[k]/64.f;
      for(int k=0;k<64;++k)var+=(x[k]-mean)*(x[k]-mean)/64.f;
      float scale=1.f/std::sqrt(var+1.e-5f);
      auto h=code[i].data();
      std::copy_n(add,128,h);
      for(int k=0;k<64;++k){
        const float y=(x[k]-mean)*scale;
        for(int j=0;j<128;++j)h[j]+=w[k][j]*y;
      }
    }
    for(int i=0;i<n;++i)for(int head=0;head<2;++head){
      const float* q=code[i].data()+16*head;
      float weights[A],best=-1.e30f;
      for(int j=0;j<n;++j){
        float dot=0;
        const float* k=code[j].data()+32+16*head;
        for(int p=0;p<16;++p)dot+=q[p]*k[p];
        weights[j]=.25f*dot+bias[links.edge[i][j]][head];
        best=std::max(best,weights[j]);
      }
      float merged[16]={},den=0;
      for(int j=0;j<n;++j){
        float value=std::exp(weights[j]-best);
        den+=value;
        const float* row=code[j].data()+64+16*head;
        for(int p=0;p<16;++p)merged[p]+=value*row[p];
      }
      float sum=0;
      for(int p=0;p<16;++p)sum+=merged[p]*std::tanh(q[96+p]);
      score[i]+=.5f*gain*sum/den;
    }
  }
};
} // namespace lane
