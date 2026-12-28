// Estimate the effect of a *complete* public batch. A possible future
// observation is never fed into the network. All lengths compete with
// stopping after the first move, which has unit-length utility zero.
#pragma once
#include "pause.hpp"
#include <bit>

namespace lane {
struct BatchPlanner {
  using Row=Pause::Row;
  using Outcome=std::array<float,6>;
  using Hidden=std::array<float,64>;
  struct Net {
    float proj[128][64],bias[64],memory[64][64],hidden[64][64],add[64],head[64][5],end[5];
    bool read(const char* file){
      static_assert(sizeof(Net)==(128*64+64+64*64+64*64+64+64*5+5)*4);
      std::ifstream f(file,std::ios::binary);char header[4];
      if(!f.read(header,4)||std::memcmp(header,"BT01",4)||
         !f.read(reinterpret_cast<char*>(this),sizeof *this)||f.peek()!=EOF)return false;
      for(std::size_t k=0;k<sizeof *this;k+=4){
        std::uint32_t value;
        std::memcpy(&value,reinterpret_cast<const char*>(this)+k,4);
        // Reject malformed models, even with -ffast-math. The training
        // process keeps coefficients very small in comparison.
        if((value&0x7fffffffu)>std::bit_cast<std::uint32_t>(64.f))return false;
      }
      return true;
    }
    Outcome forward(Hidden& state,const Row& row)const{
      float h[64];
      std::copy_n(bias,64,h);
      Player::accumulate(row.data(),proj,h);
      Player::accumulate(state.data(),memory,h);
      Player::activate(h);std::copy_n(h,64,state.begin());
      float b[64];
      Player::layer(h,hidden,add,b);
      Outcome z{};
      std::copy_n(end,5,z.begin()+1);
      for(int i=0;i<64;++i)for(int k=0;k<5;++k)z[k+1]+=b[i]*head[i][k];
      float top=*std::max_element(z.begin(),z.end()),mass=0.f;
      for(auto& x:z){x=std::exp(x-top);mass+=x;}
      for(auto& x:z)x/=mass;
      return z;
    }
  };
  struct Best{
    Hidden hidden{};
    int selected=1;
    float value=0;
  };
  std::shared_ptr<Net> net;
  int credit=0,rebate=0,separation=0;
  template<class Option,class File>
  void load(Option option,File file){
    if(auto path=file("STUDY_BATCH_PLAN")){
      net=std::make_shared<Net>();
      credit=option("STUDY_BATCH_PRICE",500);
      rebate=option("STUDY_BATCH_REBATE",0);
      separation=option("STUDY_BATCH_DRIFT",0);
      if(!net->read(path)||credit<0||credit>1000000||rebate<0||rebate>100||
         separation<0||separation>1000000)throw std::invalid_argument("invalid batch planning parameters");
    }
  }
  // Number of skipped single-step requests as a proxy, not a latency
  // model. Penalize observed loss and optionally long-term divergence.
  void consider(Best& best,int length,const Outcome& p)const{
    if(length<2||length>6)throw std::logic_error("unsupported plan length");
    float cost=p[4]-.01f*rebate*p[5]+.000001f*separation*(p[3]+p[4]+p[5]);
    float value=.000001f*credit*(length-1)-cost;
    if(value>best.value){best.selected=length;best.value=value;}
  }
  void observe(Best& best,int length,const Row& row)const{
    consider(best,length,net->forward(best.hidden,row));
  }
};
} // namespace lane
