// Inference for a change of one action relative to a fixed teacher.
// Inputs are public graph descriptors. The learned probabilities concern
// that pair and that continuation, never a proof about the real board.
#pragma once
#include "exits.hpp"
#include <memory>
#include <fstream>

namespace lane {
struct SwitchModel {
  float first[320][64],start[64],joint[256][64],merge[64],layer[64][64],bias[64];
  float project[64][21],end[21];
  using Code=std::array<float,64>;
  using Result=std::array<float,21>;
  using Row=BranchFeatures::Row;
  bool read(const char* file){
    static_assert(sizeof(SwitchModel)==(320*64+64+256*64+64+64*64+64+64*21+21)*4);
    std::ifstream src(file,std::ios::binary);
    char h[4];
    return src.read(h,4)&&!std::memcmp(h,"CX01",4)&&
           src.read(reinterpret_cast<char*>(this),sizeof *this)&&src.peek()==EOF;
  }
  Code encode(const Row& row)const{
    Code a;
    float x[320];
    for(int j=0;j<320;++j)x[j]=std::clamp(row[j],-8.f,8.f);
    Player::layer(x,first,start,a.data());
    return a;
  }
  Result predict(const Code& a,const Row& row)const{
    auto b=encode(row);
    float x[256],middle[64],z[64];
    for(int j=0;j<64;++j){
      x[j]=a[j];x[j+64]=b[j];x[j+128]=std::abs(a[j]-b[j]);x[j+192]=a[j]*b[j];
    }
    Player::layer(x,joint,merge,middle);
    Player::layer(middle,layer,bias,z);
    Result output;
    std::copy_n(end,21,output.data());
    for(int j=0;j<64;++j)for(int k=0;k<21;++k)output[k]+=z[j]*project[j][k];
    return output;
  }
  static std::array<float,5> stats(const Result& r){
    float margin[5],conditional=0;
    for(int j=0;j<5;++j){
      auto z=r.data()+4*j;
      float best=*std::max_element(z,z+4),s[4];
      for(int k=0;k<4;++k)s[k]=std::exp(z[k]-best);
      margin[j]=(s[1]-s[2])/(s[0]+s[1]+s[2]+s[3]);
      if(j==4)conditional=s[1]/std::max(1.e-8f*(s[0]+s[1]+s[2]+s[3]),s[1]+s[2])-.5f;
    }
    float near=(margin[0]+margin[1])*.5f,longer=(margin[2]+margin[3]+margin[4])/3.f;
    return {margin[4],near,longer,margin[4]*.5f+(margin[0]+margin[1]+margin[2]+margin[3])*.125f,conditional};
  }
};
struct Intervention {
  std::shared_ptr<SwitchModel> model;
  int target=0,width=4,guard=0,start=0;
  float edge=0;
  template<class Number,class Filename>
  void load(const Number& num,const Filename& file){
    auto name=file("STUDY_SWITCH");
    if(!name)return;
    target=num("STUDY_TARGET",0);
    width=num("STUDY_COMPARE",4);
    guard=num("STUDY_DEBT",0);
    start=num("STUDY_FROM",0);
    edge=.001f*num("STUDY_MARGIN_MIN",0);
    model=std::make_shared<SwitchModel>();
    if(!model->read(name)||target<0||target>4||width<2||width>4||guard<0||guard>3||
       start<0||start>6||edge<0||edge>1)throw std::runtime_error("switch model");
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             const std::vector<Moments>& features,std::vector<Candidate>& sorted)const{
    if(!model||g.q.slot<start||sorted.size()<2||edge>=1.f)return;
    BranchFeatures::Records cases;
    int n=std::min(width,int(sorted.size()));
    std::vector<int> ranks(n);std::iota(ranks.begin(),ranks.end(),0);
    if(!BranchFeatures::make(v,g,legal,features,sorted,ranks,cases))return;
    auto ref=model->encode(cases[0]);
    int winner=0;
    float score=edge;
    for(int j=1;j<n;++j){
      auto& x=cases[j];
      auto& z=cases[0];
      if(guard&1){
        if(!z[280]||!x[280]||x[281]<z[281])continue;
      }
      if((guard&2)&&(z[266]>0||z[302]==0)&&x[302]>0&&x[266]<=0)continue;
      float value=SwitchModel::stats(model->predict(ref,x))[target];
      if(value>score){winner=j;score=value;}
    }
    if(winner)std::rotate(sorted.begin(),sorted.begin()+winner,sorted.begin()+winner+1);
  }
};
} // namespace lane
