// Model trained on pre-click, public observations. Only the encoder and
// the frozen weights are used here. No internal state from the labeller.
#pragma once
#include "exposure.hpp"
#include <memory>
#include <fstream>
namespace lane {
struct ExposureNet {
  float input[384][64],bias[64],pool[192][64],shift[64],extra[64][64],refine[64];
  float last[64][8],tail[8];
  using Scores=std::array<float,8>;
  using Vector=std::array<float,64>;
  bool read(const char* path){
    static_assert(sizeof(ExposureNet)==(384*64+64+192*64+64+64*64+64+64*8+8)*4);
    std::ifstream file(path,std::ios::binary);
    char src[4];
    return file.read(src,4)&&!std::memcmp(src,"EX01",4)&&
            file.read(reinterpret_cast<char*>(this),sizeof *this)&&file.peek()==EOF;
  }
  void evaluate(const Exposure::Rows& xs,Scores* out)const{
    const int n=int(xs.size());
    if(n<2||n>6)throw std::logic_error("input size");
    Vector a[6];
    float joined[192]{};
    std::fill_n(joined+128,64,-10000.f);
    for(int i=0;i<n;++i){
      float x[384];
      for(int k=0;k<384;++k)x[k]=std::clamp(xs[i][k],-8.f,8.f);
      Player::layer(x,input,bias,a[i].data());
      for(int k=0;k<64;++k){
        joined[k+64]+=a[i][k];
        joined[k+128]=std::max(joined[k+128],a[i][k]);
      }
    }
    for(int k=0;k<64;++k)joined[k+64]/=float(n);
    for(int i=0;i<n;++i){
      std::copy_n(a[i].data(),64,joined);
      float h[64],z[64];
      Player::layer(joined,pool,shift,h);
      Player::layer(h,extra,refine,z);
      auto& v=out[i];
      std::copy_n(tail,8,v.data());
      for(int j=0;j<64;++j)for(int k=0;k<8;++k)v[k]+=z[j]*last[j][k];
    }
  }
  static std::array<float,7> utility(const Scores& in){
    float a[8],sum=0.f;
    for(int i=0;i<8;++i){a[i]=1.f/(1.f+std::exp(std::min(80.f,-in[i])));sum+=a[i];}
    return {sum*.125f,(a[0]+a[1]+a[2])/3,(a[3]+a[4]+a[5])/3,
            (a[5]+a[6]+a[7])/3,a[7],a[2],a[4]};
  }
};
struct ExposurePolicy {
  std::shared_ptr<ExposureNet> net;
  int metric=0,guard=0,width=6;
  float threshold=0;
  template<class Number,class Path>
  void load(const Number& get,const Path& file){
    auto path=file("STUDY_EXPOSURE");
    if(!path)return;
    net=std::make_shared<ExposureNet>();
    metric=get("STUDY_EXPOSURE_MODE",0);guard=get("STUDY_EXPOSURE_GUARD",0);
    width=get("STUDY_EXPOSURE_WIDTH",6);
    threshold=.001f*get("STUDY_EXPOSURE_CUT",0);
    if(!net->read(path)||metric<0||metric>6||guard<0||guard>15||threshold<0||
       threshold>1.001f||width<2||width>6)throw std::runtime_error("bad exposure policy");
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             const std::vector<Moments>& rows,std::vector<Candidate>& choices)const{
    if(!net||!Exposure::possible(g,int(choices.size()))||((guard&1)&&!Exposure::urgent(g.q))||
       ((guard&8)&&g.q.slot<4)||threshold>=1.f)return;
    Exposure::Rows encoded;
    const int n=std::min(6,int(choices.size()));
    if(!Exposure::encode(v,g,legal,rows,choices,n,encoded))return;
    ExposureNet::Scores scores[6];
    net->evaluate(encoded,scores);
    int pick=0;
    const auto& start=encoded[0];
    auto known=[](const Exposure::Row& a){return a[224]+a[225]+a[226];};
    auto best=ExposureNet::utility(scores[0])[metric]+threshold;
    // Pool always includes up to six options, irrespective of the allowed
    // promotion width. This matches training and single-branch evaluation.
    for(int j=1;j<std::min(n,width);++j){
      const auto& r=encoded[j];
      if((guard&2)&&known(r)<known(start))continue;
      if((guard&4)&&r[320]&&r[334]<start[334])continue;
      float value=ExposureNet::utility(scores[j])[metric];
      if(value>best){pick=j;best=value;}
    }
    if(pick)std::rotate(choices.begin(),choices.begin()+pick,choices.begin()+pick+1);
  }
};
} // namespace lane
