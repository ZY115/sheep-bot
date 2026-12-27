// Compare a public pair, conditional on the original and the hypothetical
// continuations disagreeing. No decision can observe the condition itself.
#pragma once
#include "exits.hpp"
#include <fstream>
#include <memory>
#include <bit>
#include <stdexcept>

namespace lane {
struct Direction {
  using Row=BranchFeatures::Row;
  struct Split{std::int32_t feature;float level;};
  struct Tree{
    Split node[6];
    float leaf[64];
  };
  int height=0;
  float bias=0.f;
  std::vector<Tree> trees;
  static bool finite(float x){return (std::bit_cast<std::uint32_t>(x)&0x7f800000u)!=0x7f800000u;}
  bool read(const char* path){
    std::ifstream src(path,std::ios::binary);
    auto grab=[&](void* dst,std::size_t n){return bool(src.read(static_cast<char*>(dst),n));};
    static_assert(sizeof(int)==4&&sizeof(float)==4&&sizeof(Split)==8);
    char word[4];
    int n;
    if(!grab(word,4)||std::string(word,4)!="CD01"||!grab(&height,4)||!grab(&n,4)||
       !grab(&bias,4)||height<1||height>6||n<1||n>3000||!finite(bias))return false;
    trees.resize(n);
    for(auto& t:trees){
      if(!grab(t.node,height*8)||!grab(t.leaf,4*(1<<height)))return false;
      for(int h=0;h<height;++h){
        const auto& test=t.node[h];
        if(test.feature<0||test.feature>=960||!finite(test.level))return false;
      }
      for(int k=0;k<(1<<height);++k)if(!finite(t.leaf[k]))return false;
    }
    return src.peek()==EOF;
  }
  // The logged public inputs were stored in binary16. Reproduce the same
  // nearest-even rounding before computing the difference of two fields.
  static float round16(float x){
    if(std::abs(x)<0x1p-14f)return std::nearbyint(x*0x1p24f)*0x1p-24f;
    auto u=std::bit_cast<std::uint32_t>(x);
    u+=4095u+((u>>13)&1u);
    return std::bit_cast<float>(u&~8191u);
  }
  static Row reduce(const Row& a){
    Row r;
    for(int i=0;i<320;++i)r[i]=round16(a[i]);
    return r;
  }
  float evaluate(const Row& x,const Row& y)const{
    float f=bias;
    for(const auto& t:trees){
      unsigned bin=0;
      for(int h=0;h<height;++h){
        int k=t.node[h].feature;
        float v=k<320?x[k]:k<640?y[k-320]:y[k-640]-x[k-640];
        bin|=unsigned(v>t.node[h].level)<<h;
      }
      f+=t.leaf[bin];
    }
    return f;
  }
};

struct Comparison {
  std::shared_ptr<Direction> model;
  int mode=0,width=4,guard=0,start=0;
  float boundary=0.f;
  template<class Get,class File>void load(Get opt,File file){
    auto path=file("STUDY_CONTRAST");
    if(!path)return;
    mode=opt("STUDY_CONTEST",1);
    width=opt("STUDY_RIVALS",4);
    guard=opt("STUDY_PROTECT",1);
    start=opt("STUDY_CLASH",0);
    int cut=opt("STUDY_ODD_MIN",550);
    model=std::make_shared<Direction>();
    if(!model->read(path)||width<2||width>4||guard<0||guard>3||cut<1||cut>=1000||
       mode<1||mode>2||start<0||start>6)throw std::runtime_error("bad comparison model");
    boundary=std::log(float(cut)/(1000-cut));
  }
  static std::vector<Candidate> order(const std::vector<int>& legal,const std::vector<float>& scores,
                                      double temperature){
    std::vector<int> ids(legal.size());
    std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return scores[a]>scores[b];});
    double sum=0.;
    std::vector<Candidate> result;
    for(int k:ids){
      double prob=std::exp((scores[k]-scores[ids.front()])/temperature);
      result.push_back({legal[k],float(prob)});sum+=prob;
    }
    for(auto& c:result)c.prior=float(c.prior/sum);
    return result;
  }
  void intervene(const View& v,const Skyline& g,const std::vector<int>& legal,
                 const std::vector<Moments>& features,std::vector<Candidate>& final,
                 const std::vector<float>& previous,double temperature)const{
    if(!model||g.q.slot<start||final.size()<2)return;
    const bool veto=mode==2;
    const auto anchor=veto?order(legal,previous,temperature):final;
    if(veto&&anchor[0].tile==final[0].tile)return;
    const int n=std::min(width,int(anchor.size()));
    std::vector<int> ids{0};
    for(int i=1;i<n;++i)if(!veto||anchor[i].tile==final[0].tile)ids.push_back(i);
    if(ids.size()==1)return;
    BranchFeatures::Records rows;
    if(!BranchFeatures::make(v,g,legal,features,anchor,ids,rows))return;
    const auto& root=rows[0];
    auto startX=Direction::reduce(root);
    int pick=0;
    float best=boundary;
    for(int k=1;k<int(ids.size());++k){
      const auto& x=rows[k];
      if((guard&1)&&(!root[280]||!x[280]||x[281]<root[281]))continue;
      if((guard&2)&&(root[266]>0||root[302]==0)&&x[302]>0&&x[266]<=0)continue;
      float z=model->evaluate(startX,Direction::reduce(x));
      if(z>best){best=z;pick=ids[k];}
    }
    if(veto){if(!pick)final=anchor;}
    else if(pick)std::rotate(final.begin(),final.begin()+pick,final.begin()+pick+1);
  }
};
} // namespace lane
