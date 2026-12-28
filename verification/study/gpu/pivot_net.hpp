// Pairwise policy improvement on an already selected public shortlist.
#pragma once
#include "proposals.hpp"
#include <memory>
#include <cstdio>
namespace lane {
struct PivotNet {
  float input[256][64],ib[64],join[192][64],jb[64],correct[64][64],cb[64],out[64][4],ob[4];
  bool load(const char* path){
    static_assert(sizeof(PivotNet)==(256*64+64+192*64+64+64*64+64+64*4+4)*4);
    FILE* f=std::fopen(path,"rb");if(!f)return false;
    char h[4]{};
    bool ok=std::fread(h,1,4,f)==4&&!std::memcmp(h,"PV01",4)&&
        std::fread(this,1,sizeof(PivotNet),f)==sizeof(PivotNet)&&std::fgetc(f)==EOF;
    std::fclose(f);
    return ok;
  }
  using Values=std::array<std::array<float,6>,3>;
  Values predict(const Proposals& p)const{
    if(p.size<2||p.size>3)throw std::logic_error("invalid public comparison");
    Values scores{};
    float z[3][64],joined[192]={};
    std::fill(joined+128,joined+192,-1.e4f);
    for(int j=0;j<p.size;++j){
      float x[256];
      for(int k=0;k<256;++k)x[k]=std::clamp(p.values[j][k],-8.f,8.f);
      Player::layer(x,input,ib,z[j]);
      for(int k=0;k<64;++k){
        joined[64+k]+=z[j][k];
        joined[128+k]=std::max(joined[128+k],z[j][k]);
      }
    }
    for(int k=0;k<64;++k)joined[64+k]/=p.size;
    for(int j=0;j<p.size;++j){
      float h[64],v[64];
      std::copy_n(z[j],64,joined);
      Player::layer(joined,join,jb,h);
      Player::layer(h,correct,cb,v);
      auto& a=scores[j];
      std::copy_n(ob,4,a.begin());
      for(int i=0;i<64;++i)for(int k=0;k<4;++k)a[k]+=v[i]*out[i][k];
      a[4]=.5f*(a[0]+a[2]);
      a[5]=.25f*(a[0]+a[1]+a[2]+a[3]);
    }
    return scores;
  }
};
struct Pivot {
  std::shared_ptr<PivotNet> model;
  int head=0,rule=0;
  float threshold=0;
  template<class Number,class Filename>void configure(Number get,Filename file){
    auto name=file("STUDY_PIVOT");
    if(!name)return;
    model=std::make_shared<PivotNet>();
    head=get("STUDY_PIVOT_HEAD",0);
    rule=get("STUDY_PIVOT_RULE",0);
    threshold=.01f*get("STUDY_PIVOT_CUT",25);
    if(head<0||head>5||rule<0||rule>7||threshold<0||threshold>20||!model->load(name))
      throw std::runtime_error("invalid disagreement model");
  }
  int pick(const Proposals& p)const{
    if(!model||p.size<2)return 0;
    const auto a=model->predict(p);
    float best=a[0][head]+threshold;
    int next=0;
    for(int j=1;j<p.size;++j)if(a[j][head]>best){best=a[j][head];next=j;}
    return next;
  }
  void apply(const View& v,const Skyline& g,const std::vector<int>& legal,
             const std::vector<Moments>& rows,const std::vector<float>& a,const std::vector<float>& b,
             std::vector<float>& combined)const{
    if(!model||((rule&1)&&g.q.slot<3)||((rule&2)&&g.q.group))return;
    if(Proposals::best(a)==Proposals::best(b))return;
    Proposals p;
    p.prepare(v,g,legal,rows,a,b,combined);
    int change=pick(p);
    if(change){
      int i=p.idx[change],base=p.idx[0];
      if(rule&4){
        const auto& before=rows[base].proof;const auto& after=rows[i].proof;
        for(int k=0;k<3;++k)if(before[k]>after[k])return;
      }
      // Only the order is used. Do not present these differences as
      // calibrated probabilities of success.
      std::swap(combined[i],combined[base]);
      if(combined[i]<=combined[base])combined[i]=combined[base]+.0001f;
    }
  }
};
} // namespace lane
