// Disagreements between two public policies. Commit the proposals and
// their observable context before a judge can evaluate a continuation.
#pragma once
#include "skyline.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace lane {
struct Proposals {
  static constexpr int choices=3,fields=256;
  int size=0,idx[choices]{};
  float values[choices][fields]{};

  static int best(const std::vector<float>& x){
    return int(std::max_element(x.begin(),x.end())-x.begin());
  }
  void prepare(const View& v,const Skyline& g,const std::vector<int>& legal,
               const std::vector<Moments>& rows,const std::vector<float>& a,
               const std::vector<float>& b,const std::vector<float>& mean){
    size=0;
    auto add=[&](int i){
      if(std::find(idx,idx+size,i)==idx+size)idx[size++]=i;
    };
    int am=best(a),bm=best(b),mix=best(mean);
    add(mix);add(am);add(bm);
    if(size==1)return;
    if(mean.size()!=a.size()||b.size()!=a.size()||legal.size()!=a.size()||rows.size()!=a.size())
      throw std::logic_error("inconsistent proposals");
    const auto& q=g.q;
    float global[16]={};
    int distinct=0,excess=0,shortage=0,census=0,even=0,covered=0;
    float squares=0;
    for(int t=0;t<q.types;++t){
      int n=q.took[t]+q.free[t]+q.dim[t];
      distinct+=n>0;excess+=n%3;shortage+=(3-n%3)%3;census+=n;
      squares+=float(n*n);even+=n>0&&n%3==0;covered+=q.free[t]==0&&q.dim[t]>0;
    }
    global[0]=distinct*.05f;global[1]=excess*.05f;global[2]=shortage*.05f;
    global[3]=census/240.f;global[4]=even*.1f;global[5]=covered*.1f;
    global[6]=(squares*q.types/std::max(1,census)-census)*.05f;
    auto color=[&](int i){return i<g.n?v.type[i]:v.pastType[i-g.n];};
    int contacts[4]={},same[4]={};
    for(int i=0;i<g.m;++i){
      for(int j:g.above[i]){
        int d=g.depth[i]-g.depth[j];
        int bin=d==1?0:d<=3?1:d<=6?2:3;
        ++contacts[bin];same[bin]+=color(i)==color(j);
      }
    }
    for(int k=0;k<4;++k){
      global[7+k]=float(same[k]*q.types+10)/(contacts[k]+10);
      global[11+k]=std::log1p(float(contacts[k]))*.125f;
    }
    global[15]=float(size-2);
    for(int k=0;k<size;++k){
      int i=idx[k],tile=legal[i],t=v.type[tile];
      auto* dest=values[k];
      std::copy_n(rows[i].sum,192,dest);
      std::copy_n(rows[i].proof,32,dest+192);
      auto* z=dest+224;
      z[0]=std::max(-12.f,a[i]-a[am]);z[1]=std::max(-12.f,b[i]-b[bm]);
      z[2]=std::max(-12.f,mean[i]-mean[mix]);
      z[3]=i==am;z[4]=i==bm;z[5]=i==mix;
      z[6]=std::exp(z[0]);z[7]=std::exp(z[1]);z[8]=std::exp(z[2]);
      z[9]=v.type[legal[am]]==t;z[10]=v.type[legal[bm]]==t;z[11]=v.type[legal[mix]]==t;
      int known=q.took[t]+q.free[t]+q.dim[t];
      z[12]=float(known%3)*.5f;z[13]=known*.05f;
      z[14]=known*g.q.types/float(census);z[15]=float(q.free[t]+q.dim[t]+q.held[t]>=3);
      std::copy_n(global,16,dest+240);
    }
  }
};
} // namespace lane
