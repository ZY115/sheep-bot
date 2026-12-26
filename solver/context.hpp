// 给任意一张已亮牌估计它按下后会揭晓的图案。
// 只接受 View，不接收完整关卡、发牌种子、标签编号的语义或真实剩余张数。
#pragma once
#include "guess.hpp"

namespace sheep {
struct Context {
  static constexpr int D=48;
  using Row=std::array<float,D>;
  struct Point {Pos p; int t; int depth=0, height=0; bool past=false,lit=false;};
  std::vector<Point> points;
  std::array<int,MAXT> count{},up{},free{},held{},sumdepth{},sumheight{},maxdepth{},mindepth{},maxheight{};
  int types,distinct=0,seen=0,depth=0,height=0,total=0;
  float var=0,fitted=0,spread=0,low=0,high=0;
  explicit Context(const View& v,int k):types(k){
    const int m=int(v.pos.size());
    mindepth.fill(1000);
    points.reserve(v.pos.size()+v.past.size());
    for(int i=0;i<m;i++)points.push_back({v.pos[i],v.type[i],0,0,false,bool(v.lit[i])});
    for(size_t i=0;i<v.past.size();i++)points.push_back({v.past[i],v.pastType[i],0,0,true,false});
    total=int(points.size());
    std::vector<int> order(size_t(total),0);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b){
      const auto& x=points[a];const auto& y=points[b];
      return x.past!=y.past?x.past:x.p.z>y.p.z;
    });
    // 真实截图和离线投影的 z 刻度不同。只取能由已知遮挡推出的相对次序。
    auto covers=[](const Point& a,const Point& b){
      return (a.past!=b.past || a.p.z>b.p.z) && Board::overlap(a.p,b.p);
    };
    for(int i=0;i<total;i++){
      auto& a=points[order[i]];auto& b=points[order[total-i-1]];
      for(int j=0;j<i;j++){
        auto& x=points[order[j]];auto& y=points[order[total-j-1]];
        if(covers(x,a))a.depth=std::max(a.depth,x.depth+1);
        if(covers(b,y))b.height=std::max(b.height,y.height+1);
      }
      depth=std::max(depth,a.depth);height=std::max(height,b.height);
    }
    for(auto& a:points)if(a.t>=0 && a.t<types){
      int t=a.t;
      distinct+=!count[t]++;seen++;
      up[t]+=a.past;free[t]+=a.lit;
      sumdepth[t]+=a.depth;sumheight[t]+=a.height;
      maxdepth[t]=std::max(maxdepth[t],a.depth);
      maxheight[t]=std::max(maxheight[t],a.height);
      mindepth[t]=std::min(mindepth[t],a.depth);
    }
    for(int t:v.bar)++held[t];
    for(int t=0;t<types;t++){
      float dev=count[t]-float(seen)/types;
      var+=dev*dev;
      if(!count[t])continue;
      fitted+=count[t]%3==0;
      low+=count[t]%3==1;
      high+=count[t]%3==2;
      spread+=(maxdepth[t]-mindepth[t])*count[t];
    }
    var/=std::max(1,seen);
    spread/=float(std::max(1,seen)*std::max(1,depth));
  }

  void features(const View& v,int first,Row* rows) const {
    const auto& a=points[first];
    struct Stat {
      int at=0, near=0, before=0, after=0, same=0, dim=0, dn=100, dh=100, far=0, close=1024;
      float z=0,h=0,k=0,spatial=0,prox=0,distant=0;
    };
    Stat s[MAXT]{};
    int local=0,zones=0;
    for(const auto& b:points)if(b.t>=0 && b.t<types){
      auto& q=s[b.t];
      const int x=a.p.x-b.p.x,y=a.p.y-b.p.y;
      const int r=x*x+y*y, dz=b.depth-a.depth-1, dh=b.height-a.height+1;
      q.close=std::min(q.close,r);
      q.dn=std::min(q.dn,std::abs(dz));q.dh=std::min(q.dh,std::abs(dh));
      q.at+=!dz; q.same+=b.depth==a.depth;
      q.before+=dz<0;q.after+=dz>0;
      q.near+=std::abs(dz)<=1;
      q.far+=std::abs(dz)>4;
      q.dim+=!b.past&&r<121;
      local+=r<121;zones+=std::abs(dz)<=1;
      q.z+=1.f/(1.f+float(dz*dz)*.5f);
      q.h+=1.f/(1.f+float(dh*dh)*.5f);
      q.k+=1.f/(1.f+float(dz*dz+dh*dh)*.25f);
      q.spatial+=1.f/(1.f+float(r)/144.f);
      q.prox+=1.f/(1.f+float(r)/100.f+float(dz*dz)*.5f);
      q.distant+=float(std::min(64,r))/64.f;
    }
    for(int t=0;t<types;t++){
      const Stat& q=s[t];
      int n=count[t];float denom=1.f/std::max(1,n);
      rows[t]={
        float(!n), n/15.f, (n-float(seen)/types)/5.f,
        float(n%3==1),float(n%3==2),float(n==1),float(n==2),
        float(n!=0 && n%3==0),
        up[t]/15.f, (n-up[t])/4.f, free[t]/3.f, (n-up[t]-free[t])/3.f,
        float(a.t==t),float(held[t]==1),float(held[t]==2),
        (maxdepth[t]-a.depth)/8.f, (sumdepth[t]*denom-a.depth)/8.f,
        (sumheight[t]*denom-a.height)/8.f,(maxheight[t]-a.height)/8.f,
        (n ? float(maxdepth[t]-mindepth[t])/std::max(1,depth) : 0.f),
        q.at/3.f,q.same/3.f,q.near/5.f,q.after/6.f,q.dim/2.f,
        std::min(8,q.dn)/4.f,std::min(8,q.dh)/4.f,q.close/512.f,
        q.z/4.f,q.h/4.f,q.k/4.f,q.spatial/4.f,q.prox/2.f,
        seen/240.f,distinct/15.f,depth/18.f,var*.5f,
        fitted/std::max(1,distinct),spread,
        (a.depth+1.f)/(depth+1.f),a.height/8.f,float(v.pile[first]>0),
        local/12.f,zones/56.f, std::abs(a.p.x-24)/24.f,std::abs(a.p.y-36)/32.f,
        low/std::max(1,distinct),high/std::max(1,distinct)
      };
    }
  }
};
} // namespace sheep
