// Per-symbol features for one hypothetical click. The final row means
// "not seen on this playthrough". Nothing in the rows identifies a deck.
#pragma once
#include "anticipate.hpp"
namespace anticipate {
struct Symbols {
  static constexpr int Width=128;
  using Row=std::array<float,Width>;
  std::vector<Row> rows;
  void fill(const View& v,const Context& c,const lane::Skyline& g,int x,const Forecast& f){
    Context::Row old[MAXT];
    c.features(v,x,old);
    const int k=f.known+1,depth=g.depth[x]+1,h=std::max(1,g.height[x]-1);
    const auto a=v.pos[x];
    rows.assign(k,{});
    struct Occurrence {
      int levels[9]{},band[3]{},above=0,below=0,step=0,stack=0;
      int max=0,min=MAXN,exact=0,repeat=0;
      float sum=0,close=0,local=0,fold=0,away=0,guess=0;
      int nearest=MAXN,second=MAXN;
      int obs[48]{};
    };
    Occurrence stat[MAXT];
    int matched=0,nearby=0,repeats=0,seen=0;
    for(int j=0;j<g.m;++j){
      int t=c.points[j].t;
      auto& r=stat[t];
      auto b=g.place[j];
      int height=g.height[j],dz=height-h,dd=g.depth[j]-depth;
      int dx=std::abs(a.x-b.x),dy=std::abs(a.y-b.y),mx=std::abs(a.x+b.x-56);
      if(std::abs(dz)<=4)++r.levels[4+dz];
      if(std::abs(dd)<=1)++r.band[1+dd];
      if(height<48)++r.obs[height];
      r.max=std::max(height,r.max);r.min=std::min(height,r.min);
      r.sum+=height;
      r.step+=dx<8&&dy<8&&std::abs(dz)<=2;
      r.stack+=dx+dy<=1&&std::abs(dz)<=3;
      r.above+=dz>4;r.below+=dz<-4;
      r.exact+=dz==0&&dy<=4;
      r.repeat+=dz==0&&mx<=4&&dy<=4;
      int d=std::abs(dz);
      if(d<r.second){r.second=d;if(d<r.nearest)std::swap(r.nearest,r.second);}
      float z=float(dz*dz);
      r.close+=1.f/(1.f+z*.33f);
      r.local+=1.f/(1.f+z*.5f+(dx*dx+dy*dy)/80.f);
      r.fold+=1.f/(1.f+z*.5f+(mx*mx+dy*dy)/80.f);
      r.away+=1.f/(1.f+z*.2f+(dx*dx+dy*dy)/360.f);
      r.guess+=1.f/(1.f+z*.05f);
      matched+=!dz;
      nearby+=std::abs(dz)<=2;
    }
    for(int t=0;t<k;++t)for(int n:stat[t].obs)if(n){++seen;repeats+=n>=2;}
    int fog=0,overlap=0,below=0;
    for(auto z:v.fog){
      int dx=std::abs(z[0]-a.x-2),dy=std::abs(z[1]-a.y-2);
      fog+=dx<=8&&dy<=8;
    }
    for(int j=0;j<g.n;++j)if(j!=x&&Board::overlap(a,g.place[j])){
      ++overlap;below+=!v.lit[j]&&g.depth[j]==depth;
    }
    const auto& o=g.option[x];
    for(int t=0;t<k;++t){
      auto& row=rows[t];
      std::copy_n(old[t].data(),48,row.data());
      auto& r=stat[t];
      for(int j=0;j<9;++j)row[48+j]=r.levels[j]*.5f;
      for(int j=0;j<3;++j)row[57+j]=r.band[j]*.5f;
      int n=c.count[t];
      row[60]=r.above*.1f;row[61]=r.below*.1f;
      row[62]=r.step*.5f;row[63]=r.stack*.5f;
      row[64]=(r.max-h)/16.f;
      row[65]=(n?r.min-h:0)/16.f;
      row[66]=(n?r.sum/n-h:0)/16.f;
      row[67]=(n?r.max-r.min:0)/20.f;
      row[68]=r.exact;row[69]=r.repeat;
      row[70]=std::min(12,r.nearest)/6.f;row[71]=std::min(12,r.second)/6.f;
      row[72]=r.close*.25f;row[73]=r.local*.5f;row[74]=r.fold*.5f;
      row[75]=r.away*.25f;row[76]=r.guess*.125f;
      int now=0,recent=0,unpaired=0,urgent=0;
      for(int j=1;j<48;++j){
        int m=r.obs[j];
        if(std::abs(h-j)<=1)now+=m;
        if(std::abs(h-j)<=3)recent+=m;
        if(m%3)unpaired+=1;
        urgent+=m%3==2;
      }
      row[77]=now*.25f;row[78]=now%3==1;row[79]=now%3==2;
      row[80]=recent*.125f;row[81]=recent%3==1;row[82]=recent%3==2;
      row[83]=unpaired*.1f;row[84]=urgent*.25f;
      row[85]=std::max(0,15-n)/15.f;row[86]=n>=12;row[87]=n>=15;
      row[88]=n>=18;row[89]=std::max(0,n-15)*.25f;
      row[90]=float(std::max(0,15-f.known))/15.f;
      row[91]=repeats/float(std::max(1,seen));
      for(int j=0;j<Count;++j)row[92+j]=float(std::log(f.prob[j][t])+2.7)*.5f;
      row[104]=h/22.f;row[105]=g.height[x]/22.f;row[106]=depth/22.f;
      row[107]=v.pile[x]/12.f;row[108]=float(f.needed[t]);row[109]=f.held*.5f;
      row[110]=g.q.slot/6.f;row[111]=g.q.open/24.f;
      row[112]=matched/16.f;row[113]=nearby/50.f;
      row[114]=g.n/40.f;row[115]=fog*.25f;row[116]=overlap*.25f;row[117]=below*.25f;
      row[118]=o.n*.25f;row[119]=g.auxiliary[x][0];row[120]=g.auxiliary[x][1];
      row[121]=g.auxiliary[x][6];row[122]=g.auxiliary[x][7];
      row[123]=g.auxiliary[x][8];row[124]=g.auxiliary[x][9];
      row[125]=g.auxiliary[x][10];row[126]=g.auxiliary[x][12];row[127]=g.auxiliary[x][20];
    }
  }
};
} // namespace anticipate
